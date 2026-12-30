"""Offline Chrome check with synthetic DX, stub detections and a loopback DICOMweb server."""

import io
import json
import math
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from urllib.parse import parse_qs, urlsplit

import numpy as np
import uvicorn
from _browser import launch_browser
from check_viewer import download, drag
from playwright.sync_api import Page, expect, sync_playwright
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import DigitalXRayImageStorageForPresentation, ExplicitVRLittleEndian

from ribmapx.app.inference import Pipeline
from ribmapx.app.pacs import Archive
from ribmapx.app.server import create_app

STUDY = "1.2.826.0.1.3680043.10.900.1"
SERIES = STUDY + ".2"
INSTANCE = SERIES + ".3"
ROOT = "/dicom-web/studies"
SERIES_PATH = f"{ROOT}/{STUDY}/series"
IMAGE_PATH = f"{SERIES_PATH}/{SERIES}/instances"


def synthetic() -> bytes:
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = DigitalXRayImageStorageForPresentation
    meta.MediaStorageSOPInstanceUID = INSTANCE
    ds = FileDataset(None, {}, file_meta=meta, preamble=bytes(128))
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.StudyInstanceUID = STUDY
    ds.SeriesInstanceUID = SERIES
    ds.SOPInstanceUID = INSTANCE
    ds.PatientName = "Synthetic^MustNotLeave"
    ds.Modality = "DX"
    ds.ViewPosition = "PA"
    ds.Rows = ds.Columns = 512
    ds.SamplesPerPixel = 1
    ds.PixelRepresentation = 0
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.PresentationLUTShape = "INVERSE"
    ds.PixelSpacing = [0.3, 0.2]
    ds.PixelSpacingCalibrationType = "FIDUCIAL"
    ds.WindowCenter = [2048, 1024]
    ds.WindowWidth = [4096, 1024]
    ds.PixelData = np.tile(np.arange(512, dtype="<u2") * 8, (512, 1)).tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class DicomWeb(BaseHTTPRequestHandler):
    paths: ClassVar[list[str]] = []

    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        self.paths.append(url.path)
        assert self.headers["Authorization"] == "Bearer synthetic-only"
        if url.path == IMAGE_PATH + "/" + INSTANCE:
            assert "application/dicom" in self.headers["Accept"]
            content = 'multipart/related; type="application/dicom"; boundary=synthetic'
            body = (
                b"--synthetic\r\nContent-Type: application/dicom\r\n\r\n"
                + synthetic()
                + b"\r\n--synthetic--\r\n"
            )
        else:
            assert self.headers["Accept"] == "application/dicom+json"
            content = "application/dicom+json"
            if url.path == ROOT:
                assert parse_qs(url.query)["AccessionNumber"] == ["TEST42"]
                tags = {
                    "00080050": "TEST42",
                    "0020000D": STUDY,
                    "00100010": "MustNotLeave",
                }
            elif url.path == SERIES_PATH:
                tags = {"0020000E": SERIES, "00080060": "DX", "00200011": "1"}
            else:
                assert url.path == IMAGE_PATH
                tags = {"00080018": INSTANCE, "00185101": "PA", "00200013": "3"}
            body = json.dumps([{k: {"Value": [v]} for k, v in tags.items()}]).encode()
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextmanager
def services(directory: Path, pipeline: Pipeline | None = None):
    pacs = ThreadingHTTPServer(("127.0.0.1", 0), DicomWeb)
    thread = threading.Thread(target=pacs.serve_forever, daemon=True)
    thread.start()
    archive = Archive(
        f"http://127.0.0.1:{pacs.server_port}/dicom-web", "Bearer synthetic-only"
    )
    if pipeline is None:
        import torch

        class _SyntheticDet(torch.nn.Module):
            def forward(
                self, images: list[torch.Tensor]
            ) -> list[dict[str, torch.Tensor]]:
                return [
                    {
                        "boxes": torch.tensor(
                            [
                                [280.0, 320.0, 560.0, 480.0],
                                [1000.0, 1080.0, 1240.0, 1320.0],
                            ],
                            dtype=torch.float32,
                        ),
                        "scores": torch.tensor([0.8, 0.6], dtype=torch.float32),
                        "labels": torch.tensor([1, 1], dtype=torch.int64),
                    }
                ]

        pipeline = Pipeline.local()
        pipeline.det_model = _SyntheticDet()
        pipeline.engine.det_label = "F1-PROJECTED"
        pipeline.detector_sha = "synthetic"
    app = create_app(pipeline, directory / "absent", archive=archive)
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=0, log_level="error", access_log=False
        )
    )
    runner = threading.Thread(target=server.run, daemon=True)
    runner.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        assert server.started
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/"
    finally:
        server.should_exit = True
        runner.join(timeout=5)
        pacs.shutdown()
        pacs.server_close()
        thread.join(timeout=3)


def check(page: Page, root: str) -> None:
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda r: (
            None
            if r.url.startswith((root, "data:", "blob:"))
            else errors.append("external call")
        ),
    )
    page.goto(root)
    loc = page.locator
    press = page.keyboard.press
    loc("#open").click()
    loc("#pacs-query").fill("TEST42")
    with page.expect_response("**/api/pacs/search") as search:
        loc("#pacs-search").click()
    assert (
        "MustNotLeave" not in search.value.text() and STUDY not in search.value.text()
    )
    with page.expect_response("**/api/pacs/analyze") as opened:
        loc("#matches button").click()
    for token in ("MustNotLeave", "synthetic-only", STUDY):
        assert token not in opened.value.text()
    assert DicomWeb.paths == [
        ROOT,
        SERIES_PATH,
        IMAGE_PATH,
        IMAGE_PATH + "/" + INSTANCE,
    ]
    expect(loc(".hit")).to_have_count(2)
    loc("#source").click()
    expect(loc("#technical")).to_contain_text("F1-PROJECTED · synthetic")
    press("Escape")
    expect(loc("#window-info")).to_have_text("W 4096 L 2048")
    # Resize without covering the toolbar. Enter restores the original width.
    divider = loc("#resize-panel")
    panel = loc("#results-panel")
    before = panel.evaluate("el=>el.offsetWidth")
    rect = divider.bounding_box()
    assert rect
    drag(page, round(rect["x"]) + 6, 260, -125, 0)
    assert panel.evaluate("el=>el.offsetWidth") > before + 110
    divider.press("Enter")
    assert panel.evaluate("el=>el.offsetWidth") == before
    page.mouse.move(550, 270)
    page.mouse.down(button="right")
    page.mouse.move(390, 270, steps=5)
    page.mouse.up(button="right")
    expect(loc("#window-info")).to_have_text("W 2048 L 2048")
    press("0")
    # VOI mapping on source levels, including MONOCHROME1 after windowing.
    press("1")
    page.wait_for_function("""() => {
      const c=document.getElementById('film'),ctx=c.getContext('2d')
      const sample=x=>ctx.getImageData(x,c.height/2,1,1).data[0]
      return Math.abs(sample(c.width/2)-128)<=2 && sample(c.width/2-c.height*.25)>180
    }""")
    loc("#tune").click()
    loc("#window-preset").select_option("1")
    expect(loc("#window-info")).to_have_text("W 1024 L 1024")
    loc("#wc").fill("1536.5")
    loc("#wc").press("Tab")
    expect(loc("#window-info")).to_have_text("W 1024 L 1536.5")
    loc("#window-drag").click()
    drag(page, 400, 320, 160, -35)
    expect(loc("#window-info")).to_have_text("W 2048 L 1638.9")
    press("Escape")
    press("0")
    expect(loc("#window-info")).to_have_text("W 4096 L 2048")
    press("2")
    loc(".hit").first.click()
    press("Shift+a")
    expect(loc("#selection-label")).to_contain_text("Vùng 02")
    press("x")
    expect(loc(".hit").last).to_contain_text("Đã bác bỏ")
    press("Control+z")
    expect(loc(".hit").last).to_contain_text("Chưa duyệt")
    press("Control+Shift+z")
    press("Delete")
    expect(loc(".hit")).to_have_count(2)
    press("0")
    press("m")
    drag(page, 380, 340, 120, 60)
    expect(loc("#selection-label")).to_contain_text("mm")
    result = json.loads(download(page, "report"))
    assert "display" not in result and "image" not in result and "indices" not in result
    assert [item["decision"] for item in result["reviews"]] == ["accepted", "rejected"]
    api_body = opened.value.json()
    assert result["associations"] == api_body["associations"]
    assert [b["xyxy"] for b in result["boxes"]] == [
        a["bbox_xyxy"] for a in api_body["associations"]
    ]
    assert result["calibration"]["source"] == "FIDUCIAL"
    measurement = result["measurements"][0]
    x, y, r, b = measurement["points"]
    assert math.isclose(measurement["mm"], math.hypot((r - x) * 0.2, (b - y) * 0.3))
    loc("#calibrate").click()
    loc("#known-length").fill("50")
    press("Enter")
    expect(loc("#selection-label")).to_have_text("50 mm")
    press("Control+z")
    expect(loc("#selection-label")).not_to_have_text("50 mm")
    press("Control+y")
    press("Delete")
    expect(loc("#selection")).to_be_hidden()
    press("Control+z")
    expect(loc("#selection-label")).to_have_text("50 mm")
    # Prior receives no detection results. Its window is independent.
    loc("[data-mode=compare]").click()
    loc("#prior-toggle").click()
    loc("#pacs-query").fill("TEST42")
    loc("#pacs-search").click()
    with page.expect_response("**/api/pacs/reference") as prior:
        loc("#matches button").click()
    assert "boxes" not in prior.value.json()
    expect(loc("#prior")).to_be_visible()
    loc("#tune").click()
    loc("#tone-target").select_option("prior")
    loc("#window-preset").select_option("1")
    press("Escape")
    expect(loc("#window-info")).to_have_text("W 4096 L 2048")
    expect(loc("#prior-window")).to_have_text("W 1024 L 1024")
    loc("#prior").hover()
    page.mouse.wheel(0, -150)
    expect(loc("#scale")).not_to_have_text("100%")
    loc("#linked").click()
    expect(loc("#linked")).to_have_attribute("aria-pressed", "false")
    loc("#drop-prior").click()
    expect(loc("#prior")).to_be_hidden()
    loc("#draft-open").click()
    loc("#draft-fields textarea").nth(3).fill("Synthetic review <test>")
    loc("#draft-regions textarea").first.fill("Review 1")
    loc("#close-draft").click()
    loc("#draft-open").click()
    expect(loc("#draft-fields textarea").nth(3)).to_have_value(
        "Synthetic review <test>"
    )
    page.evaluate(
        "window.print=()=>{window.testDraft=document.querySelector('#printout').textContent}"
    )
    loc("#print").click()
    assert "Báo cáo đọc phim" in page.evaluate("window.testDraft")
    assert "Synthetic review <test>" in page.evaluate("window.testDraft")
    page.emulate_media(media="print")
    expect(loc("#printout")).to_be_visible()
    expect(loc("main")).to_be_hidden()
    assert page.pdf(format="A4", print_background=True).startswith(b"%PDF")
    page.emulate_media(media="screen")
    result = json.loads(download(page, "report"))
    assert result["draft"]["fields"]["findings"] == "Synthetic review <test>"
    assert result["draft"]["fields"]["impression"] is None
    assert (
        result["reviews"][0]["note"] == "Review 1"
        and result["calibration"]["source"] == "MANUAL"
    )
    assert not errors, errors


if __name__ == "__main__":
    with (
        TemporaryDirectory() as folder,
        services(Path(folder)) as origin,
        sync_playwright() as pw,
    ):
        browser = launch_browser(pw)
        try:
            tab = browser.new_page(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            tab.set_default_timeout(6000)
            check(tab, origin)
        finally:
            browser.close()
    print("Synthetic DICOMweb workstation check passed")
