"""Chrome acceptance check: synthetic intersections through the real FRAC-04 matcher."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from _browser import launch_browser
from check_viewer import download, drag
from check_workbench import services
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

from ribmapx.app.imaging import Film, png, presentation
from ribmapx.app.inference import Pipeline, restore_indices
from ribmapx.association.matcher import associate_detections
from ribmapx.preprocessing.vindr import LABELS


class Intersections(Pipeline):
    overrides: dict | None = None

    def analyze(self, film: Film, *, sample: bool = False) -> dict:
        h, w = film.pixels.shape
        masks = np.zeros((20, h, w), dtype=np.uint8)
        masks[5, 35:85, 20:190] = 1
        masks[6, 35:85, 130:190] = 1
        masks[19, 90:135, 195:235] = 1
        rows = associate_detections(
            [[40, 42, 66, 70], [147, 42, 173, 70]], [0.83, 0.65], masks
        )
        response = {
            **presentation(film),
            "sample": False,
            "segmentation_model": "SEG-S1",
            "detection_model": "F1-PROJECTED" if film.format == "PNG" else "F0",
            "device": "CUDA:0",
            "detector_device": "cuda",
            "inference_ms": 1250,
            "segmentation": "ok",
            "detection": "ok",
            "labels": LABELS,
            "geometry": {"resized_shape": [h, w]},
            "restore": restore_indices((h, w), (h, w)),
            "masks": [png(m * 255) for m in masks],
            "associations": [row.to_dict() for row in rows],
        }
        if self.overrides:
            response.update(self.overrides)
        return response


def check(page: Page, root: str, pipeline: Intersections) -> None:
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(root)
    loc = page.locator
    image = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (160, 1)))

    def upload(
        fmt: str = "png", *, portrait: bool = False, **overrides: object
    ) -> dict:
        pipeline.overrides = overrides
        stream = io.BytesIO()
        (image.transpose(Image.Transpose.TRANSPOSE) if portrait else image).save(
            stream, format=fmt
        )
        with page.expect_response("**/api/analyze") as opened:
            loc("#file").set_input_files(
                {
                    "name": "synthetic." + fmt,
                    "mimeType": "image/" + fmt,
                    "buffer": stream.getvalue(),
                }
            )
        expect(loc("#loader")).to_be_hidden()
        return opened.value.json()

    result = upload("png")
    first, second = result["associations"]
    assert first["rib_id"] == "R6" and second["reason"] == "ambiguous_overlap"
    rows = loc(".hit")
    expect(rows.first).to_contain_text("Phát hiện 0,83")
    expect(loc("#inference-info")).to_have_text("S1 · F1 · GPU · 1,25 s")
    expect(loc("#ratio")).to_have_text("0/2")
    expect(rows.first.locator("small")).to_have_css(
        "background-color", "rgb(255, 162, 116)"
    )
    expect(rows.first.locator("small")).to_have_text("AI01")
    loc("#source").click()
    for text in ("SEG-S1", "F1-PROJECTED", "Cục bộ · GPU"):
        expect(loc("#technical")).to_contain_text(text)
    page.keyboard.press("Escape")
    value = f"{first['rib_candidates'][0]['score']:.2f}".replace(".", ",")
    expect(rows.first).to_contain_text("Liên kết " + value)
    expect(rows.last).to_contain_text("Chưa xác định xương")
    expect(rows.last).to_contain_text("Liên kết — · Nhiều xương chồng lấp")
    rows.last.click()
    expect(loc("#selection-label")).to_contain_text("Chưa xác định")
    expect(loc(".rib-side [aria-pressed=true]")).to_have_count(0)
    loc("#reject").click()
    expect(loc("#ratio")).to_have_text("1/2")
    rows.first.click()
    expect(loc("#right-ribs button").nth(5)).to_have_attribute("aria-pressed", "true")
    loc("#accept").click()
    expect(loc("#ratio")).to_have_text("2/2")
    page.keyboard.press("Control+z")
    expect(loc("#ratio")).to_have_text("1/2")
    page.keyboard.press("Control+Shift+z")
    expect(loc("#ratio")).to_have_text("2/2")
    loc("#reset").click()
    loc("#draft-open").click()
    expect(loc("#draft-regions")).to_contain_text("Liên kết " + value)
    expect(loc("#draft-regions")).to_contain_text("Nhiều xương chồng lấp")
    page.evaluate(
        "window.print=()=>{window.draftText=document.querySelector('#printout').textContent}"
    )
    loc("#print").click()
    draft = page.evaluate("window.draftText")
    assert "Phát hiện 0,83" in draft and "Liên kết " + value in draft
    assert "Chưa xác định xương" in draft and "Nhiều xương chồng lấp" in draft
    loc("#close-draft").click()
    loc("#layers summary").click()
    expect(loc("#layer-count")).to_have_text("3/20")
    expect(loc('#layers [aria-label="L1"]')).to_be_disabled()
    loc('#layers [aria-label="R7"]').click()
    expect(loc('#layers [aria-label="Bên phải"]')).to_have_attribute(
        "aria-pressed", "mixed"
    )
    loc("#show-box").uncheck()
    # Hit the intersection with R7 hidden: only R6 is selectable.
    rect = loc("#film").bounding_box()
    assert rect
    s = min(rect["width"] / 256, rect["height"] / 160)
    page.mouse.click(
        rect["x"] + rect["width"] / 2 + 32 * s, rect["y"] + rect["height"] / 2 - 25 * s
    )
    expect(loc("#atlas-caption")).to_have_text("R6")
    expect(rows.first).to_have_class("hit related")
    loc('#layers [aria-label="Bên trái"]').click()
    overlay = Image.open(io.BytesIO(download(page, "composite"))).convert("RGB")
    assert overlay.getpixel((210, 110)) == (210, 210, 210)
    assert overlay.getpixel((100, 55)) != (100, 100, 100)
    saved = json.loads(download(page, "report"))
    assert saved["visible_ribs"] == ["R6"] and saved["masks"] == result["masks"]
    assert saved["associations"] == result["associations"]
    assert [r["decision"] for r in saved["reviews"]] == ["accepted", "rejected"]
    assert saved["boxes"][1]["rib"] is None
    assert saved["boxes"][0]["xyxy"] == first["bbox_xyxy"]
    # Manual center lookup sees hidden L10, without modifying the server decision list.
    loc("#draw").click()
    drag(
        page,
        rect["x"] + rect["width"] / 2 + 76 * s,
        rect["y"] + rect["height"] / 2 + 20 * s,
        20 * s,
        20 * s,
    )
    expect(rows.last.locator("small")).to_have_text("T03")
    expect(loc("#ratio")).to_have_text("2/2")
    edited = json.loads(download(page, "report"))
    assert edited["associations"] == result["associations"]
    assert (
        edited["boxes"][-1]["rib"] == "L10"
        and edited["boxes"][-1]["source"] == "manual"
    )
    loc("#reset").click()
    all_ribs = loc('#layers [aria-label="Tất cả xương"]')
    all_ribs.click()
    expect(loc("#layer-count")).to_have_text("3/20")
    all_ribs.click()
    expect(loc("#show-mask")).not_to_be_checked()
    loc("#opacity").press("Home")
    expect(loc("#layer-count")).to_have_text("0/20")
    loc("#show-mask").check()
    expect(loc("#layer-count")).to_have_text("3/20")
    page.clock.install()
    x = rect["x"] + rect["width"] / 2 - 28 * s
    y = rect["y"] + rect["height"] / 2 - 25 * s
    page.mouse.move(x, y)
    expect(loc("#atlas-caption")).to_have_text("R6")
    loc("#opacity").press("Home")
    page.mouse.move(x + 1, y)
    # Wait through the film's hover debounce, not just the next animation frame.
    page.clock.fast_forward(200)
    expect(loc("#atlas-caption")).to_have_text("")
    page.mouse.click(x + 1, y)
    expect(loc("#atlas-caption")).to_have_text("")
    expect(loc("#selection")).to_be_hidden()
    loc('#layers [aria-label="Bên phải"]').click()
    expect(loc("#layer-count")).to_have_text("1/20")
    upload("jpeg")
    expect(loc("#film-info")).to_contain_text("JPEG")
    expect(loc("#layer-count")).to_have_text("3/20")
    expect(rows.last).to_contain_text("Chưa duyệt")
    expect(loc("#ratio")).to_have_text("0/2")
    expect(loc("#inference-info")).to_have_text("S1 · F0 · GPU · 1,25 s")
    box = {
        "source": "detector",
        "xyxy": [154, 42, 160, 70],
        "score": 0.8,
        "rib": None,
        "association_status": "undetermined",
        "reason": "ambiguous_margin",
    }
    bad_restore = {**result["restore"], "x": [256] * 256}
    for changes, message in (
        ({"restore": bad_restore}, "lớp phủ"),
        ({"masks": None}, "lớp phủ"),
        ({"labels": None}, "lớp phủ"),
        ({"geometry": None}, "lớp phủ"),
        ({"associations": [{**second, "rib_id": "R7"}]}, "phân tích"),
        ({"associations": [None]}, "phân tích"),
        ({"associations": [{**first, "rib_candidates": [None]}]}, "phân tích"),
        ({"associations": [], "boxes": [None]}, "phân tích"),
        ({"boxes": [box]}, "phân tích"),
        ({"detection": "failed"}, "phân tích"),
        ({"sample": True, "detection": "illustration"}, "phân tích"),
        (
            {"associations": [], "boxes": [{**box, "association_score": 0.72}]},
            "phân tích",
        ),
    ):
        upload(**changes)
        expect(loc("#toast")).to_contain_text(message)
        expect(loc("#film-info")).to_contain_text("JPEG")
        expect(rows).to_have_count(2)

    for state, message in (
        ("failed", "Không chạy được"),
        ("unavailable", "Chưa kết nối"),
        ("ok", "Không loại trừ"),
    ):
        for empty in ([], None) if state != "ok" else ([],):
            upload(detection=state, associations=empty)
            expect(loc("#det-note")).to_contain_text(message)
            expect(loc("#count")).to_be_hidden()
            expect(rows).to_have_count(0)
            expect(loc("#show-mask")).to_be_enabled()
            if state != "ok":
                expect(loc("#inference-info")).to_have_text("S1 · GPU · 1,25 s")

    upload(associations=[], masks=[png(np.zeros((160, 256), np.uint8))] * 20)
    expect(loc("#seg-note")).to_contain_text("không trả về vùng")
    expect(loc("#layers")).to_be_hidden()
    expect(loc("#show-mask")).to_be_disabled()
    expect(loc("#opacity")).to_be_disabled()
    no_seg = {
        "segmentation": "failed",
        "masks": None,
        "labels": None,
        "geometry": None,
        "restore": None,
    }
    failed = upload(
        **no_seg, detection="unavailable", associations=None, inference_ms=0
    )
    assert failed["segmentation"] == "failed"
    expect(loc("#toast")).to_contain_text("Vẫn đang hiển thị phim trước")
    expect(loc("#inference-info")).to_have_text("S1 · F1 · GPU · 1,25 s")
    upload(
        **{**no_seg, "segmentation": "unavailable"},
        detection="unavailable",
        associations=None,
        inference_ms=0,
    )
    expect(loc("#inference-info")).to_have_text("")
    expect(loc("#seg-note")).to_contain_text("Chưa kết nối")
    upload(
        portrait=True,
        **no_seg,
        associations=[],
        boxes=[
            box,
            {
                **box,
                "xyxy": [40, 42, 66, 70],
                "association_status": "assigned",
                "rib": "R6",
                "association_score": 0.8,
                "reason": "assigned",
            },
        ],
    )
    expect(rows.first).to_contain_text("Liên kết — · Điểm các ứng viên quá gần nhau")
    expect(rows.last).to_contain_text("Liên kết 0,80")
    expect(loc("#inference-info")).to_have_text("F1 · GPU · 1,25 s")
    expect(loc("#seg-note")).to_contain_text("không thành công")
    # The image ends well before the canvas edge; the badge must fit inside it.
    shot = np.asarray(Image.open(io.BytesIO(loc("#film").screenshot())).convert("RGB"))
    scale = shot.shape[0] / 256
    right = round(shot.shape[1] / 2 + 80 * scale)
    top = round(42 * scale)
    stripe = shot[top - 19 : top - 2, right - 32 : right - 1]
    assert np.any(np.all(stripe == [255, 162, 116], axis=2), axis=0).sum() >= 28
    # Demo/illustration payloads must be rejected in release builds.
    upload(
        sample=True,
        detection="illustration",
        associations=[],
        boxes=[{"source": "illustration", "xyxy": [40, 42, 66, 70], "rib": "R6"}],
    )
    expect(loc("#toast")).to_contain_text("phân tích")
    expect(rows.first.locator("small")).to_have_text("AI01")
    # A network outage and an HTML gateway error must not look like a bad model payload.
    page.route(
        "**/api/analyze",
        lambda route: route.fulfill(
            status=502, content_type="text/html", body="<html>Gateway</html>"
        ),
        times=1,
    )
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    file = {"name": "test.png", "mimeType": "image/png", "buffer": stream.getvalue()}
    loc("#file").set_input_files(file)
    expect(loc("#toast")).to_contain_text("HTTP 502")
    page.route("**/api/analyze", lambda route: route.abort(), times=1)
    loc("#file").set_input_files(file)
    expect(loc("#toast")).to_contain_text("Kiểm tra kết nối")
    expect(rows.first.locator("small")).to_have_text("AI01")
    assert not errors, errors


if __name__ == "__main__":
    pipeline = Intersections.local()
    with (
        TemporaryDirectory() as folder,
        services(Path(folder), pipeline) as origin,
        sync_playwright() as pw,
    ):
        browser = launch_browser(pw)
        try:
            tab = browser.new_page(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            tab.set_default_timeout(6000)
            check(tab, origin, pipeline)
        finally:
            browser.close()
    print("FRAC-04 viewer check passed")
