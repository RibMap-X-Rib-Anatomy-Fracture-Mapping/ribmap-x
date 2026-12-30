"""APP-04 end-to-end browser verification: release empty state, batch queue, consistency & live mode."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from _browser import launch_browser
from check_viewer import download, drag
from check_workbench import services, synthetic
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

from ribmapx.app.imaging import Film, png, presentation
from ribmapx.app.inference import Pipeline, restore_indices
from ribmapx.association.matcher import associate_detections
from ribmapx.preprocessing.vindr import LABELS

SAMPLE = Path(__file__).resolve().parents[2] / "data/viewer/chest-pa.png"


class _ConsistencyPipeline(Pipeline):
    def analyze(self, film: Film, *, sample: bool = False) -> dict:
        if sample:
            raise ValueError("Demo/sample mode is disabled")
        h, w = film.pixels.shape
        masks = np.zeros((20, h, w), dtype=np.uint8)
        masks[5, int(h * 0.22) : int(h * 0.52), int(w * 0.12) : int(w * 0.44)] = 1
        # Asymmetric corner markers expose clipping, rotation and mirroring.
        masks[5, :2, :3] = 1
        masks[5, :4, -5:] = 1
        masks[5, -6:, :7] = 1
        masks[5, -8:, -9:] = 1
        masks[6, int(h * 0.50) : int(h * 0.72), int(w * 0.24) : int(w * 0.44)] = 1
        masks[15, int(h * 0.28) : int(h * 0.55), int(w * 0.62) : int(w * 0.88)] = 1
        b1 = [int(w * 0.18), int(h * 0.27), int(w * 0.34), int(h * 0.42)]
        b2 = [int(w * 0.26), int(h * 0.48), int(w * 0.42), int(h * 0.64)]
        rows = associate_detections([b1, b2], [0.85, 0.62], masks)
        return {
            **presentation(film),
            "sample": False,
            "original_shape_hw": [h, w],
            "segmentation_model": "SEG-S1",
            "detection_model": "F1-PROJECTED",
            "score_threshold": 0.5,
            "device": "cpu",
            "detector_device": "cpu",
            "inference_ms": 420.0,
            "segmentation": "ok",
            "detection": "ok",
            "labels": LABELS,
            "geometry": {"resized_shape": [h, w]},
            "restore": restore_indices((h, w), (h, w)),
            "masks": [png(m * 255) for m in masks],
            "associations": [row.to_dict() for row in rows],
            "boxes": [],
        }


def _film_screen_point(
    page: Page, img_x: float, img_y: float, w: int, h: int
) -> tuple[float, float]:
    """Read exact viewport coordinates for an image pixel matching Viewport.transform()."""
    return page.evaluate(
        """([ix, iy, iw, ih]) => {
          const c = document.getElementById('film')
          const r = c.getBoundingClientRect()
          const scaleText = document.getElementById('scale').textContent
          const zoom = parseFloat(scaleText) / 100
          const s = Math.min(r.width / iw, r.height / ih) * zoom
          return [r.left + (r.width - iw * s) / 2 + ix * s, r.top + (r.height - ih * s) / 2 + iy * s]
        }""",
        [img_x, img_y, w, h],
    )


def _check_release_empty_state(page: Page) -> None:
    loc = page.locator
    expect(loc("#empty")).to_be_visible()
    expect(loc("#pick")).to_be_visible()
    expect(loc("#pick-folder")).to_be_visible()
    expect(loc("#results-panel")).to_be_hidden()
    expect(loc("#filmstrip")).to_be_hidden()
    for removed in ("#play", "#tour", "#demo"):
        assert loc(removed).count() == 0, f"Demo element leaked: {removed}"
    assert page.evaluate("fetch('/api/sample').then(r => r.status)") == 404


def _check_batch_ux(page: Page, png_bytes: bytes, dcm_raw: bytes) -> None:
    loc = page.locator
    press = page.keyboard.press

    # Reset cleanly to the release empty state
    if not loc("#filmstrip").is_visible():
        loc("#toggle-queue").click()
    loc("#batch-clear").click()
    if loc("#confirm").is_visible():
        loc("#leave").click()
    expect(loc("#empty")).to_be_visible()

    # Upload 3 films at once (2 PNGs + 1 synthetic DICOM)
    analyze_hits = 0

    def count_analyze(req) -> None:
        nonlocal analyze_hits
        if "/api/analyze" in req.url:
            analyze_hits += 1

    page.on("request", count_analyze)
    loc("#file").set_input_files(
        [
            {
                "name": "SECRET_CASE_01.png",
                "mimeType": "image/png",
                "buffer": png_bytes,
            },
            {
                "name": "SECRET_CASE_02.png",
                "mimeType": "image/png",
                "buffer": png_bytes,
            },
            {
                "name": "SECRET_CASE_03.dcm",
                "mimeType": "application/dicom",
                "buffer": dcm_raw,
            },
        ]
    )
    expect(loc("#filmstrip")).to_be_visible()
    expect(loc(".study-card")).to_have_count(3)
    expect(loc("#batch-counter")).to_have_text("1 / 3")
    expect(loc("#source")).to_have_text("Phim 01")
    expect(loc("#batch-run")).to_contain_text("Phân tích (2)")
    expect(loc(".hit")).to_have_count(2)
    assert analyze_hits == 1, f"Expected 1 initial analyze call, got {analyze_hits}"

    # Add manual box & draft note on Phim 01
    loc("#draw").click()
    x1, y1 = _film_screen_point(page, 260, 90, 360, 240)
    x2, y2 = _film_screen_point(page, 310, 140, 360, 240)
    drag(page, round(x1), round(y1), round(x2 - x1), round(y2 - y1))
    expect(loc(".hit")).to_have_count(3)
    loc("#draft-open").click()
    loc("#draft-fields textarea").nth(3).fill("batch-film-1-note")
    loc("#close-draft").click()

    # Switch to Phim 02 -> analyzes fresh with zero leak of Phim 01 edits/draft
    press("PageDown")
    expect(loc("#source")).to_have_text("Phim 02")
    expect(loc("#batch-counter")).to_have_text("2 / 3")
    expect(loc(".hit")).to_have_count(2)
    loc("#draft-open").click()
    expect(loc("#draft-fields textarea").nth(3)).to_have_value("")
    loc("#close-draft").click()
    assert analyze_hits == 2

    # Switch back to Phim 01 -> instant cache hit (0 new /api/analyze requests) + edits preserved
    press("PageUp")
    expect(loc("#source")).to_have_text("Phim 01")
    expect(loc(".hit")).to_have_count(3)
    loc("#draft-open").click()
    expect(loc("#draft-fields textarea").nth(3)).to_have_value("batch-film-1-note")
    loc("#close-draft").click()
    assert analyze_hits == 2, (
        f"Expected cached switch with 0 API calls, got {analyze_hits}"
    )

    # Batch run finishes remaining queued Phim 03 (DICOM)
    loc("#batch-run").click()
    expect(loc("#batch-summary")).to_contain_text("3 phim · sẵn sàng")
    expect(loc("#batch-run")).to_be_hidden()

    # Filter & search
    loc(".filter-chips button[data-filter='flagged']").click()
    expect(loc(".study-card")).to_have_count(3)
    loc(".filter-chips button[data-filter='error']").click()
    expect(loc(".study-card")).to_have_count(0)
    expect(loc("#filmstrip-empty")).to_be_visible()
    loc(".filter-chips button[data-filter='all']").click()
    expect(loc(".study-card")).to_have_count(3)

    # Privacy toggle hides local filenames
    expect(loc(".study-name").first).to_contain_text("SECRET_CASE_01.png")
    loc("#batch-privacy").click()
    expect(loc(".study-name").first).to_have_text("film-01")
    loc("#batch-privacy").click()

    # Switch dock left <-> bottom & check responsive zero horizontal overflow
    loc("#batch-dock").click()
    expect(loc("body")).to_have_class(
        re.compile(r"(?=.*\bdock-bottom\b)(?=.*\bhas-filmstrip\b)")
    )
    for vw, vh in ((1440, 900), (1120, 760), (900, 760), (390, 844)):
        page.set_viewport_size({"width": vw, "height": vh})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            vw,
            vh,
        )
    page.set_viewport_size({"width": 1440, "height": 900})
    loc("#batch-dock").click()
    expect(loc("body")).to_have_class(
        re.compile(r"(?=.*\bdock-left\b)(?=.*\bhas-filmstrip\b)")
    )

    # Set Phim 02 as Prior from the batch card (reference-only, no AI on prior)
    with page.expect_response("**/api/reference") as prior_resp:
        loc(".study-card[data-id='2'] .study-prior-btn").click()
    assert prior_resp.value.status == 200
    assert "boxes" not in prior_resp.value.json()
    expect(loc("#prior")).to_be_visible()
    loc("#drop-prior").click()

    # Batch export JSON & CSV must NOT contain local filenames
    batch_json_raw = download(page, "export-batch-json").decode("utf-8")
    assert "SECRET_CASE_" not in batch_json_raw
    batch_json = json.loads(batch_json_raw)
    assert batch_json["count"] == 3 and batch_json["analyzed_count"] == 3
    assert [f["film_id"] for f in batch_json["films"]] == [
        "film-01",
        "film-02",
        "film-03",
    ]

    batch_csv = download(page, "export-batch-csv").decode("utf-8-sig")
    assert "SECRET_CASE_" not in batch_csv
    assert "film-01" in batch_csv and "film-03" in batch_csv

    # Dirty confirm guard on removing Phim 01
    loc(".study-card[data-id='1'] .study-remove").click()
    expect(loc("#confirm")).to_be_visible()
    loc("#stay").click()
    expect(loc(".study-card")).to_have_count(3)

    # Collapse / expand filmstrip with Q
    press("q")
    expect(loc("#filmstrip")).to_be_hidden()
    press("q")
    expect(loc("#filmstrip")).to_be_visible()

    page.remove_listener("request", count_analyze)


def _check_offline_consistency(page: Page, root: str) -> None:
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(root)
    loc = page.locator
    press = page.keyboard.press

    # 1. Verify /api/health and demo-free release empty state
    health = page.evaluate("fetch('/api/health').then(r => r.json())")
    assert health["status"] == "ok" and health["version"] == "1.0.0"
    _check_release_empty_state(page)

    # 2. Upload non-square PNG (360 x 240)
    w, h = 360, 240
    arr = np.tile(np.linspace(20, 235, w, dtype=np.uint8), (h, 1))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    with page.expect_response("**/api/analyze"):
        loc("#file").set_input_files(
            {"name": "consistency.png", "mimeType": "image/png", "buffer": png_bytes}
        )
    expect(loc(".hit")).to_have_count(2)

    base_json = json.loads(download(page, "report"))
    base_seg_bytes = download(page, "segmented")
    base_comp = Image.open(io.BytesIO(download(page, "composite")))
    assert base_comp.size == (w, h)

    loc("#right-ribs button").nth(5).click()
    base_r6_bytes = download(page, "binary")
    expected = np.zeros((h, w), dtype=np.uint8)
    expected[52:124, 43:158] = 255
    expected[:2, :3] = expected[:4, -5:] = 255
    expected[-6:, :7] = expected[-8:, -9:] = 255
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(base_r6_bytes)).convert("L")), expected
    )
    assert base_json["associations"][0]["bbox_xyxy"] == [64, 64, 122, 100]
    loc("#clear-selection").click()
    page.evaluate(
        "window.print=()=>{window.printed=document.querySelector('#printout').textContent}"
    )
    loc("#draft-open").click()
    loc("#draft-fields textarea").nth(3).fill("synthetic-first-film")
    loc("#print").click()
    printed = page.evaluate("window.printed")
    assert "SEG-S1" in printed and "F1-PROJECTED" in printed
    assert "Báo cáo đọc phim" in printed
    assert "ngưỡng 0.50000" in printed and "synthetic-first-film" in printed
    loc("#close-draft").click()

    # 3. Zoom + Pan + hit-test consistency
    press("+")
    press("+")
    press("+")
    expect(loc("#scale")).not_to_have_text("100%")
    box = loc("#film").bounding_box()
    assert box
    drag(
        page,
        round(box["x"] + box["width"] / 2),
        round(box["y"] + box["height"] / 2),
        -45,
        25,
    )
    press("ArrowLeft")
    zoom_json = json.loads(download(page, "report"))
    assert zoom_json["masks"] == base_json["masks"]
    assert zoom_json["associations"] == base_json["associations"]
    assert zoom_json["restore"] == base_json["restore"]

    press("0")
    loc("#draw").click()
    x1, y1 = _film_screen_point(page, 260, 90, w, h)
    x2, y2 = _film_screen_point(page, 310, 140, w, h)
    drag(page, round(x1), round(y1), round(x2 - x1), round(y2 - y1))
    expect(loc(".hit")).to_have_count(3)
    manual_json = json.loads(download(page, "report"))
    mx1, my1, mx2, my2 = manual_json["boxes"][-1]["xyxy"]
    np.testing.assert_allclose([mx1, my1, mx2, my2], [260, 90, 310, 140], atol=1)
    press("Control+z")
    expect(loc(".hit")).to_have_count(2)

    # 4. Contrast / Brightness / Invert invariance on PNG
    canvas_before = loc("#film").screenshot()
    loc("#tune").click()
    loc("#brightness").fill("140")
    loc("#brightness").dispatch_event("input")
    loc("#contrast").fill("180")
    loc("#contrast").dispatch_event("input")
    loc("#invert").check()
    press("Escape")
    canvas_after = loc("#film").screenshot()
    assert canvas_before != canvas_after, "Tone controls did not visually update canvas"
    tone_json = json.loads(download(page, "report"))
    tone_seg_bytes = download(page, "segmented")
    tone_comp = Image.open(io.BytesIO(download(page, "composite")))
    assert tone_json["masks"] == base_json["masks"]
    assert tone_json["associations"] == base_json["associations"]
    assert tone_seg_bytes == base_seg_bytes
    assert tone_comp.size == (w, h)
    loc("#right-ribs button").nth(5).click()
    assert download(page, "binary") == base_r6_bytes
    loc("#clear-selection").click()
    press("0")

    # 5. Window resize + fullscreen toggle invariance
    for vw, vh in ((1920, 1080), (1120, 700), (1280, 800), (900, 760)):
        page.set_viewport_size({"width": vw, "height": vh})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (
            vw,
            vh,
        )
    press("f")
    expect(loc("body")).to_have_class(re.compile(r"\bfocus\b"))
    press("f")
    expect(loc("body")).not_to_have_class(re.compile(r"\bfocus\b"))
    resize_json = json.loads(download(page, "report"))
    assert resize_json["masks"] == base_json["masks"]
    assert resize_json["associations"] == base_json["associations"]
    page.set_viewport_size({"width": 1440, "height": 900})

    # 6. DICOM Window/Level invariance + zero cross-film draft leak
    dcm_raw = synthetic()
    with page.expect_response("**/api/analyze"):
        loc("#file").set_input_files(
            {"name": "synth.dcm", "mimeType": "application/dicom", "buffer": dcm_raw}
        )
    expect(loc("#window-info")).to_have_text("W 4096 L 2048")
    dcm_base = json.loads(download(page, "report"))
    assert "synthetic-first-film" not in json.dumps(dcm_base)
    loc("#draft-open").click()
    expect(loc("#draft-fields textarea").nth(3)).to_have_value("")
    loc("#print").click()
    assert "synthetic-first-film" not in page.evaluate("window.printed")
    loc("#close-draft").click()
    loc("#tune").click()
    loc("#window-preset").select_option("1")
    press("Escape")
    expect(loc("#window-info")).to_have_text("W 1024 L 1024")
    dcm_wl = json.loads(download(page, "report"))
    assert dcm_wl["masks"] == dcm_base["masks"]
    assert dcm_wl["associations"] == dcm_base["associations"]
    assert dcm_wl["window"]["width"] == 1024

    # 7. Abnormal error UX: 422 corrupt, 413 oversized, 503 OOM keep prior study intact
    loc("#file").set_input_files(
        {"name": "bad.png", "mimeType": "image/png", "buffer": b"corrupt"}
    )
    expect(loc("#toast")).to_contain_text("phim trước")
    expect(loc("#window-info")).to_have_text("W 1024 L 1024")

    for status_code, msg in (
        (413, "Chọn tệp tối đa 32 MB."),
        (503, "Không đủ bộ nhớ để xử lý phim."),
    ):
        page.route(
            "**/api/analyze",
            lambda route, _req, sc=status_code, m=msg: route.fulfill(
                status=sc,
                content_type="application/json",
                body=json.dumps({"error": m}),
            ),
            times=1,
        )
        loc("#file").set_input_files(
            {"name": "retry.png", "mimeType": "image/png", "buffer": png_bytes}
        )
        expect(loc("#toast")).to_contain_text(msg)
        expect(loc("#window-info")).to_have_text("W 1024 L 1024")

    # 8. Full multi-image batch queue UX
    _check_batch_ux(page, png_bytes, dcm_raw)
    assert not errors, errors


def _check_live(page: Page, port: int, *, expect_ai: bool) -> None:
    import urllib.request

    assert SAMPLE.is_file(), f"Missing radiograph at {SAMPLE}"
    root = f"http://127.0.0.1:{port}/"
    errors: list[str] = []
    page.on("pageerror", lambda err: errors.append(str(err)))

    page.goto(root)
    health = page.evaluate("fetch('/api/health').then(r => r.json())")
    assert health["status"] == "ok" and health["segmentation_ready"] is True
    assert health["detection_ready"] is True
    _check_release_empty_state(page)

    start = page.evaluate("performance.now()")
    with page.expect_response("**/api/analyze") as resp_info:
        page.locator("#file").set_input_files(SAMPLE)
    assert resp_info.value.status == 200
    expect(page.locator("#loader")).to_be_hidden()
    expect(page.locator("#source")).to_have_text("Phim 01")
    expect(page.locator("#film")).to_be_visible()
    elapsed = page.evaluate(
        """start => new Promise(resolve => requestAnimationFrame(() =>
            requestAnimationFrame(() => resolve(performance.now() - start))))""",
        start,
    )
    print(f"Upload to visible canvas (including automation): {elapsed:.1f} ms")

    req = urllib.request.Request(
        f"{root}api/analyze",
        data=SAMPLE.read_bytes(),
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as api_resp:
        assert api_resp.status == 200
        api_body = json.loads(api_resp.read().decode("utf-8"))

    assert api_body["segmentation"] == "ok" and len(api_body["masks"]) == 20
    assert api_body["detection"] == "ok" and not api_body["sample"]
    if expect_ai:
        assert (api_body["segmentation_model"], api_body["detection_model"]) == (
            "SEG-S0",
            "F0",
        )
        assert api_body["score_mode"] == "val_fp_0.5"
        assert abs(api_body["score_threshold"] - 0.4016313553) < 1e-6
        assert len(api_body["associations"]) == 1
        row = api_body["associations"][0]
        assert row["rib_id"] == "L5" and row["status"] == "assigned"
        np.testing.assert_allclose(
            row["bbox_xyxy"], [1940.65, 669.97, 2179.79, 1144.18], atol=1
        )
        assert abs(row["det_score"] - 0.5665) < 0.005
        expect(page.locator(".hit")).to_have_count(len(api_body["associations"]))
    else:
        assert (api_body["segmentation_model"], api_body["detection_model"]) == (
            "SEG-S1",
            "F1-PROJECTED",
        )
        assert api_body["score_threshold"] == 0.50 and not api_body["associations"]

    base_json = json.loads(download(page, "report"))
    assert base_json["associations"] == api_body["associations"]
    assert base_json["masks"] == api_body["masks"]
    assert base_json["association_masks_native"] == api_body["association_masks_native"]
    if expect_ai:
        assert base_json["boxes"][0]["source"] == "detector"
        page.locator("#left-ribs button").nth(4).click()
        raw = download(page, "association-mask")
        assert raw == base64.b64decode(base_json["association_masks_native"]["L5"])
        native = np.asarray(Image.open(io.BytesIO(raw)))
        assert native.shape == (1956, 2412)
        x, y, xx, yy = row["bbox_xyxy"]
        pixels = np.count_nonzero(
            native[int(y) : int(np.ceil(yy)), int(x) : int(np.ceil(xx))]
        )
        assert pixels == row["rib_candidates"][0]["intersection_pixels"]
        page.locator("#clear-selection").click()

    page.locator("#plus").click()
    page.locator("#tune").click()
    page.locator("#contrast").fill("160")
    page.locator("#contrast").dispatch_event("input")
    page.keyboard.press("Escape")
    page.set_viewport_size({"width": 1200, "height": 760})
    after_json = json.loads(download(page, "report"))
    assert after_json["associations"] == api_body["associations"]
    assert after_json["masks"] == api_body["masks"]

    comp = Image.open(io.BytesIO(download(page, "composite")))
    assert comp.size == (api_body["width"], api_body["height"])
    assert not errors, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Run against a live viewer server"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--timeout", type=int, default=12000)
    parser.add_argument("--expect-ai", action="store_true")
    args = parser.parse_args()

    expect.set_options(timeout=args.timeout)
    with sync_playwright() as pw:
        browser = launch_browser(pw)
        try:
            tab = browser.new_page(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            tab.set_default_timeout(args.timeout)
            if args.live:
                _check_live(tab, args.port, expect_ai=args.expect_ai)
            else:
                with (
                    TemporaryDirectory() as folder,
                    services(Path(folder), _ConsistencyPipeline.local()) as origin,
                ):
                    _check_offline_consistency(tab, origin)
                    dense = browser.new_page(
                        viewport={"width": 1440, "height": 900},
                        device_scale_factor=2,
                        reduced_motion="reduce",
                    )
                    dense.set_default_timeout(args.timeout)
                    _check_offline_consistency(dense, origin)
        finally:
            browser.close()
    print(f"Release E2E browser check passed ({'live' if args.live else 'offline'})")


if __name__ == "__main__":
    main()
