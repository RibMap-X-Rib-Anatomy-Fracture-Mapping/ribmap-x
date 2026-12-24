"""Chrome acceptance check: synthetic intersections through the real FRAC-04 matcher."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_viewer import download
from check_workbench import services
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

from ribmapx.app.imaging import Film, png, presentation
from ribmapx.app.inference import Pipeline, restore_indices
from ribmapx.association.matcher import associate_detections
from ribmapx.preprocessing.vindr import LABELS


class Intersections(Pipeline):
    scenario = "overlap"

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
            "device": "cuda:0",
            "inference_ms": 1250,
            "segmentation": "ok",
            "detection": "ok",
            "labels": LABELS,
            "geometry": {"resized_shape": [h, w]},
            "restore": restore_indices((h, w), (h, w)),
            "masks": [png(m * 255) for m in masks],
            "associations": [row.to_dict() for row in rows],
        }
        if self.scenario == "misaligned":
            response["restore"]["x"][-1] = w
        elif self.scenario == "contradictory":
            response["associations"][1]["rib_id"] = "R7"
        elif self.scenario == "failed":
            del response["associations"]
            response.update(detection="failed", boxes=[])
        return response


def check(page: Page, root: str, pipeline: Intersections) -> None:
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(root)
    loc = page.locator
    image = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (160, 1)))

    def upload(fmt: str) -> dict:
        stream = io.BytesIO()
        image.save(stream, format=fmt)
        with page.expect_response("**/api/analyze") as opened:
            loc("#file").set_input_files(
                {
                    "name": "synthetic." + fmt,
                    "mimeType": "image/" + fmt,
                    "buffer": stream.getvalue(),
                }
            )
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
    value = f"{first['rib_candidates'][0]['score']:.5f}".rstrip("0").replace(".", ",")
    expect(rows.first).to_contain_text("Liên kết " + value)
    expect(rows.last).to_contain_text("Chưa xác định xương")
    expect(rows.last).to_contain_text("Liên kết — · Nhiều xương chồng lấp")
    rows.last.click()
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
    all_ribs = loc('#layers [aria-label="Tất cả xương"]')
    all_ribs.click()
    expect(loc("#layer-count")).to_have_text("3/20")
    all_ribs.click()
    expect(loc("#show-mask")).not_to_be_checked()
    loc("#show-mask").check()
    expect(loc("#layer-count")).to_have_text("3/20")
    loc('#layers [aria-label="Bên phải"]').click()
    expect(loc("#layer-count")).to_have_text("1/20")
    upload("jpeg")
    expect(loc("#film-info")).to_contain_text("JPEG")
    expect(loc("#layer-count")).to_have_text("3/20")
    expect(rows.last).to_contain_text("Chưa duyệt")
    expect(loc("#ratio")).to_have_text("0/2")
    expect(loc("#inference-info")).to_have_text("S1 · F0 · GPU · 1,25 s")
    for scenario, message in (
        ("misaligned", "lớp phủ"),
        ("contradictory", "phân tích"),
    ):
        pipeline.scenario = scenario
        upload("png")
        expect(loc("#toast")).to_contain_text(message)
        expect(loc("#film-info")).to_contain_text("JPEG")
        expect(rows).to_have_count(2)
    pipeline.scenario = "failed"
    upload("png")
    expect(loc("#det-note")).to_contain_text("Không chạy được")
    expect(loc("#inference-info")).to_have_text("S1 · GPU · 1,25 s")
    expect(loc("#count")).to_be_hidden()
    expect(rows).to_have_count(0)
    expect(loc("#show-mask")).to_be_enabled()
    assert not errors, errors


if __name__ == "__main__":
    pipeline = Intersections.local()
    with (
        TemporaryDirectory() as folder,
        services(Path(folder), pipeline) as origin,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(channel="chrome", headless=True)
        try:
            tab = browser.new_page(
                viewport={"width": 1440, "height": 900}, reduced_motion="reduce"
            )
            tab.set_default_timeout(6000)
            check(tab, origin, pipeline)
        finally:
            browser.close()
    print("FRAC-04 viewer check passed")
