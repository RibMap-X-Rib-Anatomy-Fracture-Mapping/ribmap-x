"""Optional live Chrome acceptance check against the CC0 sample and local S1 release.

Run separately from the offline pytest suite. No screenshots or downloads are kept.
"""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from _browser import launch_browser
from PIL import Image
from playwright.sync_api import Page, expect, sync_playwright

from ribmapx.app.imaging import sample_bytes

SAMPLE = Path(__file__).resolve().parents[2] / "data/viewer/chest-pa.png"


def download(page: Page, button: str) -> bytes:
    page.locator("#export").click()
    with page.expect_download() as result:
        page.locator("#" + button).click()
    return result.value.path().read_bytes()


def drag(page: Page, x: int, y: int, dx: int, dy: int) -> None:
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=8)
    page.mouse.up()


def check_edits(page: Page) -> None:
    loc, press = page.locator, page.keyboard.press
    boxes = loc(".hit")
    undo, redo = loc("#undo-edit"), loc("#redo-edit")

    def rect() -> list[int]:
        result = json.loads(download(page, "report"))
        assert len(result["boxes"]) == 1
        return result["boxes"][0]["xyxy"]

    loc("#draw").click()
    drag(page, 300, 280, 90, 85)
    expect(boxes).to_have_count(1)
    expect(undo).to_be_enabled()
    expect(redo).to_be_disabled()
    start = rect()
    # Deleting the only box after an export must still trigger the unsaved warning.
    press("Delete")
    expect(boxes).to_have_count(0)
    loc("#file").set_input_files(SAMPLE)
    expect(loc("#confirm")).to_be_visible()
    press("Control+z")
    expect(boxes).to_have_count(0)
    loc("#stay").click()
    press("Control+z")
    expect(loc("#toast")).to_be_hidden()
    assert rect() == start
    press("Control+Shift+z")
    expect(boxes).to_have_count(0)
    undo.click()
    expect(boxes).to_have_count(1)
    expect(redo).to_be_enabled()

    # Every drag commits once, in source pixels. A new edit drops the redo branch.
    drag(page, 340, 320, 50, 30)
    expect(redo).to_be_disabled()
    moved = rect()
    assert moved[0] > start[0] and moved[1] > start[1]
    assert moved[2] - moved[0] == start[2] - start[0]
    assert moved[3] - moved[1] == start[3] - start[1]
    drag(page, 440, 395, 25, 10)
    resized = rect()
    assert resized[:2] == moved[:2]
    assert resized[2] > moved[2] and resized[3] > moved[3]
    press("Control+z")
    assert rect() == moved
    press("Control+z")
    assert rect() == start
    press("Control+z")
    expect(boxes).to_have_count(0)
    expect(undo).to_be_disabled()
    press("Control+y")
    redo.click()
    press("Control+Shift+z")
    assert rect() == resized

    loc("#film").focus()
    press("ArrowRight")
    press("Shift+ArrowUp")
    x, y, r, b = resized
    assert rect() == [x + 1, y, r + 1, b - 1]
    press("Control+z")
    press("Control+z")
    # Cancel a move and a partial new rectangle without undoing a completed edit.
    for key in ("Escape", "Control+z"):
        page.mouse.move(390, 350)
        page.mouse.down()
        page.mouse.move(410, 365, steps=4)
        press(key)
        page.mouse.up()
        assert rect() == resized
    press("b")
    press("Enter")
    press("Control+z")
    expect(loc("#hint")).to_be_hidden()
    expect(boxes).to_have_count(1)
    expect(redo).to_be_enabled()

    # Hovering or looking at the original cannot target an annotation for deletion.
    page.mouse.move(390, 350)
    press("Delete")
    expect(boxes).to_have_count(1)
    page.mouse.click(390, 350)
    expect(loc("#remove-box")).to_be_visible()
    press("1")
    press("Backspace")
    expect(boxes).to_have_count(1)
    press("2")
    press("f")
    loc("#remove-box").click()
    expect(boxes).to_have_count(0)
    undo.click()
    expect(boxes).to_have_count(1)
    press("Backspace")
    expect(boxes).to_have_count(0)
    press("f")
    loc("#undo").click()
    assert rect() == resized
    loc(".delete").click()
    expect(boxes).to_have_count(0)
    loc("#undo").click()
    expect(boxes).to_have_count(1)


def check(page: Page, port: int) -> None:
    sample = sample_bytes(SAMPLE)
    assert sample, "Use --fetch-sample before running the browser smoke test."
    root = f"http://127.0.0.1:{port}/"
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda r: (
            errors.append("unexpected request")
            if not r.url.startswith((root, "blob:", "data:"))
            else None
        ),
    )
    page.goto(root)
    loc = page.locator
    expect(loc(".hit")).to_have_count(2)
    expect(loc("#play")).to_be_visible()
    run_info = loc("#inference-info").inner_text().split(" · ")
    assert run_info[0] in {"S0", "S1"} and run_info[1] in {"CPU", "GPU"}
    assert len(run_info) == 3 and run_info[2].endswith((" ms", " s"))
    expect(loc("#ratio")).to_have_text("0/2")
    for w, h in (
        (320, 568),
        (390, 844),
        (900, 1024),
        (1024, 768),
        (1280, 720),
        (1536, 864),
        (1440, 900),
    ):
        page.set_viewport_size({"width": w, "height": h})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), w
    loc("#play").click()
    loc("#pause").click()
    loc("#scrub").press("End")
    expect(loc("#caption")).to_contain_text("Đối chiếu")
    loc("#stop").click()
    sixth = loc("#right-ribs button").nth(5)
    sixth.hover()
    expect(loc("#atlas-caption")).to_have_text("R6")
    sixth.click()
    mask = Image.open(io.BytesIO(download(page, "binary"))).convert("L")
    report = json.loads(download(page, "report"))
    assert report["sample"] and "image" not in report
    assert len(report["masks"]) == 20
    assert {b["source"] for b in report["boxes"]} == {"illustration"}
    original = Image.open(io.BytesIO(sample))
    raw = Image.open(io.BytesIO(base64.b64decode(report["masks"][5])))
    expected = raw.resize(original.size, Image.Resampling.NEAREST)
    np.testing.assert_array_equal(np.asarray(mask), np.asarray(expected))
    for option in ("composite", "segmented"):
        with Image.open(io.BytesIO(download(page, option))) as exported:
            assert exported.size == original.size
    loc(".hit").last.click()
    expect(loc("#scale")).to_have_text("270%")
    expect(loc("#sides")).to_be_hidden()
    page.keyboard.press("Delete")
    expect(loc(".hit")).to_have_count(2)
    expect(loc("#remove-box")).to_be_hidden()
    expect(loc("#history")).to_be_hidden()
    loc("[data-mode=compare]").click()
    slider = loc("#split input")
    rect = slider.bounding_box()
    assert rect
    page.mouse.move(rect["x"] + 22, 300)
    page.mouse.down()
    page.mouse.move(rect["x"] + 122, 300, steps=10)
    page.mouse.up()
    moved = slider.bounding_box()
    assert moved and abs(moved["x"] - rect["x"] - 100) < 3
    loc("#reset").click()
    expect(loc("#scale")).to_have_text("100%")
    # Upload identical bytes via the ordinary user route. No demo boxes may leak.
    loc("#file").set_input_files(SAMPLE)
    expect(loc("#source")).to_have_text("Phim 01")
    expect(loc(".hit")).to_have_count(0)
    expect(loc("#play")).to_be_hidden()
    expect(loc("#det-note")).to_contain_text("Chưa kết nối")
    check_edits(page)
    for key in ("b", "Enter", "ArrowUp", "ArrowUp", "ArrowLeft", "ArrowLeft", "Enter"):
        page.keyboard.press(key)
    expect(loc(".hit")).to_have_count(2)
    loc("#file").set_input_files(
        {"name": "broken.jpg", "mimeType": "image/jpeg", "buffer": b"invalid"}
    )
    loc("#leave").click()
    expect(loc("#toast")).to_contain_text("phim trước")
    expect(loc(".hit")).to_have_count(2)
    page.keyboard.press("Control+z")
    expect(loc(".hit")).to_have_count(1)
    page.keyboard.press("Control+y")
    expect(loc(".hit")).to_have_count(2)
    page.keyboard.press("[")
    expect(loc("#selection-label")).to_contain_text("Vùng 01")
    page.keyboard.press("]")
    expect(loc("#selection-label")).to_contain_text("Vùng 02")
    result = json.loads(download(page, "report"))
    assert not result["sample"] and result["masks"] == report["masks"]
    assert len(result["boxes"]) == 2 and all(
        b["source"] == "manual" for b in result["boxes"]
    )
    # A successful switch to a new film must discard all history and selection.
    loc("#file").set_input_files(SAMPLE)
    expect(loc("#source")).to_have_text("Phim 02")
    page.keyboard.press("Control+z")
    page.keyboard.press("Control+y")
    expect(loc(".hit")).to_have_count(0)
    expect(loc("#selection")).to_be_hidden()
    expect(loc("#history")).to_be_hidden()
    assert not errors, errors


def check_touch(page: Page, port: int) -> None:
    page.goto(f"http://127.0.0.1:{port}/")
    loc = page.locator
    expect(loc(".hit")).to_have_count(2)
    loc("#draw").tap()
    page.touchscreen.tap(160, 250)
    loc("#cancel-draw").tap()
    expect(loc("#history")).to_be_hidden()
    loc("#draw").tap()
    page.touchscreen.tap(140, 382)
    page.touchscreen.tap(202, 430)
    expect(loc(".hit")).to_have_count(3)
    expect(loc("#ratio")).to_have_text("0/2")
    badges = loc(".hit small")
    expect(badges.first).to_have_css("background-color", "rgb(192, 172, 255)")
    expect(badges.last).to_have_css("background-color", "rgb(101, 228, 191)")
    controls = loc("#selection").bounding_box()
    assert controls and controls["y"] + controls["height"] < 382
    loc("#remove-box").tap()
    expect(loc(".hit")).to_have_count(2)
    loc("#undo-edit").tap()
    expect(loc(".hit")).to_have_count(3)
    loc("#redo-edit").tap()
    expect(loc(".hit")).to_have_count(2)
    for width in (320, 390, 650, 901, 1024, 1280):
        page.set_viewport_size({"width": width, "height": 844})
        assert loc(".toolbar").evaluate("el => el.scrollWidth <= el.clientWidth")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--timeout", type=int, help="Action and assertion timeout in milliseconds"
    )
    args = parser.parse_args()
    if args.timeout is not None:
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        expect.set_options(timeout=args.timeout)
    with sync_playwright() as pw:
        browser = launch_browser(pw)
        try:
            page = browser.new_page()
            page.set_default_timeout(args.timeout or 8000)
            check(page, args.port)
            touch = browser.new_page(
                has_touch=True,
                is_mobile=True,
                reduced_motion="reduce",
                viewport={"width": 390, "height": 844},
            )
            touch.set_default_timeout(args.timeout or 8000)
            check_touch(touch, args.port)
        finally:
            browser.close()
    print("Viewer smoke passed")


if __name__ == "__main__":
    main()
