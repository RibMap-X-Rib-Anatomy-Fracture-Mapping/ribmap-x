"""Display QA on synthetic intensity ramps and geometric masks; no clinical images."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ribmapx.drr.fracture_overlay import write_overlay


@pytest.fixture
def phantom(tmp_path):
    # Narrow 16-bit signal range with isolated saturated pixels, MONOCHROME2.
    y, x = np.indices((120, 160))
    pixels = np.uint16(4000 + x + y // 6)
    pixels[0, :2] = [0, 65535]
    image = tmp_path / "phantom.png"
    Image.fromarray(pixels).save(image)
    masks = tmp_path / "masks"
    masks.mkdir()
    lesions = []
    for iid, rib, code, selected, uv, loss in [
        (12, "R4", 2, (x == y + 5) & (y >= 15) & (y < 80), (52, 47), None),
        (14, "L3", 3, (abs(x - 62) < 5) & (abs(y - 57) < 6), (62, 57), None),
        (27, None, -1, x < 0, (0.1, 78.3), "subpixel_between_rays"),
        (31, "R12", 1, x < 0, (-60, 30), "outside_detector_fov"),
    ]:
        ys, xs = np.where(selected)
        box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if xs.size else None
        rel = Path("masks") / f"{iid}.png"
        Image.fromarray(selected).save(tmp_path / rel)
        lesions.append(
            {
                "instance_id": iid,
                "rib_id": rib,
                "label_code": code,
                "mask_path": str(rel),
                "bbox_xyxy": box,
                "projected_centroid_uv": uv,
                "threshold_qa": {"loss_reason": loss},
            }
        )
    return image, lesions


def test_windowed_pixel_grid_contours_and_true_overlap(tmp_path, phantom):
    image, lesions = phantom
    source = image.read_bytes()
    path = tmp_path / "overlay.png"
    digest = write_overlay(image, lesions, tmp_path, path)
    assert source == image.read_bytes()
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as output:
        rgb = np.asarray(output)
    # Narrow input range is expanded without reversing polarity or using outliers.
    assert tuple(rgb[10, 0]) == (0, 0, 0)
    assert tuple(rgb[115, 159]) == (255, 255, 255)
    midpoint = rgb[60, 80]
    assert 115 <= midpoint[0] <= 140 and np.ptp(midpoint) == 0
    # Exact one-pixel diagonal lies strictly inside the first box, not on its edge.
    assert np.ptp(rgb[30, 35]) > 0 and np.ptp(rgb[30, 36]) == 0
    # Interior crossing is highlighted; a box intersection without mask overlap isn't.
    assert tuple(rgb[57, 62]) != tuple(rgb[30, 35])
    assert np.ptp(rgb[57, 62]) > 0 and np.ptp(rgb[57, 63]) == 0
    assert np.ptp(rgb[78, 0]) > 0  # In-FOV cross, right at the edge.
    assert np.ptp(rgb[30, 0]) == 0  # Off-FOV centroid was not clamped into view.


def test_crowded_unboxed_rows_remain_distinct(tmp_path, phantom):
    image, lesions = phantom
    # All centers intentionally coincide outside the FOV; several color cycles.
    lost = [dict(lesions[-1], instance_id=i) for i in range(16)]

    def render(name):
        path = tmp_path / name
        write_overlay(image, lost, tmp_path, path)
        with Image.open(path) as out:
            return np.asarray(out)

    base = render("crowded.png")
    ys_changed = []
    for i, key, value in [
        (1, "instance_id", 7),
        (6, "rib_id", "L12"),
        (15, "label_code", 4),
    ]:
        old = lost[i][key]
        lost[i][key] = value
        amended = render(f"edit_{key}.png")
        lost[i][key] = old
        ys, xs = np.where(np.any(base != amended, axis=2))
        assert xs.min() >= 160  # Identity edits do not affect detector pixels.
        assert ys.min() > 0 and ys.max() < base.shape[0] - 1
        ys_changed.append((ys.min(), ys.max()))
    assert ys_changed[0][1] < ys_changed[1][0] < ys_changed[1][1] < ys_changed[2][0]


def test_source_cannot_be_overwritten_via_alias(tmp_path, phantom):
    image, lesions = phantom
    alias = tmp_path / "alias.png"
    alias.hardlink_to(image)
    original = image.read_bytes()
    with pytest.raises(ValueError, match="source radiograph"):
        write_overlay(image, lesions, tmp_path, alias)
    assert image.read_bytes() == original
