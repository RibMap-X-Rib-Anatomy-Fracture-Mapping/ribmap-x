"""Analytic CT-grid phantoms for FRAC-02; no clinical images or labels required."""

from dataclasses import replace

import numpy as np
import pytest

from ribmapx.drr.fracture_projection import project_instances
from ribmapx.drr.renderer import DRRCameraConfig, compute_pa_camera_rays


@pytest.fixture
def aligned_grid():
    # One detector pixel per (x,z) voxel face; posterior depth is 0.25 mm/voxel.
    shape = (8, 8, 5)
    spacing = (1.5, 0.25, 2.0)
    camera = DRRCameraConfig(
        projection_mode="orthographic_pa",
        centering_mode="volume_center",
        sdd_mm=80.0,
        sod_mm=50.0,
        detector_width_mm=shape[0] * spacing[0],
        detector_height_mm=shape[2] * spacing[2],
        output_width=shape[0],
        output_height=shape[2],
        mask_hit_threshold_mm=0.5,
    )
    return np.zeros(shape, np.int32), np.zeros(shape, np.uint8), spacing, camera


def test_instances_preserve_shapes_depth_overlap_and_border_boxes(aligned_grid):
    instances, ribs, spacing, camera = aligned_grid
    instances[5:8, 1:3, 4] = 7
    instances[5, 1:3, 3] = 7
    instances[7, 5:7, 3:5] = 42
    ribs[instances == 7] = 13  # R1, at a different depth from L12.
    ribs[instances == 42] = 12

    _, rows = project_instances(instances, ribs, spacing, camera, threshold_mm=0.25)

    assert sorted(row["instance_id"] for row in rows) == [7, 42]
    first, second = sorted(rows, key=lambda row: row["instance_id"])
    left_shape = np.zeros((5, 8), bool)
    left_shape[0, 5:8] = left_shape[1, 5] = True
    right_shape = np.zeros_like(left_shape)
    right_shape[:2, 7] = True
    for row, mask, peer in ((first, left_shape, 42), (second, right_shape, 7)):
        assert row["mask"].dtype == np.bool_
        np.testing.assert_array_equal(row["mask"], mask)
        assert row["threshold_qa"]["overlap_pixels"] == 1
        assert row["threshold_qa"]["overlapping_instance_ids"] == [peer]
    assert first["bbox_xyxy"] == [5, 0, 8, 2]
    assert second["bbox_xyxy"] == [7, 0, 8, 2]
    assert (first["voxel_count"], second["voxel_count"]) == (8, 4)
    assert (first["rib_id"], second["rib_id"]) == ("R1", "L12")


@pytest.mark.parametrize(
    ("threshold", "columns", "bbox"),
    [
        (0.0, [2, 3], [2, 3, 4, 4]),
        (0.25, [2, 3], [2, 3, 4, 4]),
        (0.5, [3], [3, 3, 4, 4]),
        (0.75, [], None),
    ],
)
def test_thin_lesion_threshold_qa_distinguishes_partial_and_total_loss(
    aligned_grid, threshold, columns, bbox
):
    instances, ribs, spacing, camera = aligned_grid
    instances[2:4, 1, 1] = 3
    instances[3, 3, 1] = 3  # Same ray, separated by background: total chord 0.5 mm.
    ribs[instances == 3] = 4

    _, (row,) = project_instances(
        instances, ribs, spacing, camera, threshold_mm=threshold
    )

    expected = np.zeros((5, 8), bool)
    expected[3, columns] = True
    np.testing.assert_array_equal(row["mask"], expected)
    assert row["bbox_xyxy"] == bbox
    qa = row["threshold_qa"]
    assert qa["any_hit_pixels"] == 2
    assert qa["selected_pixels"] == len(columns)
    assert qa["s1_pixels"] == 1
    assert qa["threshold_mm"] == threshold
    assert qa["s1_threshold_mm"] == 0.5
    assert qa["max_chord_mm"] == pytest.approx(0.5)


def test_three_fractures_on_one_rib_do_not_become_one_rib_box(aligned_grid):
    instances, ribs, spacing, camera = aligned_grid
    ribs[1:7, :, 2] = 4
    for x, iid in ((1, 3), (4, 57), (6, 400)):
        instances[x, 3, 2] = iid

    _, rows = project_instances(instances, ribs, spacing, camera, threshold_mm=0.1)
    assert [(r["instance_id"], r["rib_id"], r["bbox_xyxy"]) for r in rows] == [
        (3, "L4", [1, 2, 2, 3]),
        (57, "L4", [4, 2, 5, 3]),
        (400, "L4", [6, 2, 7, 3]),
    ]


def test_out_of_detector_lesion_is_reported_without_clamping(aligned_grid):
    instances, ribs, spacing, camera = aligned_grid
    instances[4, 3, 2] = 17
    camera = replace(camera, isocenter_offset_mm=(30.0, 0.0, 0.0))

    _, (row,) = project_instances(instances, ribs, spacing, camera, threshold_mm=0.0)

    assert row["instance_id"] == 17
    assert row["bbox_xyxy"] is None
    assert not row["mask"].any()
    assert row["threshold_qa"]["any_hit_pixels"] == 0


@pytest.mark.parametrize(
    ("raw_ids", "rib_id", "status", "overlap"),
    [
        ([23, 23, 0, 23], "R11", "assigned", {"R11": 3}),
        ([10, 10, 10, 8], None, "multiple_ribs", {"L10": 3, "L8": 1}),
        ([21, 21, 0, 0], None, "insufficient_overlap", {"R9": 2}),
        ([0, 0, 0, 0], None, "no_overlap", {}),
    ],
)
def test_rib_id_requires_unambiguous_3d_support(
    aligned_grid, raw_ids, rib_id, status, overlap
):
    instances, ribs, spacing, camera = aligned_grid
    instances[4, 2:6, 2] = 4
    ribs[4, 2:6, 2] = raw_ids
    ribs[4, 6:, 2] = 1  # Superposed in 2D, but not part of the lesion in 3D.

    _, (row,) = project_instances(instances, ribs, spacing, camera, threshold_mm=0.0)

    assert row["rib_id"] == rib_id
    evidence = row["rib_evidence"]
    assert evidence["status"] == status
    assert evidence["overlap_voxels"] == overlap
    assert evidence["background_voxels"] == raw_ids.count(0)


def test_oblique_cone_matches_s1_rays_intersecting_physical_cuboid():
    shape, spacing = (16, 14, 13), (1.0, 1.0, 0.75)
    ribs = np.zeros(shape, np.uint8)
    ribs[3, 2, 1], ribs[8, 7, 6] = 13, 10
    ribs[0, 12, 10] = 24  # Floating R12 must not shift S1's ribcage isocenter.
    instances = np.zeros(shape, np.int16)
    instances[5:8, 3:7, 2:5] = 9
    camera = DRRCameraConfig(
        projection_mode="perspective_pa",
        centering_mode="ribcage_center",
        sdd_mm=80.0,
        sod_mm=50.0,
        output_width=33,
        output_height=27,
        detector_width_mm=16.5,
        detector_height_mm=13.5,
        yaw_deg=18.0,
        pitch_deg=-14.0,
        roll_deg=23.0,
        isocenter_offset_mm=(0.75, -0.5, 0.375),
    )
    threshold = 0.3
    geometry, (row,) = project_instances(
        instances, ribs, spacing, camera, threshold_mm=threshold
    )

    # Midpoint of non-floating rib boxes: [3,9] x [2,8] x [0.75,5.25] mm.
    cam = compute_pa_camera_rays(shape, spacing, camera, isocenter_mm=(6.0, 5.0, 3.0))
    for name in ("source", "detector_center", "isocenter"):
        np.testing.assert_allclose(
            geometry[f"{name}_lps_mm"], cam[f"{name}_mm"], atol=0.0051
        )

    # Independent oracle: intersect each actual S1 ray with the six voxel-face planes
    # of the cuboid. Paired parallel faces bound an interval along the unit ray.
    origins = cam["ray_origins"].numpy().astype(np.float64)
    dirs = cam["ray_dirs"].numpy().astype(np.float64)
    near = (np.array([5.0, 3.0, 1.5]) - origins) / dirs
    far = (np.array([8.0, 7.0, 3.75]) - origins) / dirs
    entry = np.minimum(near, far).max(axis=2)
    exit_ = np.maximum(near, far).min(axis=2)
    expected = exit_ - entry >= threshold
    y, x = np.nonzero(expected)
    np.testing.assert_array_equal(row["mask"], expected)
    assert row["bbox_xyxy"] == [x.min(), y.min(), x.max() + 1, y.max() + 1]
