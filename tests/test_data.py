from __future__ import annotations

import copy
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ribmapx.preprocessing.vindr import (
    LABELS,
    Source,
    VinDrDataset,
    collate_vindr,
    freeze_manifest,
    load_annotations,
    load_config,
    make_manifest,
    preprocess,
    rasterize,
    read_image,
    validate_manifest,
)


@pytest.fixture
def config():
    return load_config(Path(__file__).parents[1] / "configs/segmentation/s0.yaml")


def annotations(n=1, prefix="train"):
    polygon = [{"x": 2, "y": 2}, {"x": 12, "y": 2}, {"x": 12, "y": 8}, {"x": 2, "y": 8}]
    return {
        "img": {str(i): f"data/{prefix}/img/{prefix}_{i}.png" for i in range(n)},
        **{
            label: {str(i): copy.deepcopy(polygon) for i in range(n)}
            for label in LABELS
        },
    }


def test_raster_geometry_overlap_missing_and_invalid():
    data = annotations()
    data["R3"]["0"] = None
    data["R4"]["0"] = "None"
    data["R5"]["0"] = []
    data["R6"]["0"] = [{"x": float("nan"), "y": 0}] * 3
    data["L10"]["0"] = [
        {"x": 10, "y": 6},
        {"x": 25, "y": 6},
        {"x": 25, "y": 15},
        {"x": 10, "y": 15},
    ]
    masks, valid, status, issues = rasterize(data, "0", (10, 20))
    assert masks.shape == (20, 10, 20)
    assert masks[0].sum() == 11 * 7
    assert masks[0, 8, 12] == 1 and masks[0, 9, 12] == 0
    assert np.array_equal(masks[0], masks[1])
    assert not valid[2:6].any()
    assert status[2] == "unverified"
    assert masks[19].sum() == 10 * 4
    assert any(x["reason"] == "outside_canvas" for x in issues)


def test_read_zip_and_annotation_alias(tmp_path):
    a = annotations()
    bio = io.BytesIO()
    Image.fromarray(np.full((10, 20, 4), 255, dtype=np.uint8)).save(bio, format="PNG")
    p = tmp_path / "data.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("Data/train/img/train_0.png", bio.getvalue())
        z.writestr("annotations.json", json.dumps(a))
    source = Source(p)
    loaded, sha = load_annotations(source, "annotations.json")
    assert loaded == a and len(sha) == 64
    name = source.image_name(a["img"]["0"])
    assert read_image(source, name).shape == (10, 20)
    with pytest.raises(ValueError):
        source.read("../outside")


@pytest.mark.parametrize("mutation", ["keys", "duplicate", "field"])
def test_bad_schema(tmp_path, mutation):
    data = annotations(2)
    if mutation == "keys":
        del data["R1"]["1"]
    elif mutation == "duplicate":
        data["img"]["1"] = data["img"]["0"]
    else:
        data["patient_id"] = {}
    (tmp_path / "ann.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_annotations(Source(tmp_path), "ann.json")


def test_normalization_constant_geometry_and_restore(config):
    from ribmapx.evaluation.metrics import restore_mask_to_original

    image = np.ones((31, 57), dtype=np.float32)
    masks = np.zeros((20, 31, 57), dtype=np.uint8)
    masks[0, 5:20, 10:40] = 1
    x, y, meta = preprocess(image, masks, config)
    assert x.shape == (3, 512, 512) and y.shape == (20, 512, 512)
    expected = -np.array(config["preprocessing"]["imagenet_mean"]) / np.array(
        config["preprocessing"]["imagenet_std"]
    )
    np.testing.assert_allclose(x[:, 256, 256], expected, rtol=1e-6)
    assert set(torch.unique(y).tolist()) == {0, 1}
    restored = restore_mask_to_original(y.numpy(), (31, 57))
    assert np.array_equal(restored, masks)
    assert sum(meta["padding"][:2]) + meta["resized_shape"][0] == 512


def test_augmentation_repeatability_and_alignment(config):
    cfg = copy.deepcopy(config)
    cfg["preprocessing"]["input_size"] = [64, 64]
    cfg["preprocessing"]["imagenet_mean"] = [0, 0, 0]
    cfg["preprocessing"]["imagenet_std"] = [1, 1, 1]
    a = cfg["training"]["augmentations"]
    a["brightness_fraction"] = a["contrast_fraction"] = [0, 0]
    mask = np.zeros((20, 64, 64), np.uint8)
    mask[0, 16:48, 16:48] = 1
    torch.manual_seed(123)
    x, y, _ = preprocess(mask[0].astype(np.float32), mask, cfg, True)
    torch.manual_seed(123)
    x2, y2, _ = preprocess(mask[0].astype(np.float32), mask, cfg, True)
    assert torch.equal(x, x2) and torch.equal(y, y2)
    binary = x[0] >= 0.5
    overlap = (binary & y[0].bool()).sum() / (binary | y[0].bool()).sum()
    assert overlap > 0.98


def test_frozen_split_and_tampering(config, tmp_path):
    train, holdout = annotations(196), annotations(49, "val")
    hashes = {"train": "abc", "holdout": "def"}
    manifest = make_manifest(train, holdout, hashes, config)
    assert {k: len(v) for k, v in manifest["partitions"].items()} == {
        "train": 156,
        "val": 40,
        "test": 49,
    }
    assert manifest == make_manifest(train, holdout, hashes, config)
    path = tmp_path / "split.json"
    assert freeze_manifest(path, manifest) == freeze_manifest(path, manifest)
    changed = copy.deepcopy(manifest)
    changed["partitions"]["train"].append(changed["partitions"]["test"][0])
    with pytest.raises(ValueError):
        validate_manifest(changed, train, holdout, hashes, config)
    with pytest.raises(ValueError):
        freeze_manifest(path, changed)
    with pytest.raises(ValueError):
        validate_manifest(
            manifest, train, holdout, {**hashes, "train": "changed"}, config
        )


def test_group_split_no_patient_leakage(config):
    train, holdout = annotations(196), annotations(49, "val")
    groups = {f"train_{i}": f"patient_{i // 2}" for i in range(196)} | {
        f"val_{i}": f"test_patient_{i}" for i in range(49)
    }
    m = make_manifest(train, holdout, {}, config, groups)
    sets = [{groups[k] for k in m["partitions"][s]} for s in ("train", "val", "test")]
    assert not sets[0] & sets[1] and not sets[0] & sets[2]
    groups["val_0"] = groups["train_0"]
    with pytest.raises(ValueError):
        make_manifest(train, holdout, {}, config, groups)


def test_dataset_batch_and_holdout_gate(config, tmp_path):
    cfg = copy.deepcopy(config)
    cfg["data"]["official_train_count"] = 5
    cfg["data"]["official_holdout_count"] = 1
    train, holdout = annotations(5), annotations(1, "val")
    m = make_manifest(train, holdout, {}, cfg)
    folder = tmp_path / "train/img"
    folder.mkdir(parents=True)
    for i in range(5):
        Image.fromarray(np.arange(200, dtype=np.uint8).reshape(10, 20)).save(
            folder / f"train_{i}.png"
        )
    source = Source(tmp_path)
    dataset = VinDrDataset(source, train, holdout, m, {}, cfg, "train", augment=False)
    batch = collate_vindr([dataset[0], dataset[1]])
    assert batch["image"].shape == (2, 3, 512, 512)
    assert batch["masks"].shape == (2, 20, 512, 512)
    assert batch["valid_channels"].dtype == torch.bool
    assert isinstance(batch["metadata"], list)
    with pytest.raises(ValueError):
        VinDrDataset(source, train, holdout, m, {}, cfg, "test")
    with pytest.raises(ValueError):
        VinDrDataset(source, train, holdout, m, {}, cfg, "val", augment=True)


def test_dicom_rescale_and_monochrome1(tmp_path):
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import (
        ExplicitVRLittleEndian,
        SecondaryCaptureImageStorage,
        generate_uid,
    )

    meta = FileMetaDataset()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = 2, 3
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME1"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.RescaleSlope, ds.RescaleIntercept = 2, -10
    ds.PixelData = np.arange(6, dtype=np.uint16).tobytes()
    ds.save_as(tmp_path / "synthetic.dcm", enforce_file_format=True)
    arr = read_image(Source(tmp_path), "synthetic.dcm")
    np.testing.assert_array_equal(
        arr, np.array([[0, -2, -4], [-6, -8, -10]], np.float32)
    )


def test_extracted_distribution_alias(tmp_path):
    folder = tmp_path / "Data/train/img"
    folder.mkdir(parents=True)
    Image.new("L", (10, 10)).save(folder / "sample.png")
    source = Source(tmp_path)
    name = source.image_name("data/train/img/sample.png")
    assert read_image(source, name).shape == (10, 10)


def test_percentile_scaling_and_zero_padding(config):
    image = np.arange(100, dtype=np.float32).reshape(10, 10)
    masks = np.zeros((20, 10, 10), dtype=np.uint8)
    cfg = copy.deepcopy(config)
    cfg["preprocessing"]["input_size"] = [12, 10]
    cfg["preprocessing"]["imagenet_mean"] = [0, 0, 0]
    cfg["preprocessing"]["imagenet_std"] = [1, 1, 1]
    x, _, meta = preprocess(image, masks, cfg)
    assert meta["padding"] == (1, 1, 0, 0)
    lo, hi = np.percentile(image, [1, 99])
    np.testing.assert_allclose(
        x[0, 1:-1], np.clip((image - lo) / (hi - lo), 0, 1), atol=1e-6
    )
    assert not x[:, 0].any() and not x[:, -1].any()


def test_validation_deterministic_and_missing_channels(config, tmp_path):
    cfg = copy.deepcopy(config)
    cfg["data"]["official_train_count"] = 5
    cfg["data"]["official_holdout_count"] = 1
    train, holdout = annotations(5), annotations(1, "val")
    for key in train["R1"]:
        train["R1"][key] = None
    manifest = make_manifest(train, holdout, {}, cfg)
    folder = tmp_path / "train/img"
    folder.mkdir(parents=True)
    for i in range(5):
        Image.new("L", (20, 10), 100).save(folder / f"train_{i}.png")
    dataset = VinDrDataset(Source(tmp_path), train, holdout, manifest, {}, cfg, "val")
    first, second = dataset[0], dataset[0]
    assert torch.equal(first["image"], second["image"])
    assert not first["valid_channels"][0] and not first["masks"][0].any()
    assert "augmentation_matrix" not in first["metadata"]
