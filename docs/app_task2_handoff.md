# APP Task 2 — Interactive CXR Viewer

- **Task / author / date:** APP-02 · Thành Nguyên · 2026-12-25
- **Protocol / branch:** [v1.1](RibMap-X_experiment_protocol.md) · `feat/app-02-cxr-viewer` from `3161899d7ad4f064e8754bb9a84fc02a183a82a8`.
- **Status:** Frontend ready for handoff; final integrated acceptance depends on APP-01.
- **Upstream:** [viewer](viewer_handoff.md), [preprocessing](task1_handoff.md), [S1](s1_task3_handoff.md), [FRAC-03](frac_task3_handoff.md), [FRAC-04](pipeline_handoff.md). **Consumers:** APP-01 and APP-04.

## 1. Scope

Extends the [desktop workstation](viewer.md) without a second viewer or model runtime. DICOM, PNG and JPEG use the existing analysis endpoint. Film, atlas, region list, review, draft, PNG and JSON share native image coordinates. The API owns inference and abstention. The existing `scripts/viewer.py --detector` is still the experimental ONNX path, not a loader for F0/F1 safetensors.

## 2. Locked decisions

- Independent channels R1–R10 then L1–L10, patient sides, including overlaps. No new threshold, remapping, training, calibration or evaluation. Seed 42 and frozen splits unchanged. No holdout access.
- Filters affect the displayed overlay, hit testing and annotated PNG only. Manual center lookup still uses all channels. Selecting an atlas number reveals its channel. Empty channels are disabled. A new film resets filters; invalid responses retain the prior film.
- A detector score is not a diagnosis. An undetermined result never inherits the leading candidate. The sample has illustrative frames only. Manual boxes and review decisions do not overwrite model geometry, scores or abstention. Research drafts require qualified review.

## 3. Files and API

- `src/ribmapx/app/static/{app.js,index.html,desk.css,layers.js,film.js}`: per-study layer controls, synchronized focus, source labels and exports. `findings.js` and `reports.js`: shared display of scores, source, reason and review.
- `POST /api/analyze`: binary film, same response envelope as [the viewer](viewer_handoff.md). `segmentation` is `ok`, `failed` or `unavailable`. Successful segmentation has 20 unpadded binary PNGs, `geometry.resized_shape=[h,w]`, ordered `labels`, and `restore.x/y` mapping each source pixel to the mask grid. Native masks use identity indices. `detection=ok` with zero rows is distinct from failure and model absence.
- For APP-01, send **one** detector representation in this envelope. `associations` is the unmodified `RibMapXPipeline.predict_image()` result field: `bbox_xyxy` in original pixels, `det_score`, `status`, `rib_id`, `reason`, `rib_candidates`. Link score comes from the candidate with the assigned ID; `undetermined` requires `rib_id=null`. Alternatively send viewer `boxes` with `xyxy`, `score`, `source=detector`, `rib` and optional `association_status`, `association_score`, `reason`. Absent scores display as a dash. The old endpoint does not provide FRAC-04 scores.
- Fixed-schema responses may include an empty `associations` array alongside `boxes`, including illustrations. For `failed` or `unavailable` detectors both collections may be missing or null; for `ok` return at least one array, even if empty. Reject two nonempty collections, detector predictions on a sample or failed branch, and any link score without an assigned rib. A failed/absent segmenter needs no mask grid, labels or masks. An `ok` segmenter with 20 empty channels is a valid result, with layer controls disabled.
- JSON preserves original `associations` when supplied, all `masks`, `boxes` tagged by source and separate zero-based `reviews[].box_index`. `visible_ribs` records the annotated export filter. Rejected boxes remain in JSON, not in the annotated PNG. No raw film or DICOM headers in JSON.
- `inference_ms` sums successful model calls, not upload or rendering. Null when none succeeded. The sample reuses its initial timing. Show successful `segmentation_model` or `segmenter.name`, `detection_model`, `device` and optional `detector_device` (ONNX uses CPU). Review progress excludes manual boxes; source colors match the annotated PNG and thumbnails.

## 4. Off-Git inputs

- [CC0 sample](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png) `data/viewer/chest-pa.png` SHA-256 `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1`.
- Local `models/checkpoints/SEG-S0-42_best.pt` SHA-256 `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6`; locally repackaged via `scripts/prepare_hf_release.py:release` into `outputs/hf_release/rib-seg-no-drr/model.safetensors` SHA-256 `9bf180a06d97b5434eef93723fc88b8a595729e1ff44587f5668fddebcd4b3c6`. Not the published file. For F0/F1, see the pinned HF revisions and SHA-256s in [FRAC-04](pipeline_handoff.md#4-off-git-external-artifacts-checksums--hf-provenance). No new restricted artifact or shared drive upload.

## 5. Verification and limitations

Run from the repo root with viewer dependencies, pytest, Playwright and Chrome. `check_workbench.py` uses synthetic DICOMweb; `check_associations.py` uses generated PNG/JPEG and actual matcher output, not a trained detector. For `check_viewer.py` start `python scripts/viewer.py --fetch-sample --release outputs/hf_release/rib-seg-no-drr` separately. The viewer check expects no detector.

```sh
export PYTHONPATH=src
python -m pytest -q tests/test_viewer.py
python tests/browser/check_workbench.py
python tests/browser/check_associations.py
python tests/browser/check_viewer.py --timeout 25000
```

Local CPU / Chrome verification (Playwright 1.66.1):

- Viewer tests cover format handling, model timing and error states. Chrome covers desktop and emulated touch, DICOM W/L, metadata, review progress and undo, source badges, annotated PNG, JSON, draft print, invalid input, overlap, empty predictions and mismatched geometry. `--timeout` is an explicit override in milliseconds for actions and assertions on slower CPUs. Without it the action timeout is 8 s and Playwright assertions default to 5 s.
- Separate one-image smoke through a temporary loopback `create_app` test adapter, **not** the production launcher: thumbnail the verified CC0 image to fit 512×512, POST it as PNG, run `RibMapXPipeline.predict_image(return_probs=True, score_threshold=0.50)` on CPU with S0 plus each pinned detector. Send native binary masks at the locked 0.50 mask threshold, identity indices and unmodified `associations` in the envelope above. Both F0 and F1-PROJECTED returned 20 channels (19 nonempty) and zero boxes. Chrome displayed the no-prediction warning and exported masks and associations equal to the API response. This is a transport check, not evidence of detector quality. Positive and ambiguous boxes were tested with the synthetic matcher case only.
- The production launcher was tested with real S0 and **no detector**. Private SEG-S1 revision returned HTTP 401 without an authorized HF session. Do not infer S1 performance from S0 or treat this as clinical validation.

## 6. Downstream checklist

- APP-01: confirm the final API envelope, model identifiers and approved S1 release. Check an assigned, abstained and empty response against native FRAC-04 output.
- APP-04: rerun browser checks on the packaged build, with approved inputs only. Keep weights, images and reader exports outside Git. No Slurm job or retraining is needed for the viewer.
