# FRAC-02 — Fracture projection & BBox generation

- **Owner:** Thành Nguyên · **Protocol:** v1.1 + FRAC-XRAYDAR-v1 · **Date:** 2026-12-19.
- **Scope/status:** [PR #18](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/pull/18), projection tooling and reader QA. Job 479260 built the projected release for F1-PROJECTED. The independently reviewed dataset release remains blocked.
- **Upstream:** [FRAC-01](frac_task1_handoff.md), [CT audit](s1_task1_handoff.md), [PA camera and DRR export](s1_task2_handoff.md). **Consumers:** FRAC-03 detector and FRAC-04 association.

## 1. Scope

Project each audited RibFrac fracture instance independently onto the **existing** S1 `pa_00` radiograph. A projected box establishes location, not visibility. PR #18 delivers tooling and reader QA; a separate release must lock the cutoff on train and publish independently reviewed labels. No new detector training, clinical reference labels or performance estimates are claimed.

## 2. Locked decisions

- Keep release train/val from FRAC-01 distinct from the frozen S1 split; exclude RibFrac test. The official-validation cases seen during S1 training are not independent evaluation for a pipeline using that checkpoint. Even S1 validation is not an untouched final holdout. X-Raydar is used only at the real-image fine-tuning and evaluation stages.
- Reuse the S1 20-rib camera center and pixel-center rays. Project one **3D instance ID**, not one rib or fracture type. Unknown type (`label_code=-1`) is still a positive instance. Compare exact any-hit, selected-cutoff and S1-cutoff chord lengths; retain lost lesions in the audit.
- Box format: `[x0,y0,x1,y1)` in original detector pixels. Masks are independent. Assign rib ID conservatively from the 24-label 3D anatomy; never score ribs 11/12 against a 20-channel model. Uncertain anatomy stays unassigned, independently of fracture visibility.

## 3. Files and API

| Entry point | Contract |
|---|---|
| `scripts/prepare_frac02_inputs.py` | Select individual cases or an eligible batch from the PR #17 audit; require matching source volumes and S1 QA. Preserve positive/negative annotation status and per-instance label codes. |
| `ribmapx.drr.generate_fracture_dataset` / `scripts/generate_fracture_drr.py` | Verify inputs, project and atomically publish a **new** output directory. `threshold_mm=0` means any positive chord, not a clinical default. |
| `ribmapx.drr.project_instances` | Return effective S1 geometry and per-instance mask, bbox, overlap/threshold diagnostics and anatomical evidence. |
| `manifest.json`, `masks/`, `overlays/`, `review_template.json`, `qa.json` | CT/instance traceability, loss reasons, overlay checksums and reader decisions. QA counts split combinations, rib evidence, loss reasons and fracture types. Never train on this candidate manifest. |
| `detector.json` v2 | `partitions.train` and `.val`, `class_names`, `bbox_format`, provenance and canonical `sha256` of the document without that field. Resolve `image_relpath` and 20-channel `mask_relpath` against **S1 root**, not the working directory; verify recorded hashes. Each record includes `shape_hw`, both splits, `image_status`, `boxes` and `ignore_boxes`. |

**Consumer rules:** Use `visible_aligned` boxes as positives; do not treat a localized `ambiguous` region as background. Both negative-loss sampling and FP matching must respect `ignore_boxes` (positive matches first). `not_visible_aligned` does not discard a visible sibling just because the former lacks a box. Unreviewed, misaligned or unresolved unlocalizable lesions withhold the image. A positive CT with no visible box is **not** a negative. Do not interpret synthetic-DRR performance as performance on real X-rays.

**Negative review:** Without `--reviews`, both detector partitions stay empty, even for audited empty fracture maps. Each such CT has one image-level template entry (`instance_id: null`). Inspect the original PA for missing annotations or artifacts. Only an identified reviewer can set `confirmed_negative` for FROC/FP per image. Use `ambiguous` or `misaligned` to withhold it; `unreviewed` also withholds it. `manifest.json` retains the decision, reader and notes in `image_review`. Image decisions are not lesion counts.

`qa.json` distinguishes all projected CTs (`official_x_s1_split`) from released images (`detector_official_x_s1_split`, including confirmed negatives). `detector_ignore_boxes` counts only ignore regions on released images. Always separate official validation cases seen during S1 training from `val/val`.

Read the original PA first. In the overlay, `#ID` tags identify instances where space permits; the side ledger lists all instances. Dashed outlines show **possible ignore regions** for below-threshold or between-ray projections, not positive masks. An off-detector lesion has no such outline. Only the reviewed export determines which regions to ignore.

Each positive and ignore box carries `instance_id`, `label_code`, `rib_id`, `rib_scope` (`target_20`, `floating_11_12`, `unassigned`) and `bbox_xyxy`. `image_status` distinguishes `positive_clean`, `positive_with_ignore` and `confirmed_negative`. A missing raster may be outside the detector, between pixel rays, or below the selected cutoff. The projected centroid is a QA cue, not a positive label. `--min-rib-fraction` defaults to 0.5 (exclusive, single-rib overlap only); the evidence retains dominant and non-background fractions. The review key binds the cutoff, anatomy criterion, source digests, mask and overlay. **Regenerate** inputs and reviews from the audit instead of editing older schemas.

## 4. Restricted artifacts and hashes

| Artifact | Location and scope | Size | SHA-256 |
|---|---|---:|---|
| S1 PA archive | [Team Drive](https://drive.google.com/file/d/1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m/view); 647 PA views, 646 valid | 235,283,680 B | `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` |
| S1 `drr_manifest.json` | Inside that archive, local `data/frac02-s1/` | 5,811,930 B | **File:** `a9edd6fcdf9e8d485982cec2148727e0f98d922e28038ee5e08064e44feaa69d`; **canonical payload:** `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b` |
| Historical FRAC-02 train pilot manifest (pre-v2) | `outputs/frac02-pilot-train-02/manifest.json`; 4 CTs, **not** an approved detector dataset | 44,419 B | **File:** `50aac8d5f32f88b5e98b45fc34b6e85169c6b0891f766304a874ceaee5f41258` |
| v2 tooling replay at `4851cd87` | `outputs/frac02-pilot-train-03/manifest.json`; same train cases, **new review keys** | 59,123 B | **File:** `7f841188cf820713bf3d6dced8c3bc86c1a768531114511830c54926a500d92f` |
| Round 2 replay | `outputs/frac02-pilot-train-04/manifest.json`; same 4 train cases, portable audit reference | 59,453 B | **File:** `e1ae0d772af853d11372b8d5909e74b2ac9c062eeb51d37798e9bd8791a12fae` |

Camera SHA `b1c5a7bc029d69f156d9a4b1d0a2613e9d27f43d88b7a2d1d08356b2911452a6`; common S1 partition SHA `a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b`. The export records local and render-time split digests separately. Pilot source: original [RibFrac CSV and instance masks](https://zenodo.org/records/3893508), [CT mirror](https://huggingface.co/datasets/MedOtter/RibFrac2020) matched by S1 CT hash, [RibSeg v2](https://github.com/HINTLab/RibSeg/tree/ribsegv2) matched by S1 anatomy hash. **No shared URI for the pilot has been verified.** Obtain it through an approved restricted team channel; keep patient-level manifests, review notes, images and volumes off Git.

```bash
# Run from repo root, on volumes unchanged since the full FRAC-01 audit.
python scripts/prepare_frac02_inputs.py --audit "$AUDIT/ct_manifest.json" --root "$RAW" \
  --s1-manifest "$S1" --case "$CASE" --verified-by "$SOURCE_VERIFIER" --output "$FRAC01"
python scripts/generate_fracture_drr.py --frac01 "$FRAC01" --s1-manifest "$S1" \
  --threshold-mm "$CUTOFF" --output "$CANDIDATES"
# Preserve the template; the reader edits decision, reviewer and notes in a complete copy.
cp "$CANDIDATES/review_template.json" "$REVIEWS"
# After independent review, same inputs and cutoff, new directory:
python scripts/generate_fracture_drr.py --frac01 "$FRAC01" --s1-manifest "$S1" \
  --threshold-mm "$CUTOFF" --reviews "$REVIEWS" --output "$REVIEWED"
```

`--root` may be a directory or ZIP; repeat `--source-zip` for more archives. Paths must match the audit's relative paths uniquely after normalizing `./` and Windows separators. Absolute paths, traversal and colliding aliases are rejected. ZIP reads hash the original NIfTI member bytes, not the outer ZIP. This avoids expanding the full archive at projection time but does not replace the upstream FRAC-01 audit. The reader checks qform/sform agreement, shear and obliquity; it does not resample annotations to hide a registration error.

Regenerate inputs that refer to the audit by absolute path. Both `manifest.json` and `detector.json` retain `verified_by` and `verification_ref` (`audit filename#sha256=<file digest>`). The source verifier is **not** the visibility reader. Recreate the template after changes to inputs or overlays; do not transfer decisions by instance ID.

## 5. Verification and limitations

Round 2, Python 3.11 CPU: `python -m pytest -q tests/test_{frac02_inputs,fracture_projection,fracture_drr_pipeline,fracture_overlay}.py` — **97 passed**. Ruff lint and format passed on the 4 modules, 4 test files and 2 CLI scripts. Replaying the four train cases with regenerated inputs at 0.1 mm preserved all 29 mask hashes and boxes from `train-03`. Both outputs carry the same verified audit reference. All 4 images were withheld without reviews. Use the new `train-04` template for this replay only.

Local CPU verification (Python 3.11, Torch 2.5.1, two OMP threads) at `4851cd87`:

```bash
python -m pytest -q tests/test_{frac02_inputs,fracture_projection,fracture_data,fracture_drr_pipeline,fracture_overlay,drr_renderer,ribseg_data}.py
# 159 passed, 3 warnings in 91.11s (third-party pretrainedmodels SyntaxWarnings)
files=(src/ribmapx/drr src/ribmapx/preprocessing/fracture_data.py scripts/generate_fracture_drr.py scripts/prepare_frac02_inputs.py tests/test_{frac02_inputs,fracture_*,drr_renderer,ribseg_data}.py)
ruff check "${files[@]}"          # All checks passed!
ruff format --check "${files[@]}" # 19 files already formatted
```

The v2 pilot also passed checks for the detector canonical digest, split digest, 29 distinct review keys, original and overlay PNG checksums, mask checksums and bounding extents. These checks do not imply clinical adjudication or a full-cohort run.

The v2 replay used `--all-eligible --official-split train` on the local four-case audit, followed by `--threshold-mm 0.1` without a review file. Observed: 29/29 candidates, 17 with unknown type, 6 overlapping projections, 28 rib references, 4 withheld images and zero exported boxes. The new `review_template.json` in `outputs/frac02-pilot-train-03/` is the only template for that run. Do not add the counts from these two runs.

Historical train pilot: 4 CTs, 29 candidate boxes at 0.1 mm; 6 lesions overlap another projected mask, 28 have a conservative reference rib ID, **0 reviewed detector boxes**. At 0.5 mm, 22 masks shrink and none disappears. This is not enough to lock a cutoff or establish visibility. FRAC-01's 489 PA-linked cases are not 489 locally verified full-volume cases.

## 6. Downstream release checklist

1. Stage audited original volumes and verify their source SHA; header-only geometry matching is insufficient. Use `--all-eligible --official-split train` to select a training batch; do not calibrate with validation.
2. Read the unannotated PA first, then compare CT, overlay, mask and box; review every instance, including those with no detector footprint. Preserve decision, reader identity and notes. Changing projected evidence invalidates previous reviews.
3. Freeze the train-derived cutoff and rationale, apply it unchanged to validation, validate the released positive/ignore/negative counts and integrity with FRAC-03/04 consumers. Record the restricted dataset URI, checksums and clinical sign-off in the **dataset release**, not in a tooling approval.

## 7. Tạo nhãn gãy bằng phép chiếu tự động cho lượt train thử

Ảnh DRR S1 và mask gãy RibFrac 3D được ghép theo CT gốc. Dùng `--projected-labels --threshold-mm 0` để xuất `detector_projected.json` v2, có `provenance.label_source=projection_only`. Bất kỳ tia nào cắt mask gãy với chiều dài dương đều góp vào khung. Không cần điền `review_template.json` hay vẽ lại box. Trường `projected_with_ignore` đánh dấu ảnh dương có thêm vùng cần bỏ qua. Ca dương với tổn thương không định vị được hoặc không có box dương bị giữ ngoài bộ train. Mẫu âm có `image_status=annotation_negative` lấy từ mask và CSV âm tính của RibFrac. Box được chiếu có thể đánh dấu một ổ gãy khó nhìn thấy trên DRR.

`scripts/generate_fracture_drr.py --raw-root ...` tự tạo audit train/validation, đối chiếu SHA-256 với ảnh nguồn S1, kiểm tra hình học, chiếu nhãn và kiểm tra bằng loader dùng khi train trước khi công bố thư mục kết quả. Giữ `ct_manifest.json`, `projection_inputs.json`, `manifest.json`, `qa.json` và `detector_projected.json` trong vùng hạn chế ngoài Git. Các box giữ hợp đồng xyxy pixel `[x0,y0,x1,y1)` theo ảnh S1. Nhãn chiếu dùng bộ chia chính thức của RibFrac và camera PA S1. `audit_ct` hỗ trợ cung cấp manifest S1 và giới hạn train/validation qua `s1_split_path`, `drr_manifest_path`, `train_val_only`.

Runner mặc định đọc ảnh và mask 2D từ `../data/drr_pa_v1/`. `RIBFRAC_ROOT` trỏ tới thư mục đã giải nén có đủ `RibFracN-image.nii.gz`, `RibFracN-label.nii.gz`, `RibFracN-rib-seg.nii.gz` và ba CSV RibFrac train 1, train 2, validation. Có thể dùng lại CT đang lưu trên HPC. Nguồn CT train/validation và bản mirror được ghi trong [bàn giao nguồn S1](s1_task1_handoff.md). Job đối chiếu mã băm file CT trực tiếp với manifest S1. Bộ Drive Task 1 đã kiểm kê có mask gãy, CSV và header CT. Bản kiểm kê chưa xác nhận CT đầy đủ trên HPC. Chế độ render `stream_tmp` của S1 có thể lấy CT từ xa chỉ trong thời gian render.

```bash
MODE=prepare-drr RIBFRAC_ROOT=/datastore/khanhnd/vixray/data/fracture/frac02_raw \
  bash scripts/run_hpc_fracture.sh
```

Kết quả mặc định nằm ở `../data/fracture/releases/drr_projected/`. `PROJECTED_RELEASE_DIR` đổi thư mục ngoài Git nếu cần chạy lại với đầu vào mới. Mã băm và số ảnh thực tế của job 479260 được ghi ở mục 9.

`MODE=full-f1 bash scripts/run_hpc_fracture.sh` nộp một job dùng lại hoặc tạo nhãn DRR rồi chạy cả pretrain và fine-tune X-Raydar. [Lệnh F1 đầy đủ](frac_task3_handoff.md#3-lệnh-uit-hpc).

## 8. Tải nguồn và tạo nhãn tự động trên UIT-HPC

Khi `full-f1` chưa có release và `RIBFRAC_ROOT` để trống, runner gọi `generate_fracture_drr.py --fetch-ribfrac` trên compute node. Chỉ tải ca train/validation có ảnh PA đạt kiểm tra, giới hạn tốc độ ở 6 tác vụ CT đồng thời và thử lại lỗi kết nối tạm thời. Kiểm tra dung lượng scratch trước khi tải. Bộ tạm được dọn khi bước tạo nhãn thoát bình thường hoặc ném lỗi. Khoảng dung lượng staging là 59,72 GB CT nén cộng chỗ cho mask và ZIP. Bản đã có được dùng lại để tránh tải CT lần nữa khi nộp lại job.

| Nguồn | Xác minh |
|---|---|
| [Mirror CT RibFrac](https://huggingface.co/datasets/MedOtter/RibFrac2020/tree/263b089c229474f3d89246c9d2cfb062e0fd328a) | Revision `263b089c229474f3d89246c9d2cfb062e0fd328a`. 489/489 SHA-256 LFS khớp manifest S1, tổng 59.722.017.417 byte. Hash lại từng volume tải về. |
| [Mask gãy và CSV chính thức](https://zenodo.org/records/3893508) | Ba nhóm train 1, train 2, validation. Hash riêng từng CSV và ZIP theo [FRAC-01](frac_task1_handoff.md#3-nguồn-ảnh-và-mask-ngoài-git). |
| [Mask giải phẫu RibSeg v2](https://drive.google.com/file/d/1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm/view) | ZIP chính thức có 607.817.288 byte, SHA-256 `6bf8a327f4a7f540a318caf66885e09d76fd8832a853806de4ad3d3ff4369714`. Đã đối chiếu 489/489 member với S1. Khi dùng lại ZIP có sẵn, kiểm tra từng member theo S1. |

`src/ribmapx/drr/ribfrac_staging.py` lập danh sách CT theo `ct_id`, khóa kích thước và hash trước tải, chỉ giải nén các mask cần dùng và trả thư mục tạm về cho audit. Bước audit phải nhận đủ danh sách 489 CT đã khóa trước khi chiếu. Sau chiếu, loader xác minh chia tập, mã băm ảnh/mask và dữ liệu train/validation trước khi công bố release. `qa.json` ghi các ca không có box đủ điều kiện sau chiếu. Phạm vi kết quả là nhãn hình học `projection_only` cho F1-PROJECTED.

Trên máy phát triển đã tải CT và nhãn thật, audit và chiếu 8 CT đại diện, rồi nạp lại release bằng loader F1. Train có 2 ảnh dương và 3 box. Validation có 6 ảnh, gồm 4 dương với 5 box. SHA-256 manifest pilot là `a870040ac42a19aebcd9519b52872536e30f43075dac65a7ad4005682922c287`. Pilot nằm ngoài Git và chỉ xác minh quy trình.

## 9. Bản chiếu dùng cho F1 trên UIT-HPC

Job **479260** đã audit 489 CT và nạp bộ chiếu gồm 488 ảnh với 4.415 box. RibFrac train có 419 ảnh dương và 3.980 box. Validation có 69 ảnh, gồm 60 ảnh dương và 435 box. Kết quả giữ `label_source=projection_only` và `threshold_mm=0`. Bản dựa trên đánh giá độc lập về khả năng nhìn thấy ổ gãy vẫn chờ duyệt. [Log và kết quả detector](frac_task3_handoff.md#kết-quả-f0-và-f1-trên-uit-hpc).

Bản đầy đủ ở HPC: `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/detector_projected.json`, SHA-256 `6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3` theo log và checkpoint. Lấy thêm `qa.json` cùng thư mục nếu cần giải thích trường hợp loại. Hai file này chưa có trong bản tải kết quả local. Giữ bản pilot tách riêng khi chuyển giao.
