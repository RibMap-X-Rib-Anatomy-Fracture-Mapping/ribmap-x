# RibMap-X — Experiment Protocol

**Version:** 1.0 · **Status:** LOCKED · **Project:** SE374 · **Team:** 4 members  
**Scope:** CT-derived DRR pretraining, rib segmentation/numbering on real chest X-rays, fracture pipeline integration.  
**Source of truth:** Tài liệu này là giao thức thí nghiệm; code, configs và báo cáo phải tuân theo phiên bản đã khóa.

## 1. Nhiệm vụ và thí nghiệm chính

| ID | Quy trình | Vai trò |
|---|---|---|
| `SEG-S0` | ImageNet initialization → fine-tune trên VinDr-RibCXR | Đối chứng không dùng DRR |
| `SEG-S1` | Cùng ImageNet initialization → pretrain trên RibSeg v2-derived DRR → fine-tune trên **cùng** VinDr-RibCXR | Kiểm tra tác động của DRR |

- **Primary endpoint:** macro Dice của 20 xương trên **test X-quang thật**.
- **Giả thuyết:** `ΔDice = Dice(S1) − Dice(S0)`; không mặc định `ΔDice > 0`.
- **Fracture detection:** một nhánh riêng, **không nằm trong phép ablation S0/S1**. `DET-F0/F1` chỉ được kích hoạt bằng bản sửa protocol sau khi kiểm kê được bộ nhãn gãy 2D đủ hợp lệ. Không sử dụng CANDID-PTX.
- **Ứng dụng cuối:** một segmentation checkpoint + một detection checkpoint; kết hợp tại inference bằng association và uncertainty. Không ghép weights, không train tuần tự segmentation thành detection.

## 2. Dữ liệu và phân chia

| Nguồn | Mục đích | Quy định |
|---|---|---|
| `RibSeg v2` | CT, nhãn giải phẫu → DRR và 20 rib masks | Kiểm tra ID, affine, orientation, nhãn xương |
| `RibFrac` | CT/nhãn gãy phục vụ nhánh fracture về sau | Chỉ ghép CT đúng ID và hệ tọa độ; không suy ra gãy nhìn thấy trên DRR |
| `VinDr-RibCXR` | Fine-tune, validation, test segmentation | Giữ **196 ảnh train / 49 ảnh official holdout**; R1–R10, L1–L10 |
| `VinDr-CXR` | Khảo sát nguồn nhãn gãy thật | Chưa sử dụng làm ground truth cho S0/S1 |

- Duy trì **49 ảnh official holdout** chỉ cho **test cuối**. Chia 196 ảnh còn lại thành **80% train / 20% internal validation**, seed `42`, theo nhóm bệnh nhân/ca khi có ID. Lưu danh sách thực tế và SHA-256 của split; tuyệt đối không tự giả định số ảnh sau chia.
- Chia CT **80% DRR train / 20% DRR validation**, seed `42`, theo patient/CT gốc **trước khi render**; tất cả ảnh chiếu của cùng CT nằm trong một partition. Không để trùng người/ca giữa các tập.
- Khóa `train/val/test` trước thí nghiệm chính; S0/S1 dùng **cùng** real train, validation và test.
- Kiểm tra trực quan ảnh–nhãn, orientation và quy ước **trái/phải theo bệnh nhân**. 20 kênh cố định: `R1…R10, L1…L10`; không suy ra R11/R12 là nền âm tính.
- Lưu manifest, split hash, dataset version, số mẫu và quy tắc loại mẫu. Phân biệt **unlabeled** với **negative**; không tự tạo nhãn âm tính từ dữ liệu thiếu chú giải.
- Raw CT/CXR, DICOM, nhãn có hạn chế, DRR và dữ liệu định danh chỉ lưu tại local/lab được cấp quyền; **không upload lên GitHub/HF**.

## 3. Quy trình tạo DRR

1. Chuẩn hóa CT geometry, intensity, affine và 20 rib labels; kiểm tra đồng bộ ảnh–mask.
2. Render **PA-like DRR**; chiếu **mỗi xương thành một binary mask riêng**, giữ chồng lấp hợp lệ giữa các xương.
3. Lưu cho mỗi DRR: `source_ct_key`, `split`, projection geometry, renderer version, label mapping, dimensions, QA status, SHA-256.
4. Kiểm tra thủ công **10 CT** đa dạng trước khi render hàng loạt; kiểm tra hướng, độ tương phản, nhãn chiếu, vùng chồng lấp.
5. Chỉ sử dụng mẫu `QA=valid` để pretrain; loại `uncertain/excluded`. Nhãn gãy CT không được tự xem là nhãn gãy quan sát được trên DRR.

## 4. Cấu hình segmentation đã khóa

| Thành phần | Giá trị |
|---|---|
| Architecture | **U-Net++**, encoder **EfficientNet-B0**, ImageNet pretrained |
| Input | Grayscale → lặp thành 3 kênh; giữ tỷ lệ, resize rồi pad tới **512×512** |
| Normalization | Sửa MONOCHROME1 theo metadata; clip **P1/P99 từng ảnh**, scale `[0,1]` (ảnh hằng → 0); nhân 3 kênh; ImageNet `mean=(.485,.456,.406)`, `std=(.229,.224,.225)` |
| Output | `B×20×512×512`, **20 sigmoid channels** độc lập, không dùng softmax |
| Loss | `0.5 × BCEWithLogits + 0.5 × Soft Dice`, `ε=1e-6`, trung bình trên kênh có nhãn hợp lệ |
| Optimizer | AdamW; `weight_decay=1e-4` |
| Real fine-tune S0/S1 | `lr=1e-4`, tối đa **100 epochs** |
| DRR pretrain S1 | `lr=3e-4`, tối đa **60 epochs** |
| Scheduler | ReduceLROnPlateau: `mode=max`, `factor=0.5`, `patience=5`, `min_lr=1e-6` |
| Early stopping | Real: patience **20**; DRR: patience **12** |
| Batch | Micro-batch **1** × gradient accumulation **16** = effective batch **16** |
| Precision | CUDA automatic mixed precision (AMP) + gradient scaling |
| Seeds | **42, 123, 2026**, chạy đủ từng seed cho S0 và S1 |
| Threshold | Sigmoid **0.50**, cố định trước test |
| Checkpoint | **Best validation macro Dice**; không chọn theo test |

**Train augmentations:** rotation `±5°`, translation `±3%`, scale `0.95–1.05`, brightness/contrast `±10%`; áp dụng phép hình học đồng bộ cho ảnh và masks, image interpolation bilinear, mask nearest-neighbor. **Không flip**, không augment validation/test. Real preprocessing, augmentations, loss, optimizer, scheduler, batch, seeds và checkpoint rule **giống nhau** giữa S0/S1. Chỉ S1 có bước DRR pretraining; chi phí pretrain được báo cáo riêng.

**Khóa thực nghiệm:** Trước toàn bộ S0/S1, chạy smoke test trên dữ liệu nhỏ để xác nhận shapes, nhãn, loss, gradients, GPU và checkpoint. Mọi thay đổi cấu hình sau khi khóa phải tạo phiên bản protocol mới và chạy lại cả hai điều kiện; không chỉnh dựa trên test.

## 5. Metrics và cách tổng hợp

Ký hiệu `TP`, `FP`, `FN`, `TN` tính trên **pixel hợp lệ** của từng ảnh và từng kênh xương; mask nhị phân lấy tại threshold `0.50`.

| Metric | Định nghĩa | Vai trò |
|---|---|---|
| **Dice (DSC)** | `2TP / (2TP + FP + FN)` | **Primary**; chọn best checkpoint |
| IoU / Jaccard | `TP / (TP + FP + FN)` | Overlap phụ |
| Precision | `TP / (TP + FP)` | Dự đoán thừa |
| Recall / Sensitivity | `TP / (TP + FN)` | Bỏ sót vùng xương |
| HD95 | `max(P95(d(∂P,∂G)), P95(d(∂G,∂P)))` | Sai số biên, pixel ảnh gốc; nhỏ hơn tốt hơn |
| ASSD | Trung bình khoảng cách biên gần nhất hai chiều, trọng số theo số điểm biên | Sai số biên phụ; nhỏ hơn tốt hơn |

**Quy tắc tính bắt buộc:**

1. Tính Dice/IoU/Precision/Recall cho **mỗi xương có ground-truth dương tính, được xác nhận hợp lệ**; prediction rỗng → Dice/IoU/Recall `0`. Không coi kênh chưa được gán nhãn là negative.
2. **Macro Dice** = trung bình Dice của các xương hợp lệ **trong từng ảnh**, rồi trung bình đều trên các ảnh test có ground-truth hợp lệ. **S0/S1 phải dùng cùng tập đối tượng hợp lệ được xác định từ ground truth**. Không tự gán Dice `1` cho hai masks rỗng.
3. Với xương được xác nhận vắng mặt: báo cáo số lần dự đoán dương tính giả **riêng**, không cộng vào macro Dice chính. Với mẫu ground truth dương nhưng prediction rỗng, HD95/ASSD là `undefined` và phải đếm số trường hợp đó.
4. Báo cáo thêm **Dice/IoU từng lớp R1…R10, L1…L10**, `n_images`, `n_valid_ribs`, các trường hợp excluded/undefined. Hoàn nguyên mask về kích thước ảnh gốc trước metric hình học; **không báo cáo mm** khi không có pixel spacing đáng tin.
5. **Rib identification recall** = số xương được match đúng **nhãn R/L + số thứ tự**, IoU `≥0.50`, trên tổng số xương tham chiếu hợp lệ. Ghép **một-một** theo IoU, không tái sử dụng prediction. Báo cáo kèm class-agnostic localization recall và wrong-side/wrong-index counts.
6. Kiểm thử code metric bằng masks tổng hợp: trùng hoàn toàn, không giao nhau, rỗng, sai nhãn và chồng lấp; cố định quy tắc xử lý chia cho `0`.

**Fracture/association metrics:** không đưa kết quả định lượng vào báo cáo S0/S1. Khi hoàn thành data gate và cập nhật protocol, sử dụng lesion-level recall, FP/image, FROC, mAP cùng matching rule đã khóa; association accuracy chỉ được tính trên ground truth liên kết **ổ gãy ↔ bên/số xương**. Demo không thay thế ground truth.

## 6. Phân tích S0/S1 và báo cáo

- Ghép cặp **cùng ảnh test** và **cùng seed**. Ghi `ΔDice = Dice(S1) − Dice(S0)`; báo cáo Dice/IoU/rib identification của từng điều kiện và **mean ± sample SD trên 3 seeds**.
- **95% paired bootstrap CI:** `2,000` resamples ở cấp **patient** (cấp ảnh khi chỉ có image IDs, ghi giới hạn); mỗi resample giữ nguyên các cặp S0/S1 và lấy trung bình qua 3 seed. Báo cáo phân vị `2.5%–97.5%` của chênh lệch. Không resample pixel/xương như quan sát độc lập.
- Báo cáo per-rib scores, ảnh overlay đúng/sai, lỗi chồng lấp, runtime, peak VRAM, GPU-hours; ghi cả kết quả `ΔDice ≤ 0`.
- Không diễn giải tăng Dice là cải thiện lâm sàng hay khẳng định novelty chỉ vì đã dùng DRR.

## 7. Run tracking, tên file và lưu trữ

**Run ID:** `<TASK>-<CONDITION>-<SEED>-<SEQ>` — ví dụ `SEG-S0-42-001`, `SEG-S1-42-001`. Mỗi run có ID duy nhất, không ghi đè; failed runs vẫn lưu lý do.

**Tự động lưu mỗi run:** `run_id`, UTC timestamps, status, Git commit SHA, resolved config + SHA-256, dataset/split/DRR manifest hashes, seed, source weights/revision, software versions, GPU/VRAM, training steps/epochs, effective batch, optimizer/scheduler/loss, loss curves, validation metrics, best epoch, checkpoint SHA-256, elapsed time, lỗi và HF revision sau xuất bản. Không ghi patient identifiers vào metadata công khai.

| Nơi lưu | Nội dung |
|---|---|
| **GitHub** | `src/`, `scripts/`, `configs/`, `tests/`, `docs/`; số liệu tổng hợp không nhạy cảm |
| **Local/Lab (Git ignored)** | CT/CXR gốc, DRR, manifests hạn chế, all runs, intermediate checkpoints, predictions |
| **HF `ribmap-x-team/rib-seg-no-drr`** | Best/approved S0 weights + config + model card + provenance |
| **HF `ribmap-x-team/rib-seg-drr-ft`** | Best/approved S1 weights + config + model card + provenance |

- Chỉ upload checkpoint đã qua review quyền dữ liệu, model license, config/metrics và hash. **Không upload raw data, mọi epoch, cache hoặc token.**
- Mỗi model release ghi **HF full commit SHA**; ứng dụng và báo cáo pin đúng `repo_id + revision + filename`.
- Không dùng checkpoint làm bằng chứng nếu thiếu code commit, config, split/manifest hash hoặc metric validation.

## 8. Quy trình bắt buộc và kiểm soát thay đổi

`Data/DUA review → label QC → freeze splits → DRR QC → smoke test → freeze configs → S0/S1 (3 paired seeds) → validation checkpoint selection → one final test evaluation → paired statistics → review → HF release → app integration`.

- Mọi thay đổi split, label mapping, primary metric, preprocessing hoặc kiến trúc phải thông qua PR và tăng **protocol version** trước rerun; giữ lịch sử thay đổi.
- Coding agents chỉ triển khai giao thức đã khóa; **không tự đổi tham số, test split, metrics, checkpoint rule, quyền dữ liệu, repo visibility** hoặc tự công bố kết quả.
- **Hoàn thành run:** có bản ghi đầy đủ, checkpoint xác minh hash, metrics validation, log và câu lệnh tái chạy.
- **Hoàn thành nghiên cứu S0/S1:** đủ 3 cặp seeds, bảng điểm trên test thật, CI, lỗi và model revisions có thể truy xuất.

## References

1. [VinDr-RibCXR (MIDL 2021)](https://2021.midl.io/papers/a5) — baseline và bộ nhãn từng xương.
2. [RibSeg v2 (IEEE TMI)](https://doi.org/10.1109/TMI.2023.3313627) — CT và nhãn giải phẫu.
3. [Metrics Reloaded (Nature Methods, 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11182665/) — nguyên tắc lựa chọn metric.
4. [CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/) — chuẩn báo cáo nghiên cứu AI ảnh y khoa.
5. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) — giới hạn tính tái lập.
