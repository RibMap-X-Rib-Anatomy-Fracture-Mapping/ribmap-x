# RibMap-X — Báo cáo Kiểm chứng Khoa học & Đánh giá Toàn hệ thống (APP-03)

- **Task:** `APP-03 — Scientific & End-to-End Validation`
- **Phụ trách:** Quốc Nguyên
- **Ngày cập nhật:** 2026-12-27 (UTC+7)
- **Git baseline kiểm chứng:** `19eb16d` (`main` — đã bao gồm PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`, PR #23 `APP-04`)
- **Giao thức tham chiếu:** `docs/RibMap-X_experiment_protocol.md` (v1.1) & `FRAC-XRAYDAR-v1`, khóa `seed = 42`
- **Workbook tổng hợp (off-Git):** `outputs/app03_validation/ribmapx_app03_validation.xlsx` (**8 sheets**, tạo tự động bởi `scripts/build_app03_validation_workbook.py`, manifest SHA-256 tại `outputs/app03_validation/manifest.json`)

> **Cam kết trung thực khoa học:** Toàn bộ số liệu trong báo cáo được trích nguyên bản từ các artifact đã xác minh SHA-256 trên máy local hoặc các handoff chính thức trên `main @ 19eb16d`. Không bịa đặt số liệu hay ground truth; mọi hạng mục thiếu ground truth ghi **`N/A`**.

---

## 1. Bảng Metrics Chính thức

### 1.1. Nhánh A — Phân đoạn & Đánh số Xương sườn (`SEG-S0` vs `SEG-S1`)

Đánh giá **một lần duy nhất** trên **49 ảnh holdout chính thức** của VinDr-RibCXR (`split SHA-256: e3d5ce8c...`), `U-Net++ / EfficientNet-B0`, `20` kênh sigmoid độc lập (`R1–R10, L1–L10`), ngưỡng `0.50`, `seed = 42`.

| Chỉ số | `SEG-S0` (Real-only) | `SEG-S1` (PA DRR Pretrain → FT) | Chênh lệch (`S1 - S0`) | Ghi chú / Kiểm định |
|---|---:|---:|---:|---|
| **Macro Dice** | `0.4871` | `0.6797` | **`+0.1926`** | 95% CI `[+0.1650, +0.2186]`; `0/2000` bootstrap resamples có `Δ ≤ 0` *(không phải calibrated two-sided p-value)* |
| **Macro IoU** | `0.3599` | `0.5512` | **`+0.1913`** | 95% CI `[+0.1627, +0.2174]`; `0/2000` bootstrap resamples có `Δ ≤ 0` |
| **Macro Precision** | `0.5911` | `0.7366` | `+0.1455` | Trung bình cấp ảnh (`N = 49`) |
| **Macro Recall** | `0.4485` | `0.6571` | `+0.2086` | Trung bình cấp ảnh (`N = 49`) |
| **HD95** *(historical, scale unverified)* | `53.3614` | `27.4659` | **`-25.8955`** | File JSON lưu lúc `2026-12-12T11:10:10+07:00`, **trước** commit `03c1abe` (`13:40:05+07:00`) |
| **ASSD** *(historical, scale unverified)* | `16.1871` | `6.0908` | **`-10.0963`** | Thiếu metadata `surface_distance_units` trong JSON gốc *(không chạy lại holdout)* |
| **Rib ID Recall** | `0.1776` | `0.6071` | **`+0.4296`** | Đúng vị trí và đúng số sườn (`R1–R10, L1–L10`) |
| **Rib Localization Recall** | `0.1796` | `0.6296` | `+0.4500` | Định vị đúng hình học xương sườn |
| **Wrong Side Count** | `0` | `0` | `0` | Không nhầm bên trái/phải trên cả 980 xương |
| **Wrong Index Count** | `2` | `22` | `+20` | Tăng do `S1` định vị được số xương gấp 3,5 lần `S0` |
| **Undefined HD95 Count** | `74` | `0` | **`-74`** | `S1` triệt tiêu hoàn toàn hiện tượng bỏ trống kênh |
| **Chi phí GPU (giờ)** | `5.995` | `4.749` | `-1.246` | `S1 = 1.158` (Stage A) + `3.591` (Stage B) |

### 1.2. Nhánh B — Phát hiện Gãy xương sườn (`DET-F0` vs `DET-F1-PROJECTED`)

Nguồn: `docs/frac_task3_handoff.md` (Jobs `477771`, `479260`) và `docs/pipeline_handoff.md` (Job `482472` val & Job `482608` **ONE-SHOT reserved test**). Ngưỡng vận hành khóa trên validation được lưu bất biến tại `configs/association/xraydar_val_locked_v1.json` (`SHA-256: 8d7694ad...`).

| Tập / Chỉ số | `F0` (COCO → Real) | `F1-PROJECTED` (DRR → Real) | Chênh lệch (`F1 - F0`) | Nhận xét |
|---|---:|---:|---:|---|
| **Val (149 ảnh, 23 box): Mean FROC** | **`0.08075`** | `0.06211` | `-0.01864` | `F0` dẫn đầu trên validation |
| **Val: AP50 / mAP@50–95** | `0.02574 / 0.00393` | **`0.05387 / 0.01613`** | `+0.02813` (AP50) | `F1` tăng +2,81 điểm % AP50 |
| **Val @ `0.50`: TP / FP / FN** | `3 / 28 / 20` (`0.1879` FP/ảnh) | `0 / 0 / 23` (`0.0000` FP/ảnh) | `N/A` | `F1` không xuất dự đoán ở ngưỡng `0.50` |
| **Val @ `FP ≤ 0.5` locked thr** | `thr=0.40163`: `4 / 49 / 19` | `thr=0.20162`: `2 / 18 / 21` | `N/A` | Recall `17.39%` vs `8.70%` |
| **TEST (188 ảnh, 23 box): Mean FROC** | `0.00000` | **`0.04969`** | **`+0.04969`** | `F1` vượt `F0` trên tập test niêm phong |
| **TEST: AP50** | `0.00092` | **`0.01477`** | `+0.01385` | Tín hiệu thăm dò tích cực cho DRR pretraining |
| **TEST: AP75** | `0.000007` | **`0.013887`** | `+0.013880` | `168` ảnh âm, `0` ignore |
| **TEST: mAP@50–95** | `0.00013` | **`0.00984`** | `+0.00971` | Đánh giá cấp ảnh (thiếu mã bệnh nhân) |
| **TEST @ `0.50`: TP / FP / FN** | `0 / 46 / 23` (`0.2447` FP/ảnh) | `0 / 0 / 23` (`0.0000` FP/ảnh) | `N/A` | Cả hai đều `0` TP ở ngưỡng `0.50` |
| **TEST @ locked val thr: TP / FP / FN** | `0 / 83 / 23` (`0.40163`) | **`1 / 12 / 22`** (`0.20162`) | `N/A` | `F1` `prec=7.69%, rec=4.35%, 0.0638` FP/ảnh |

---

## 2. Đánh giá Association, Abstention (`undetermined`) & Domain-Shift

### 2.1. Blind DRR Association Matrix (`scope_hints=None`, 69 CTs — `docs/pipeline_handoff.md`)

Tách riêng **`val/val` (`11` CT chưa từng thấy trong cả S1 và F1, `77` box hợp lệ)** để đánh giá không thiên lệch (`val/train` có `58` CT đã thấy khi pretrain S1).

| Nguồn Mask | Abstention | Split | Coverage | Selective Rib-ID Acc | Laterality | Wrong Side / Idx | Blind Non-target Rej |
|---|---|---|---:|---:|---:|---:|---:|
| `GT Mask` *(ceiling)* | OFF | `all (69)` | `100.0%` | `90.51%` (`353/390`) | `100.0%` | `0 / 37` | `0/45` (`0.00%`) |
| `GT Mask` *(ceiling)* | **ON** | **`val/val (11)`** | `62.34%` | **`100.0%`** (`48/48`) | `100.0%` | `0 / 0` | `3/9` (`33.33%`) |
| `SEG-S1-PRETRAIN` *(Stage A)* | OFF | `all (69)` | `100.0%` | `83.33%` (`325/390`) | `100.0%` | `0 / 65` | `0/45` (`0.00%`) |
| `SEG-S1-PRETRAIN` *(Stage A)* | **ON** | **`val/val (11)`** | `67.53%` | **`80.77%`** (`42/52`) | `100.0%` | `0 / 10` | `4/9` (`44.44%`) |
| `SEG-S1` *(55 VinDr epochs, best ep 34)* | OFF | `all (69)` | `96.67%` | `24.67%` (`93/377`) | `95.23%` | `18 / 266` | `4/45` (`8.89%`) |
| `SEG-S1` *(55 VinDr epochs, best ep 34)* | **ON** | **`val/val (11)`** | `18.18%` | `35.71%` (`5/14`) | `100.0%` | `0 / 9` | `9/9` (`100.0%`) |

* **Chẩn đoán Domain-Shift rõ nét:** Trên tập `val/val` chưa từng thấy, `SEG-S1` (dừng sớm ở **55/100 epoch** fine-tune trên VinDr thật, best epoch `34`) chỉ đạt **`35.71%`** selective Rib-ID accuracy trên ảnh DRR, trong khi `SEG-S1-PRETRAIN` đạt **`80.77%`** (**`+45.05 pp`**). Ngược lại, trên phim X-quang thật PA đứng (`1499491.png`), `SEG-S1` bám sát cả 20 xương sườn. Điều này chứng minh **mô hình Stage-B chuyên biệt cho CXR thật đã dịch miền (domain shift) xa khỏi DRR**.

### 2.2. Abstention trên X-Raydar thật (`rib_id_accuracy = N/A`, thiếu nhãn chuyên gia)

* **Tập Test (188 ảnh, Job `482608`):**
  * `F0@0.50` (`46` dets): `6` assigned (`13.0%`), **`40` undetermined (`87.0%`)** (`ambiguous_overlap=21`, `no_candidate_within_reach=7`, `ambiguous_margin=6`, `low_association_score=6`).
  * `F0@0.40163` (`83` dets): `13` assigned (`15.7%`), **`70` undetermined (`84.3%`)**.
  * `F1-PROJECTED@0.20162` (`13` dets): `4` assigned (`30.8%`), **`9` undetermined (`69.2%`)** (`ambiguous_overlap=8`, `ambiguous_margin=1`).
* **Kiểm tra trực tiếp ca TP duy nhất trên tập Test (`F1-PROJECTED@0.20162`):** `image=604802` (`paired_readers`, `IoU=0.8028`, `score=0.3118`) được cơ chế abstention gán **`undetermined: ambiguous_overlap`** (`margin=0.0155 < 0.08`) giữa **`R6`** (`score=0.7167`, `overlap=52.4%`, `dist=0.83 px`) và **`R3`** (`score=0.7012`, `overlap=59.2%`, `dist=25.18 px`). Điều này chứng minh cơ chế fail-closed hoạt động đúng thiết kế khi hai xương sườn chồng lấp trong BBox, tránh ép gán sai số xương.

---

## 3. Phân tích Lỗi Chi tiết (Failure Analysis)

### 3.1. Segmentation (`S0` vs `S1`) trên 49 ảnh holdout (980 xương sườn)

* **`47 / 49` ảnh (`95.9%`)** cải thiện với `SEG-S1` ($\Delta$ trung vị `+0.2140`, lớn nhất `+0.3890` ở `holdout_046`); chỉ **`2 / 49` ảnh** giảm nhẹ (`holdout_041`: `-0.0350`, `holdout_036`: `-0.0237`).
* **DRR pretraining triệt tiêu sập kênh ở `S0`:** `S0` sập hoàn toàn ở `R3` (`Dice=0.0000`, bỏ trống `25/49`) và `R10` (`Dice=0.0000`, bỏ trống `48/49`), gây `74` cặp `undefined HD95`. `S1` cải thiện **cả 20/20 kênh** và đạt **`0/980` bỏ trống (`undefined HD95 = 0`)**.
* **Gradient giải phẫu:** Xương trên tốt nhất (`L1=0.8090`, `R1=0.8016`); xương dưới yếu nhất (`R10=0.4817`, `L10=0.5476`, `R9=0.5783`, `L9=0.5889`) do bóng gan/cơ hoành/bóng tim che lấp.
* **Soi trực quan overlay (`outputs/evaluation/ablation_holdout/overlays/`):**
  * `holdout_000` (thấp nhất `S1`, `0.3757`): cung sườn cuối chìm sau vòm hoành/tim, đứt đoạn vùng chồng lấp.
  * `holdout_041` (regression lớn nhất, `-0.0350`): phim tương phản gắt, dị vật dây chuyền kim loại ở cổ, bóng hơi dạ dày rõ; `S1` hơi mảnh ở nửa trái sau tim.
  * `holdout_046` (tăng mạnh nhất, `+0.3890`): `S0` mất gần trắng nửa trên phổi trái, `S1` khôi phục liên tục khung 20 xương.

### 3.2. Nguyên nhân Fracture Detection hiệu năng thấp

1. **Dữ liệu dương thật cực ít:** X-Raydar train chỉ có `61` ảnh dương (`76` box); validation `15` ảnh dương (`23` box); test `20` ảnh dương (`23` box). Mỗi box chiếm `4.35%` recall nên phương sai rất cao.
2. **Nhiễu nhãn chiếu tự động (`projection_only`):** `4.415` box chiếu từ 3D CT RibFrac xuống 2D PA (`threshold_mm = 0`, chưa duyệt lâm sàng) bao gồm cả ổ gãy khó/không thấy trên phim 2D.
3. **Điểm số chưa hiệu chuẩn:** `F1-PROJECTED` cho `0` dự đoán tại `0.50` trên cả val và test; chỉ bắt đầu xuất TP khi hạ về ngưỡng khóa `0.20162`.
4. **Domain gap DRR (PA nằm ngửa) vs X-quang thật (PA đứng + AP nằm):** Ảnh **AP tại giường có mờ nhu mô (`1015023.png`)** làm suy giảm rõ rệt mask của `SEG-S1` và thay đổi tỷ lệ hình học xương sườn.

---

## 4. Kiểm chứng Ứng dụng, Hiệu năng & Tương đương Số học (`APP-01` & `APP-04`)

### 4.1. `APP-01` — Parity giữa `RibMapXPipeline` và HTTP `/api/analyze` (PR #22)
* **4/4 model Hugging Face pinned đã xác minh live SHA-256:** `SEG-S1` (`40a20417...`), `SEG-S0` (`5194474b...`), `F1-PROJECTED` (`ded4bf9d...`), `F0` (`2986375d...`).
* **Kiểm thử tự động:** `439/439` tests passed (gồm parity `FRAC-04` vs `HTTP /api/analyze` trên ảnh DICOM/PNG không vuông `240×360` & `360×240`, mask parity `IoU ≥ 0.95`, và cách ly import runtime).
* **Thực nghiệm live trên ảnh công khai CC0 `chest-pa.png` (`1956×2412`, CPU):**
  * `SEG-S1 + F1-PROJECTED` (`default 0.50` & `val_fp_0.5 0.20162`): `20/20` kênh hoạt động, `n_assoc = 0`, **khớp 100%** giữa `RibMapXPipeline` và `POST /api/analyze` (`~12.8–14.9 s` CPU).
  * `SEG-S0 + F0` (`val_fp_0.5 0.40163`): `19/20` kênh hoạt động, `n_assoc = 1` (`assigned`, `rib_id = L5`, `det_score = 0.5665`), **khớp 100%** giữa `predict_image()` và `POST /api/analyze` (`11.48 s` CPU). *(Lưu ý: dự đoán `L5` chưa có nhãn xác nhận lâm sàng.)*

### 4.2. `APP-04` — Benchmark CPU vs RTX 5060 GPU & Kiểm thử Hệ thống (PR #23)
Nguồn: `docs/APP04_BENCHMARK_REPORT.md` (`app04_benchmark_summary.json`, SHA-256 `04308e70...`) và `docs/APP04_SYSTEM_TEST_REPORT.md` (`app04_release_checks.json`, SHA-256 `f9011e41...`).
* **Tương đương số học CPU (`torch 2.16.0+cpu`) vs RTX 5060 (`torch 2.11.0+cu128`) trên `chest-pa.png` (grid `[415, 512]`):**
  * `SEG-S1` (`20/20` kênh): **Mean Dice `0.999360`**, Min Dice `0.995846` (`L10`), lệch tối đa `8 px`.
  * `SEG-S0` (`19/19` kênh): **Mean Dice `0.999316`**, Min Dice `0.998042` (`L1`), lệch tối đa `5 px`.
  * `DET-F0` (`L5`): `det_score` CPU `0.566468` vs GPU `0.566947` (`+0.000479`), lệch `bbox_xyxy` tối đa **`0.1708 px`**, trùng 100% thứ hạng Top-5 (`L5 > L7 > L4 > L6 > L10`).
* **Độ trễ cô lập (`2026-12-25`, `chest-pa.png 1956×2412`):**
  * `SEG-S1 + F1-PROJECTED` (`default`): CPU median `13,344 ms` direct / `13,509 ms` HTTP vs RTX 5060 median **`483 ms` direct / `765 ms` HTTP** (**`27.63×`** direct), VRAM đỉnh `2,154 MiB` alloc / `2,866 MiB` reserved (bất biến từ `512²` đến `3000×2500`).
  * **Nút cổ chai phát hiện được:** khi có `≥ 1` box (`SEG-S0 + F0`, `L5`), bước CPU-side `restore_prob_mask_to_original` + `cv2.distanceTransform` tốn `881 ms` (CPU) / `1,127 ms` (GPU), lớn gấp `2.4×` tổng thời gian 2 mạng nơ-ron trên GPU (`471 ms`).
* **Hệ thống & Đóng gói (`2026-12-26`, bản ứng viên PR #23):** **`473/473` tests passed**, non-root Docker (`UID 10001`, không mạng) chạy sạch bundle `S1/F1`, bỏ `/api/sample` demo và bổ sung batch queue đa ảnh ẩn danh hóa tên file (`film-01`, `film-02`, ...). *(Phạm vi: không gồm kiểm chứng PACS bệnh viện hay lâm sàng.)*

---

## 5. Kết luận, Giới hạn & Đề xuất

* **Kết luận:** Pretraining DRR mang lại cải thiện **lớn và nhất quán** cho phân đoạn & đánh số xương sườn (`+0.1926` Macro Dice, 95% CI `[+0.1650, +0.2186]`, `0/2000` resamples `≤ 0`; `+0.4296` Rib ID Recall; triệt tiêu sập kênh). Với phát hiện gãy xương, `F1-PROJECTED` cho tín hiệu thăm dò tích cực so với `F0` trên tập test niêm phong (`AP50 0.01477 vs 0.00092`, `FROC 0.04969 vs 0.00000`), nhưng hiệu năng tuyệt đối còn **thấp hơn nhiều mức ứng dụng lâm sàng**. Cơ chế abstention (`undetermined`) vận hành đúng mục tiêu an toàn.
* **Kiểm tra mẫu số nhãn thiếu trên holdout (APP-04 checklist):** Cả hai file JSON `s0_holdout` và `s1_holdout` đều ghi nhận **`980/980` (`100%`) `is_valid_gt = True`** (`0` nhãn thiếu trên `49 ảnh × 20 sườn`).
* **Giới hạn:** Single seed (`42`), thiếu mã bệnh nhân (đánh giá cấp ảnh), thiếu nhãn chuyên gia `rib_id` trên X-Raydar (`N/A`), `n = 23` box trên cả val và test, đơn vị `HD95/ASSD` lịch sử chưa xác minh lại do JSON tạo lúc `11:10:10+07:00` trước commit `03c1abe` (`13:40:05+07:00`), bootstrap `0/2000` không phải calibrated two-sided p-value, và lệch nhẹ CPU vs H200 CUDA (1 box `SEG-S1`).
* **Đề xuất:** (1) Bổ sung DRR tư thế **AP + nhiễu/dị vật** và ràng buộc thứ tự giải phẫu `R1→R10, L1→L10`; (2) Duyệt trực quan nhãn chiếu `FRAC-02`, mở rộng dữ liệu X-quang gãy xương thật, thử **anatomy-guided detection** dùng mask `SEG-S1`; (3) Tối ưu bước CPU `restore_prob_mask_to_original` + `distanceTransform` khi có box đề xuất; (4) Gán nhãn bác sĩ cho một tập mẫu X-Raydar để đo Association Accuracy thật trên ảnh lâm sàng.
