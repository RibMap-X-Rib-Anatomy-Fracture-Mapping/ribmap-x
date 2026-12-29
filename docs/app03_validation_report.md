# RibMap-X — Báo cáo Kiểm chứng Khoa học & Đánh giá Toàn hệ thống (APP-03)

- **Task:** `APP-03 — Scientific & End-to-End Validation`
- **Phụ trách:** Quốc Nguyên
- **Ngày cập nhật:** 2026-12-28 (UTC+7)
- **Git baseline kiểm chứng:** `19eb16d` (`main` — đã bao gồm PR #20 `FRAC-04`, PR #21 `APP-02`, PR #22 `APP-01`, PR #23 `APP-04`)
- **Giao thức tham chiếu:** `docs/RibMap-X_experiment_protocol.md` (v1.1) & `FRAC-XRAYDAR-v1`, khóa `seed = 42`
- **Workbook & Gói đóng gói thống nhất (off-Git):** `outputs/app03_validation/` (**9 sheets** trong `ribmapx_app03_validation.xlsx`, `01_segmentation/`, `02_error_buckets/`, `03_overlays/`, `04_reports_and_metadata/`, `README.md`, `manifest.json`, `SHA256SUMS.txt` — tạo tự động bởi `scripts/build_app03_validation_workbook.py`)

> **Cam kết trung thực khoa học:** Toàn bộ số liệu trong báo cáo được trích nguyên bản từ các artifact đã xác minh SHA-256 trên máy local hoặc các handoff chính thức trên `main @ 19eb16d`. Không bịa đặt số liệu hay ground truth; mọi hạng mục thiếu ground truth ghi **`N/A`**.

---

## 1. Bảng Metrics Chính thức

### 1.0. Tóm tắt Huấn luyện & Validation (`seed = 42`)

| Mô hình / Giai đoạn | Run ID / Job | Epoch chạy / Best (gốc 0) | Điểm Validation chính | Chi phí GPU / VRAM đỉnh | Git / Protocol | SHA-256 `best.pt` (16 ký tự đầu) |
|---|---|---:|---|---|---|---|
| `SEG-S0` (VinDr real-only) | `SEG-S0-42-001` | `100 / best 98` | Macro Dice `0.4878` | `5.995 GPU-h` / `N/A` | `2964c21` / v1.0 | `5194474bae21cb75` |
| `SEG-S1` Stage A (PA DRR) | `SEG-S1-42-001` | `60 / best 59` | Macro Dice `0.7609` | `1.158 GPU-h` / `N/A` | `cf3c83e` / v1.1 | `a976b812748129a1` |
| `SEG-S1` Stage B (VinDr FT) | `SEG-S1-42-001` | `55 of 100 / best 34` | Macro Dice `0.6899` | `3.591 GPU-h` / `N/A` | `cf3c83e` / v1.1 | `14c1bbe553091b01` |
| `DET-F0` (X-Raydar real-only) | Job `477771` | `49 / best 28` | Mean FROC `0.08075` | `52.0 min` / `4.37 GiB` | `83d42c5` / `FRAC-XRAYDAR-v1` | `6b926e25acc28397` |
| `DET-F1` Stage A (DRR projected) | Job `479260` | `47 / best 34` | DRR val (`69` ảnh / `435` box) | `71.4 min` / `4.87 GiB` | `98d0ed1` / `FRAC-XRAYDAR-v1` | `8035d3f084080567` |
| `DET-F1` Stage B (X-Raydar FT) | Job `479260` | `29 / best 8` | Mean FROC `0.06211` | `30.8 min` / `4.38 GiB` | `98d0ed1` / `FRAC-XRAYDAR-v1` | `a7df69e44f5a380b` |

### 1.1. Nhánh A — Phân đoạn & Đánh số Xương sườn (`SEG-S0` vs `SEG-S1`)

Đánh giá **một lần duy nhất** trên **49 ảnh holdout chính thức** của VinDr-RibCXR (`split SHA-256: e3d5ce8c...`), `U-Net++ / EfficientNet-B0`, `20` kênh sigmoid độc lập (`R1–R10, L1–L10`), ngưỡng `0.50`, `seed = 42`.

| Chỉ số | `SEG-S0` (Real-only) | `SEG-S1` (PA DRR Pretrain → FT) | Chênh lệch (`S1 - S0`) | Ghi chú / Kiểm định |
|---|---:|---:|---:|---|
| **Macro Dice** | `0.4871` | `0.6797` | **`+0.1926`** | 95% CI `[+0.1650, +0.2186]`; `0/2000` bootstrap resamples có `Δ ≤ 0` *(không phải calibrated two-sided p-value)* |
| **Macro IoU** | `0.3599` | `0.5512` | **`+0.1913`** | 95% CI `[+0.1627, +0.2174]`; `0/2000` bootstrap resamples có `Δ ≤ 0` |
| **Macro Precision** | `0.5911` | `0.7366` | `+0.1455` | Trung bình cấp ảnh (`N = 49`) |
| **Macro Recall** | `0.4485` | `0.6571` | `+0.2086` | Trung bình cấp ảnh (`N = 49`) |
| **HD95** *(historical, scale unverified)* | `53.3614` (`n=906`) | `27.4659` (`n=980`) | **`-25.8955`** | **Survivorship bias:** `S0` loại `74` kênh rỗng; JSON lưu lúc `2026-12-12T11:10:10+07:00` **trước** `03c1abe` (`13:40:05+07:00`) |
| **ASSD** *(historical, scale unverified)* | `16.1871` (`n=906`) | `6.0908` (`n=980`) | **`-10.0963`** | Thiếu metadata `surface_distance_units` trong JSON gốc *(không chạy lại holdout)* |
| **Rib ID Recall** | `0.1776` | `0.6071` | **`+0.4296`** | Đúng vị trí và đúng số sườn (`R1–R10, L1–L10`) |
| **Rib Localization Recall** | `0.1796` | `0.6296` | `+0.4500` | Định vị đúng hình học xương sườn (`176 → 617` xương trên `980`) |
| **Wrong Side Count** | `0` | `0` | `0` | Không nhầm bên trái/phải trên cả `980` xương |
| **Wrong Index Count** | `2` (`1.14%` of `176`) | `22` (`3.57%` of `617`) | `+20` (`11×`) | Tỷ lệ nhầm thứ tự có điều kiện trong nhóm đã định vị tăng từ `1.14%` lên `3.57%`, do `S1` phục hồi các xương khó/chồng lấp mạnh (`R3, R9, R10, L6`) mà `S0` bỏ trống |
| **Undefined HD95 Count** | `74` | `0` | **`-74`** | `S1` triệt tiêu hoàn toàn hiện tượng bỏ trống kênh |
| **Chi phí GPU huấn luyện (giờ)** | `5.995` | `4.749` | `-1.246` | Chỉ gồm training (`S1`: `60` DRR ep `1.158 h` + `55` real ep `3.591 h`; `S0`: `100` real ep). **Chưa tính** chi phí sinh 647 CT DRR trên H200 (`job 198225`) |

### 1.2. Nhánh B — Phát hiện Gãy xương sườn (`DET-F0` vs `DET-F1-PROJECTED`)

Nguồn: `docs/frac_task3_handoff.md` (Jobs `477771`, `479260`) và `docs/pipeline_handoff.md` (Job `482472` val & Job `482608` **ONE-SHOT reserved test**). Ngưỡng vận hành khóa trên validation được lưu bất biến tại `configs/association/xraydar_val_locked_v1.json` (`SHA-256: 8d7694ad...`).

| Tập / Chỉ số | `F0` (COCO → Real) | `F1-PROJECTED` (DRR → Real) | Chênh lệch (`F1 - F0`) | Nhận xét |
|---|---:|---:|---:|---|
| **Val (149 ảnh, 23 box): Mean FROC** | **`0.08075`** | `0.06211` | `-0.01864` | `F0` dẫn đầu trên validation |
| **Val: AP50** | `0.02574` | **`0.05387`** | `+0.02813` | `F1` tăng +2,81 điểm % AP50 |
| **Val: AP75** | `0.00000437` | `0.00000` | `-0.00000437` | Độ khít BBox rất thấp |
| **Val: mAP@50–95** | `0.00393` | **`0.01613`** | `+0.01220` | Mẫu validation rất nhỏ (`23` GT box) |
| **Val @ `0.50`: TP / FP / FN** | `3 / 28 / 20` (`0.1879` FP/ảnh) | `0 / 0 / 23` (`0.0000` FP/ảnh) | `—` | `F1` không xuất dự đoán ở ngưỡng `0.50` |
| **Val @ `FP ≤ 0.5` locked thr** | `thr=0.40163`: `4 / 49 / 19` | `thr=0.20162`: `2 / 18 / 21` | `—` | Recall `17.39%` vs `8.70%` |
| **TEST (188 ảnh, 23 box): Mean FROC** | `0.00000` | **`0.04969`** | **`+0.04969`** | `F1` vượt `F0` trên tập test niêm phong |
| **TEST: AP50** | `0.00092` | **`0.01477`** | `+0.01385` | Tín hiệu thăm dò tích cực cho DRR pretraining |
| **TEST: AP75** | `0.000007` | **`0.013887`** | `+0.013880` | `168` ảnh âm, `0` ignore |
| **TEST: mAP@50–95** | `0.00013` | **`0.00984`** | `+0.00971` | Đánh giá cấp ảnh (thiếu mã bệnh nhân) |
| **TEST @ `0.50`: TP / FP / FN** | `0 / 46 / 23` (`0.2447` FP/ảnh) | `0 / 0 / 23` (`0.0000` FP/ảnh) | `—` | Cả hai đều `0` TP ở ngưỡng `0.50` |
| **TEST @ locked val thr: TP / FP / FN** | `0 / 83 / 23` (`0.40163`) | **`1 / 12 / 22`** (`0.20162`) | `—` | `F1` `prec=7.69%, rec=4.35%, 0.0638` FP/ảnh |

---

## 2. Đánh giá Association, Abstention (`undetermined`) & Domain-Shift

### 2.1. Blind DRR Association Matrix — `GT BBox` oracle (`scope_hints=None`, 69 CTs — `docs/pipeline_handoff.md`)

> **Lưu ý phân biệt oracle vs đầu cuối:** Toàn bộ Bảng 2.1 đánh giá bộ liên kết trên **`GT fracture bounding boxes`** (đã biết trước vị trí hộp gãy chính xác), **không phải** độ chính xác đầu cuối khi detector tự đề xuất hộp gãy. Tách riêng **`val/val` (`11` CT chưa từng thấy trong cả S1 và F1, `77` box hợp lệ)** để đánh giá không thiên lệch (`val/train` có `58` CT đã thấy khi pretrain S1).

| Nguồn Mask | Abstention | Split | Coverage | Selective Rib-ID Acc | Laterality | Wrong Side / Idx | Blind Non-target Rej |
|---|---|---|---:|---:|---:|---:|---:|
| `GT Mask` *(ceiling)* | OFF | `all (69)` | `100.0%` | `90.51%` (`353/390`) | `100.0%` | `0 / 37` | `0/45` (`0.00%`) |
| `GT Mask` *(ceiling)* | **ON** | **`val/val (11)`** | `62.34%` | **`100.0%`** (`48/48`) | `100.0%` | `0 / 0` | `3/9` (`33.33%`) |
| `SEG-S1-PRETRAIN` *(Stage A)* | OFF | `all (69)` | `100.0%` | `83.33%` (`325/390`) | `100.0%` | `0 / 65` | `0/45` (`0.00%`) |
| `SEG-S1-PRETRAIN` *(Stage A)* | **ON** | **`val/val (11)`** | `67.53%` | **`80.77%`** (`42/52`) | `100.0%` | `0 / 10` | `4/9` (`44.44%`) |
| `SEG-S1` *(55 VinDr epochs, best ep 34)* | OFF | `all (69)` | `96.67%` | `24.67%` (`93/377`) | `95.23%` | `18 / 266` | `4/45` (`8.89%`) |
| `SEG-S1` *(55 VinDr epochs, best ep 34)* | **ON** | **`val/val (11)`** | `18.18%` | `35.71%` (`5/14`) | `100.0%` | `0 / 9` | `9/9` (`100.0%`) |

* **Kết quả đầu cuối trên DRR (`Pred BBox + Pred Mask`, `docs/pipeline_handoff.md:144`):** `F0@0.50` (`SEG-S1-PRETRAIN`) chỉ đạt **`TP=2, FP=9, FN=433` (`AP50=0.0070`)** (`cond_tp` ON: `1/1`, `cov=50%`); `F1-PROJECTED@0.20162` (`SEG-S1-PRETRAIN`) đạt **`TP=1, FP=6, FN=434`** (`cond_tp` ON: `0/1` do `ambiguous_overlap`).
* **Chẩn đoán Domain-Shift rõ nét:** Trên tập `val/val` chưa từng thấy (cỡ mẫu nhỏ: **`11` CT / `77` box**; sai khác `1` box giữa CPU blind `5/14` và H200 CUDA `5/13`), `SEG-S1` (dừng sớm ở **55/100 epoch** fine-tune trên VinDr thật, best epoch `34`) chỉ đạt **`35.71%`** selective Rib-ID accuracy trên ảnh DRR, trong khi `SEG-S1-PRETRAIN` đạt **`80.77%`** (**`+45.05 pp`**). Ngược lại, trên phim X-quang thật PA đứng (`1499491.png`), `SEG-S1` bám sát cả 20 xương sườn. Điều này chứng minh **mô hình Stage-B chuyên biệt cho CXR thật đã dịch miền (domain shift) xa khỏi DRR**.

### 2.2. Abstention trên X-Raydar thật (`rib_id_accuracy = N/A`, thiếu nhãn chuyên gia)

| Tập | Mô hình | Ngưỡng | Tổng det | Assigned | Undetermined | Coverage | Abstention Rate | `ambig_overlap` | `ambig_margin` | `low_assoc` | `no_cand` | `insuff_overlap` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val (`149`) | `F0` | `0.50` | `31` | `6` | `25` | `19.35%` | `80.65%` | `15` | `7` | `2` | `1` | `0` |
| Val (`149`) | `F0` | `0.40163` | `53` | `12` | `41` | `22.64%` | `77.36%` | `22` | `11` | `4` | `3` | `1` |
| Val (`149`) | `F1-PROJECTED` | `0.20162` | `20` | `7` | `13` | `35.00%` | `65.00%` | `9` | `1` | `2` | `1` | `0` |
| Test (`188`) | `F0` | `0.50` | `46` | `6` | `40` | `13.04%` | `86.96%` | `21` | `6` | `6` | `7` | `0` |
| Test (`188`) | `F0` | `0.40163` | `83` | `13` | `70` | `15.66%` | `84.34%` | `40` | `14` | `8` | `7` | `1` |
| Test (`188`) | `F1-PROJECTED` | `0.20162` | `13` | `4` | `9` | `30.77%` | `69.23%` | `8` | `1` | `0` | `0` | `0` |

* **Đối chiếu trực tiếp Bảng 2.2 với TP/FP (Bảng 1.2) trên tập Test X-Raydar (`188` ảnh, `23` GT box):**
  * `F0@0.50` (`TP=0, FP=46`) → **`6/6 (100%)`** hộp `assigned` là **False Positive** phát hiện gãy.
  * `F0@0.40163` (`TP=0, FP=83`) → **`13/13 (100%)`** hộp `assigned` là **False Positive**.
  * `F1-PROJECTED@0.20162` (`TP=1, FP=12`, ca TP duy nhất `604802` đã bị từ chối) → **`4/4 (100%)`** hộp `assigned` cũng là **False Positive**.
  * **Kết luận đầu cuối trên X-Raydar Test:** **`0/23 (0%)`** ổ gãy thật được đồng thời phát hiện đúng và gán số sườn tại tất cả các điểm vận hành đã đánh giá. *(Ghi chú: `F1@0.50` không có dòng trong Bảng 2.2 vì tạo `0` dự đoán trên cả Val và Test.)*
* **Kiểm tra trực tiếp ca TP duy nhất trên tập Test (`F1-PROJECTED@0.20162`):** `image=604802` (`paired_readers`, `IoU=0.8028`, `score=0.3118`) được cơ chế abstention gán **`undetermined: ambiguous_overlap`** (`margin=0.0155 < 0.08`) giữa **`R6`** (`score=0.7167`, `overlap=52.4%`, `dist=0.83 px`) và **`R3`** (`score=0.7012`, `overlap=59.2%`, `dist=25.18 px`). Điều này chứng minh cơ chế fail-closed hoạt động đúng thiết kế khi hai xương sườn chồng lấp trong BBox, tránh ép gán sai số xương.

### 2.3. Đánh giá Chất lượng Nhãn Gãy Chiếu từ CT (`FRAC-02`) & Duyệt Chuyên gia

* Theo `docs/frac_task2_handoff.md`: bản release `detector_projected.json` dùng cho `F1-PROJECTED` gồm **`488` ảnh DRR / `4.415` BBox** (`train: 419` ảnh dương / `3.980` box; `val: 69` ảnh, `60` dương / `435` box) với `threshold_mm = 0` và **`label_source = projection_only`**.
* **Kiểm định pilot duyệt tay (`4` CT train, `29` ứng viên tại `0.1 mm`):** `17/29` không rõ loại gãy (`label_code = -1`), `6/29` chồng lấp phép chiếu giữa các ổ gãy, **`0` BBox được duyệt chính thức để release**.
* **Trạng thái chuyên gia y khoa:** Chưa có bác sĩ chẩn đoán hình ảnh độc lập ký duyệt lại toàn bộ `4.415` BBox chiếu hoặc gán `rib_id` thật cho X-Raydar (`N/A` / `PENDING_EXPERT_REVIEW`).

---

## 3. Phân tích Lỗi Chi tiết (Failure Analysis)

### 3.1. Segmentation (`S0` vs `S1`) trên 49 ảnh holdout (980 xương sườn)

* **`47 / 49` ảnh (`95.9%`)** cải thiện với `SEG-S1` ($\Delta$ trung vị `+0.2140`, lớn nhất `+0.3890` ở `holdout_046`); chỉ **`2 / 49` ảnh** giảm nhẹ (`holdout_041`: `-0.0350`, `holdout_036`: `-0.0237`).
* **Thống kê bucket lỗi tách riêng (`02_error_buckets/`):** `S1` giảm **FN cấp kênh** từ `74` (`R3=25`, `R10=48`, `R7=1`) xuống **`0`** và xương `Dice < 0.50` từ **`415/980`** xuống **`179/980`** (`-236` xương). **FP cấp kênh** đều bằng `0` ở cả hai nhánh do không có kênh vắng mặt nào (`0/980`) trong tập holdout (trong khi ở cấp pixel cả hai mô hình vẫn có FP đáng kể: Macro Precision `0.5911` cho `S0` và `0.7366` cho `S1`).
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
* **Mốc `2026-12-25` — Bản đo cô lập lịch sử (`APP04_BENCHMARK_REPORT.md` — dùng cho resolution sweep & CPU/GPU parity):**
  * `SEG-S1 + F1-PROJECTED` (`default`): CPU median `13,344 ms` direct / `13,509 ms` HTTP vs RTX 5060 median **`483 ms` direct / `765 ms` HTTP** (**`27.63×`** direct), VRAM đỉnh `2,154 MiB` alloc / `2,866 MiB` reserved (bất biến từ `512²` đến `3000×2500`).
  * Khi có `≥ 1` box (`SEG-S0 + F0`, `L5`), bước CPU-side `restore_prob_mask_to_original` + `cv2.distanceTransform` tốn `881 ms` (CPU) / `1,127 ms` (GPU), lớn gấp `2.4×` tổng thời gian 2 mạng nơ-ron trên GPU (`471 ms`).
* **Mốc `2026-12-26` — Bản ứng viên PR #23 hiện hành (`APP04_SYSTEM_TEST_REPORT.md` & `app04_release_checks.json`, `56` cặp đo direct+HTTP):**
  * `S1+F1` CC0 (`CPU n=3`): `12,971 ms` direct / `13,170 ms` ASGI; (`RTX 5060 n=20`): **`464 ms` direct / `791 ms` ASGI**.
  * `S0+F0` CC0 (`RTX 5060 n=5`, sau khi PR #23 bổ sung xuất `association_masks_native`): **`2,102 ms` direct / `2,765 ms` ASGI** (`assoc_and_overhead` median **`1,593 ms`**).
  * Thời gian E2E trình duyệt thực (từ chọn tệp → canvas + 2 animation frames, 1 lần quan sát): **`2.15 s`** (`S1+F1`) và **`4.60 s`** (`S0+F0`).
  * Hệ thống & đóng gói: **`473/473` tests passed**, non-root Docker (`UID 10001`, không mạng) chạy sạch bundle `S1/F1`, bỏ `/api/sample` demo và bổ sung batch queue đa ảnh ẩn danh hóa (`film-01`, `film-02`, ...). *(Phạm vi: không gồm kiểm chứng PACS bệnh viện hay lâm sàng.)*

---

## 5. Kết luận, Giới hạn & Đề xuất

* **Kết luận:** Pretraining DRR mang lại cải thiện **lớn và nhất quán** cho phân đoạn & đánh số xương sườn (`+0.1926` Macro Dice, 95% CI `[+0.1650, +0.2186]`, `0/2000` resamples `≤ 0`; `+0.4296` Rib ID Recall; triệt tiêu sập kênh). Với phát hiện gãy xương, `F1-PROJECTED` cho tín hiệu thăm dò tích cực so với `F0` trên tập test niêm phong (`AP50 0.01477 vs 0.00092`, `FROC 0.04969 vs 0.00000`), nhưng hiệu năng tuyệt đối còn **thấp hơn nhiều mức ứng dụng lâm sàng**. Cơ chế abstention (`undetermined`) vận hành đúng mục tiêu an toàn.
* **Kiểm tra mẫu số nhãn thiếu trên holdout (APP-04 checklist):** Cả hai file JSON `s0_holdout` và `s1_holdout` đều ghi nhận **`980/980` (`100%`) `is_valid_gt = True`** (`0` nhãn thiếu trên `49 ảnh × 20 sườn`).
* **Giới hạn (tuân thủ `Protocol v1.1 §6.3` và `eval_ablation_handoff.md`):**
  1. **Thống kê single-seed (`seed = 42`):** (i) Phép paired bootstrap `2.000` lần chỉ lượng hóa **test-set sampling variability** trên `2` checkpoint cố định (`N = 49` ảnh); (ii) **không** lượng hóa được **optimization/algorithmic stochasticity** (khởi tạo decoder/head, xáo trộn mini-batch, tính không tất định của CUDA AMP/cuDNN, worker scheduling); (iii) cần chạy đa seed (`3–5` seeds) khi có thêm ngân sách HPC để kiểm định giả thuyết liên runs.
  2. **Trôi phiên bản code/protocol:** `SEG-S0` (`v1.0`, `2964c21`) vs `SEG-S1` (`v1.1`, `cf3c83e`); `DET-F0` (`83d42c5`) vs `DET-F1` (`98d0ed1`, `same_environment=false`), cùng ngân sách bước tối ưu tổng khác nhau.
  3. **Ngữ cảnh baseline `SEG-S0` thấp:** Theo `eval_ablation_handoff.md`, `SEG-S0` đạt holdout Macro Dice `0.4871` và Rib ID Recall `0.1776`, nên một phần mức tăng `+0.1926` phản ánh dư địa cải thiện lớn trên baseline yếu.
  4. **Dữ liệu & đơn vị đo:** Đánh giá cấp ảnh (thiếu mã bệnh nhân); thiếu nhãn chuyên gia `rib_id` trên X-Raydar (`N/A`); mẫu nhỏ `n = 23` box trên cả Val và Test; đơn vị `HD95/ASSD` lịch sử chưa xác minh lại (`2026-12-12T11:10:10+07:00` trước commit `03c1abe` `13:40:05+07:00`) và bất đối xứng mẫu số (`S0: 906` vs `S1: 980`); bootstrap `0/2000` không phải calibrated two-sided p-value; lệch nhẹ CPU vs H200 CUDA (`1` box `SEG-S1`: `5/14` vs `5/13`).
  5. **Phạm vi kiểm chứng ứng dụng (`APP-01`/`APP-04`):** Parity live mới kiểm trên fixtures tổng hợp và `1` ảnh công khai CC0 (`chest-pa.png`); **chưa** kiểm parity đa ảnh trên tập phát triển thật (VinDr val / X-Raydar val), **chưa** kiểm thử khả dụng với người đọc lâm sàng, và **chưa** kiểm chứng PACS bệnh viện.
* **Đề xuất:** (1) Bổ sung DRR tư thế **AP + nhiễu/dị vật** và ràng buộc thứ tự giải phẫu `R1→R10, L1→L10`; (2) Duyệt trực quan nhãn chiếu `FRAC-02`, mở rộng dữ liệu X-quang gãy xương thật, thử **anatomy-guided detection** dùng mask `SEG-S1`; (3) Tối ưu bước CPU `restore_prob_mask_to_original` + `distanceTransform` khi có box đề xuất; (4) Gán nhãn bác sĩ cho một tập mẫu X-Raydar để đo Association Accuracy thật trên ảnh lâm sàng.
