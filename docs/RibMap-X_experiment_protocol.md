# RibMap-X — Experiment Protocol

**Version:** 1.1 · **Status:** LOCKED · **Project:** SE374 · **Team:** 4 members  
**Scope:** CT-derived DRR pretraining, rib segmentation/numbering on real chest X-rays, fracture pipeline integration.  
**Source of truth:** Tài liệu này là giao thức thí nghiệm chính thức đã được khóa; code, configs và báo cáo phải tuân theo phiên bản v1.1.

---

### Tóm tắt thay đổi phiên bản (Changelog v1.0 → v1.1)

1. **Giảm từ 3 seeds xuống 1 seed (42):** Khóa duy nhất seed `42` cho cả hai điều kiện S0 và S1. Sửa đồng bộ toàn bộ quy định về training, ablation, phân tích thống kê và nghiệm thu.
2. **Cập nhật phân tích thống kê:** Bỏ yêu cầu tính mean ± SD giữa các seeds. Duy trì phương pháp **paired bootstrap 2.000 lần** trên cùng bệnh nhân/ảnh test ở seed 42 (95% CI phân vị 2.5%–97.5%). Bổ sung giải trình chi tiết về **giới hạn thống kê của 1 seed** (đo lường biến thiên chọn mẫu test set nhưng không đo lường được phương sai thuật toán do khởi tạo ngẫu nhiên hay tối ưu stochastic).
3. **Làm rõ và hoàn thiện DRR Protocol:** Quy định chi tiết hình học chiếu PA-like (mô phỏng chùm tia X-quang ngực thẳng đứng tiêu chuẩn), chuẩn hóa CT orientation về hệ tọa độ giải phẫu LPS chuẩn, camera geometry, chiếu đồng bộ 20 rib masks thành 20 kênh nhị phân độc lập bảo toàn vùng chồng lấp giải phẫu, phân chia CT split trước khi render (seed 42), quy trình QC tối thiểu 10 ca CT đa dạng. Các tham số chưa thực nghiệm được đánh dấu tường minh là `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]` và cấm tự bịa giá trị.
4. **Khóa chặt chẽ quy trình ablation S0/S1:** S1 khởi tạo từ weights ImageNet → DRR pretraining (seed 42) → VinDr-RibCXR fine-tuning (seed 42). **Tuyệt đối cấm lấy checkpoint đã fine-tune của S0 để khởi tạo S1**. S0 và S1 giữ nguyên 100% real train/val/test split, kiến trúc U-Net++ EfficientNet-B0, tiền xử lý, siêu tham số và metrics.
5. **Quy định chống rò rỉ dữ liệu (Anti-Leakage):** Tuyệt đối không dùng 49 ảnh official holdout để chọn góc chiếu DRR, tinh chỉnh tham số camera, chỉnh siêu tham số hay chọn checkpoint. Thử nghiệm multi-view DRR (nếu có) phải là một thí nghiệm phụ riêng biệt (`SEG-S1-MULTIVIEW`), không gộp vào benchmark chính S1.
6. **Bảo tồn lịch sử run S0:** Run `SEG-S0-42-001` (seed 42) đã hoàn thành đạt chuẩn được bảo tồn toàn vẹn hash, metadata và weights, làm baseline đối chứng chính thức cho v1.1.

---

## 1. Nhiệm vụ và thí nghiệm chính

| ID | Quy trình | Vai trò | Trạng thái |
|---|---|---|---|
| `SEG-S0` | ImageNet initialization → fine-tune trên VinDr-RibCXR (seed 42) | Đối chứng không dùng DRR (Baseline) | **ĐÃ HOÀN THÀNH** (`SEG-S0-42-001`) |
| `SEG-S1` | Cùng ImageNet initialization → pretrain trên RibSeg v2-derived DRR (seed 42) → fine-tune trên **cùng** VinDr-RibCXR (seed 42) | Đánh giá tác động của DRR pretraining (Ablation) | Sẵn sàng triển khai |

- **Primary endpoint:** macro Dice của 20 xương sườn (`R1–R10, L1–L10`) trên **49 ảnh test X-quang thật** (official holdout).
- **Giả thuyết nghiên cứu:** $\Delta\text{Dice} = \text{Dice}(\text{S1}) - \text{Dice}(\text{S0})$ trên cùng seed 42; không mặc định $\Delta\text{Dice} > 0$.
- **Khóa quy tắc khởi tạo (Parity Invariant):** Cả S0 và S1 đều bắt đầu từ weights ImageNet của encoder EfficientNet-B0; decoder và segmentation head được khởi tạo ngẫu nhiên theo seed 42. **TUYỆT ĐỐI KHÔNG LẤY CHECKPOINT S0 ĐỂ KHỞI TẠO S1**, vì S0 đã được tối ưu hóa trên VinDr-RibCXR; việc tái sử dụng S0 sẽ gây hiện tượng double-training và rò rỉ phân phối thực, làm hỏng hoàn toàn tính hợp lệ khoa học của phép ablation.
- **Thử nghiệm mở rộng (Auxiliary Experiments):** Thử nghiệm multi-view DRR (nếu thực hiện) phải là một experiment phụ riêng biệt mang mã `SEG-S1-MULTIVIEW`, không được gộp vào hay thay thế cho benchmark chính S1 (single PA-like DRR).
- **Fracture detection:** Nhánh độc lập, **không nằm trong phép ablation S0/S1**. `DET-F0/F1` chỉ được kích hoạt bằng bản sửa protocol sau khi kiểm kê được bộ nhãn gãy 2D đủ hợp lệ. Không sử dụng CANDID-PTX.
- **Ứng dụng cuối:** Một segmentation checkpoint + một detection checkpoint; kết hợp tại inference bằng association và uncertainty. Không ghép weights, không train tuần tự segmentation thành detection.

---

## 2. Dữ liệu và phân chia

| Nguồn | Mục đích | Quy định |
|---|---|---|
| `RibSeg v2` | CT, nhãn giải phẫu → DRR và 20 rib masks | Kiểm tra ID, affine, orientation, nhãn xương |
| `RibFrac` | CT/nhãn gãy phục vụ nhánh fracture về sau | Chỉ ghép CT đúng ID và hệ tọa độ; không suy ra gãy nhìn thấy trên DRR |
| `VinDr-RibCXR` | Fine-tune, validation, test segmentation | Giữ **196 ảnh train / 49 ảnh official holdout**; R1–R10, L1–L10 |
| `VinDr-CXR` | Khảo sát nguồn nhãn gãy thật | Chưa sử dụng làm ground truth cho S0/S1 |

- **VinDr-RibCXR Split:** Duy trì **49 ảnh official holdout** chỉ dành riêng cho **1 lần đánh giá test cuối cùng**. Chia 196 ảnh còn lại thành **80% train (156 ảnh) / 20% internal validation (40 ảnh)** theo seed `42`, nhóm theo patient/case ID khi có thông tin. Manifest đã khóa: `data/splits/vindr_ribcxr_real_v1.json` (SHA-256 `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6`). S0 và S1 sử dụng **chính xác cùng** real train, internal validation và holdout test split này.
- **DRR Data Split:** Phân chia CT thành **80% DRR train / 20% DRR validation**, seed `42`, theo patient/CT gốc **TRƯỚC KHI RENDER**; toàn bộ ảnh chiếu sinh từ cùng một CT volume phải nằm trọn vẹn trong cùng một partition. Tuyệt đối không để rò rỉ ca bệnh giữa các tập train và validation. Kiểm tra chéo (ID audit) để bảo đảm không có bệnh nhân trùng giữa RibSeg v2 và VinDr-RibCXR.
- **Quy định chống rò rỉ dữ liệu test (Anti-Leakage Rule):** 49 ảnh official holdout tuyệt đối **KHÔNG ĐƯỢC PHÉP** sử dụng để:
  1. Lựa chọn hay tinh chỉnh góc chiếu, khoảng cách hoặc thông số camera DRR.
  2. Tinh chỉnh tiền xử lý, dải ngưỡng HU hoặc độ tương phản DRR.
  3. Lựa chọn siêu tham số huấn luyện (learning rate, batch size, augmentations).
  4. Lựa chọn checkpoint mô hình (checkpoint selection chỉ được thực hiện dựa trên internal validation macro Dice).
  Tất cả các quyết định kỹ thuật và hiệu chuẩn DRR phải hoàn tất trên tập CT và DRR validation / QC nội bộ trước khi thực hiện phép đánh giá cuối cùng.
- **Quy ước giải phẫu:** Kiểm tra trực quan ảnh–nhãn, orientation và quy ước **trái/phải theo bệnh nhân** (patient-centric). 20 kênh cố định: `R1…R10, L1…L10`; không suy ra R11/R12 là nền âm tính.
- **Quản lý dữ liệu:** Lưu manifest, split hash, dataset version, số mẫu và quy tắc loại mẫu. Phân biệt **unlabeled** với **negative**; không tự tạo nhãn âm tính từ dữ liệu thiếu chú giải.
- **Bảo mật và riêng tư:** Raw CT/CXR, DICOM, nhãn có hạn chế, DRR và dữ liệu định danh chỉ lưu tại local/lab được cấp quyền; **không commit hoặc upload lên GitHub/HF**.

---

## 3. Quy trình tạo DRR (DRR Simulation Protocol)

Quy trình tạo ảnh X-quang mô phỏng từ CT (DRR) và chiếu nhãn xương sườn 2D phục vụ pretraining S1 gồm các bước kỹ thuật bắt buộc sau:

### 3.1. Chuẩn hóa hệ tọa độ và hướng CT (CT Coordinate & Orientation Alignment)
1. **Chuẩn hóa Orientation:** Chuyển đổi toàn bộ volume CT từ RibSeg v2 / RibFrac về hệ tọa độ giải phẫu chuẩn **LPS (Left - Posterior - Superior)**.
2. **Kiểm tra ma trận Affine:** Xác minh ma trận affine, direction cosines, voxel spacing (mm) và origin của volume CT và mask nhãn 3D tương ứng, bảo đảm khớp tọa độ không gian voxel bit-for-bit trước khi xử lý.
3. **Xác minh hướng giải phẫu lâm sàng:** Đảm bảo trục Trái–Phải (Left–Right) của bệnh nhân tương ứng chính xác với quy chuẩn X-quang ngực: Bên trái giải phẫu của bệnh nhân (tim, vòm hoành trái, dạ dày) khi nhìn vào ảnh chiếu PA phải nằm ở **phía bên phải của ảnh** (chuẩn view phim X-quang đối diện người bệnh).

### 3.2. Hình học chiếu PA-like (Posteroanterior Projection Geometry)
1. **Hướng chiếu PA tiêu chuẩn:** Mô phỏng chùm tia X đi từ sau ra trước (**Posteroanterior - PA**): Nguồn phát tia X (virtual source) đặt tại phía lưng (Posterior), mặt phẳng đầu thu (virtual detector plane) đặt tại phía trước ngực (Anterior) của thể tích CT. Đây là tư thế chụp đứng tiêu chuẩn của phim X-quang ngực (erect PA CXR), giúp giảm độ phóng đại giả tạo của tim và bảo đảm hình thái xương sườn trước/sau khớp với phân phối ảnh VinDr-RibCXR.
2. **Mô hình tạo ảnh Beer-Lambert:** Tích phân độ suy giảm tia X qua thể tích mật độ CT:
   $$I(u, v) = I_0 \exp\left(-\int_{L(u, v)} \mu(x, y, z) \, dl\right)$$
   trong đó $\mu(x, y, z)$ là hệ số suy giảm tuyến tính được ánh xạ từ giá trị Hounsfield Units (HU) của voxel CT.
3. **Các tham số hình học camera cần hiệu chuẩn:**  
   *(Lưu ý: Không tự ý bịa các giá trị số khi chưa có đo đạc thực nghiệm; các tham số dưới đây được đánh dấu bắt buộc hiệu chuẩn trên các ca QC và khóa cố định trước khi render hàng loạt)*
   - Khoảng cách Nguồn – Đầu thu (**SDD / SID** - Source-to-Detector Distance): Tiêu chuẩn lâm sàng chụp ngực là ~1800 mm (1.8 m); giá trị trong camera ảo `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]`.
   - Khoảng cách Nguồn – Tâm vật thể (**SOD** - Source-to-Object Distance): `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]`.
   - Kích thước detector ảo, độ phân giải detector và pixel pitch (mm/pixel) để sau khi xử lý đưa về kích thước chuẩn **512×512**: `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]`.
   - Bước lấy mẫu tích phân dọc tia chiếu ($\Delta t$ tính theo mm dọc theo ray vector): `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]`.
   - Cửa sổ cường độ HU (Window/Level) và ngưỡng clipping HU `[HU_min, HU_max]` trước khi chuyển đổi sang attenuation $\mu$: `[CẦN HIỆU CHUẨN VÀ KHÓA TRƯỚC TRAINING]`.

### 3.3. Chiếu đồng bộ 20 rib masks (Synchronous 20-channel Mask Projection)
1. **Đồng bộ hình học 100%:** 20 nhãn xương sườn 3D riêng lẻ (`R1–R10, L1–L10`) phải được chiếu bằng **CHÍNH XÁC cùng ma trận hình học camera, góc quay, độ tịnh tiến và bước chiếu tia** như ảnh cường độ DRR.
2. **20 kênh nhị phân độc lập:** Mỗi xương sườn được chiếu vào **1 kênh nhị phân riêng biệt** (tạo thành tensor đầu ra kích thước `[20, 512, 512]`).
3. **Quy tắc chiếu mask:** Pixel $(u, v)$ tại kênh $k$ mang giá trị $1$ nếu tia chiếu tương ứng cắt qua voxel của xương sườn $k$ trong không gian 3D (vượt ngưỡng giao cắt / ray hit test đã được hiệu chuẩn), và mang giá trị $0$ nếu không cắt qua.
4. **Bảo toàn hoàn toàn hiện tượng chồng lấp giải phẫu (Anatomical Overlap Preservation):** Trong phép chiếu X-quang 2D, các xương sườn trước (anterior) và sau (posterior) tự nhiên đan chéo nhau trên đường đi của tia X. Việc chiếu thành 20 kênh sigmoid độc lập bảo đảm rằng tại cùng một tọa độ $(u, v)$, cả hai xương sườn chồng lên nhau (ví dụ: R4 và R5) đều mang giá trị $1$ ở kênh tương ứng của chúng.
5. **TUYỆT ĐỐI CẤM gộp 20 nhãn thành 1 mask phân lớp đa nhãn (multiclass/argmax):** Việc gộp thành 1 mask đa nhãn sẽ ép buộc mỗi pixel chỉ được thuộc về 1 xương duy nhất, làm mất toàn bộ vùng chồng lấp giải phẫu và phá vỡ cấu trúc nhãn 20 kênh sigmoid độc lập.

### 3.4. Quy trình Quality Control (QC $\ge$ 10 CT đa dạng trước khi render hàng loạt)
Trước khi tiến hành render hàng loạt trên toàn bộ dataset, phải thực hiện kiểm tra chất lượng trực quan và định lượng thủ công trên tối thiểu **10 ca CT đa dạng** (bao gồm đa dạng về thể trạng người bệnh, giới tính, tỷ lệ khung lồng ngực, và biến thể giải phẫu).

**Checklist nghiệm thu QC (bắt buộc đạt 10/10 ca):**
1. **Tính chân thực giải phẫu (Anatomical Realism):** Ảnh DRR thể hiện đầy đủ, rõ nét các mốc giải phẫu tiêu chuẩn của phim PA: xương đòn, vòm hoành hai bên, bóng tim, cột sống ngực, góc sườn hoành và mạng lưới xương sườn.
2. **Tính đúng đắn của hướng ảnh (Orientation Integrity):** Xác nhận bóng tim và vòm hoành trái nằm ở phía bên phải ảnh (chuẩn lâm sàng).
3. **Độ khớp ảnh – mask (Registration Alignment):** Mặt nạ của từng xương sườn khi chồng lớp (overlay) phải khớp chính xác từng pixel với bóng xương cản quang trên ảnh DRR cường độ, không có hiện tượng lệch pixel (offset/misregistration).
4. **Tính toàn vẹn của vùng chồng lấp (Overlap Preservation):** Kiểm tra các giao điểm xương sườn trước/sau; cả hai kênh nhãn tương ứng phải được kích hoạt đầy đủ giá trị $1$.
5. **Thứ tự và danh tính kênh (Channel Index & Side Invariance):** Kênh 0–9 tương ứng chính xác với `R1–R10` (xương sườn bên phải của bệnh nhân $\rightarrow$ nằm bên trái ảnh X-quang), kênh 10–19 tương ứng chính xác với `L1–L10` (xương sườn bên trái của bệnh nhân $\rightarrow$ nằm bên phải ảnh X-quang). Tuyệt đối không có hiện tượng đảo bên (side flip) hay lệch số thứ tự (index shift).
6. **Không có artifacts:** Loại bỏ hoàn toàn các lỗi sọc tia (ray striations), nhiễu moiré, hiện tượng cháy sáng/đen kịt do clip HU sai, hoặc nghịch đảo âm bản.

Kết quả kiểm tra phải được ghi nhận vào manifest quản lý: chỉ các ca có trạng thái `QA=valid` mới được đưa vào tập dữ liệu pretraining. Các ca nghi ngờ hoặc không đạt chuẩn phải đánh dấu `QA=excluded` và loại bỏ.

### 3.5. Quy định về Multi-View DRR
- **Thí nghiệm chuẩn S1:** Chỉ sử dụng góc chiếu PA-like duy nhất mô phỏng tư thế chuẩn của VinDr-RibCXR.
- **Thí nghiệm phụ (Auxiliary Multi-view):** Nếu nhóm muốn khảo sát ảnh hưởng của việc sinh thêm các góc chiếu khác (ví dụ: góc nghiêng AP, góc chéo oblique, góc nhiễu góc chụp $\pm 5^\circ$ mô phỏng xoay tư thế bệnh nhân), thí nghiệm này **BẮT BUỘC PHẢI TÁCH RIÊNG** thành một mã thử nghiệm độc lập (`SEG-S1-MULTIVIEW`), có bảng cấu hình và báo cáo riêng. Toàn bộ các ảnh chiếu của cùng một ca CT trong multi-view vẫn phải tuân thủ nghiêm ngặt quy tắc nằm trọn vẹn trong cùng một partition (train hoặc val), không để rò rỉ ca bệnh.

---

## 4. Cấu hình segmentation đã khóa (Locked Configurations)

| Thành phần | Giá trị | Ghi chú |
|---|---|---|
| Architecture | **U-Net++**, encoder **EfficientNet-B0** | Khởi tạo ImageNet pretrained weights |
| Input | Grayscale → lặp thành 3 kênh; giữ tỷ lệ, resize rồi pad tới **512×512** | Bilinear cho ảnh, zero-padding |
| Normalization | Sửa MONOCHROME1 theo metadata; clip **P1/P99 từng ảnh**, scale `[0,1]` (ảnh hằng → 0); lặp 3 kênh; ImageNet `mean=(.485,.456,.406)`, `std=(.229,.224,.225)` | Áp dụng giống nhau cho cả DRR và real CXR |
| Output | `B×20×512×512`, **20 sigmoid channels** độc lập | **CẤM DÙNG SOFTMAX** |
| Loss | `0.5 × BCEWithLogits + 0.5 × Soft Dice`, `ε=1e-6` | Tính trung bình trên các kênh có ground truth hợp lệ |
| Optimizer | AdamW; `weight_decay=1e-4` | Cố định cho cả hai giai đoạn |
| Real fine-tune S0/S1 | `lr=1e-4`, tối đa **100 epochs** | Learning rate và epochs đồng bộ |
| DRR pretrain S1 | `lr=3e-4`, tối đa **60 epochs** | Chỉ áp dụng ở giai đoạn DRR của S1 |
| Scheduler | ReduceLROnPlateau: `mode=max`, `factor=0.5`, `patience=5`, `min_lr=1e-6` | Giám sát `val_macro_dice` |
| Early stopping | Real fine-tune: patience **20**; DRR pretrain: patience **12** | Giám sát `val_macro_dice` |
| Batch | Micro-batch **1** × gradient accumulation **16** = effective batch **16** | Tối ưu hóa bộ nhớ GPU |
| Precision | CUDA automatic mixed precision (AMP) + gradient scaling | Bật cả S0 và S1 |
| **Seeds** | **1 locked seed (42)** | Áp dụng đồng bộ cho S0 và S1; bỏ các seed 123, 2026 |
| Threshold | Sigmoid **0.50**, cố định trước test | Cố định cho toàn bộ metrics |
| Checkpoint selection | **Best validation macro Dice** | Tuyệt đối không chọn theo holdout test |

**Train augmentations (áp dụng đồng nhất cho real fine-tune S0 và S1):**
Rotation `±5°`, translation `±3%`, scale `0.95–1.05`, brightness/contrast `±10%`; áp dụng biến đổi hình học đồng bộ cho ảnh và masks; image interpolation bilinear, mask nearest-neighbor. **Không flip ngang/dọc**, không augment validation/test.

**Nguyên tắc đối xứng tuyệt đối (Ablation Parity Invariant):**
Real preprocessing, augmentations, loss, optimizer, scheduler, effective batch, seed (42), threshold và checkpoint selection rule **hoàn toàn giống nhau** giữa S0 và S1. Điểm khác biệt duy nhất có chủ đích là bước DRR pretraining của S1. Chi phí huấn luyện (GPU-hours, VRAM, số epoch) của bước pretrain được ghi nhận và báo cáo riêng.

**Khóa quy trình khởi tạo:**
- `SEG-S0`: ImageNet weights $\rightarrow$ Fine-tune trên VinDr-RibCXR (seed 42).
- `SEG-S1`: ImageNet weights $\rightarrow$ DRR Pretrain (seed 42) $\rightarrow$ Best DRR val checkpoint $\rightarrow$ Fine-tune trên VinDr-RibCXR (seed 42).
- **Tuyệt đối không lấy checkpoint S0 để khởi tạo S1.**

---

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
| Rib identification recall | Tỷ lệ xương match đúng bên (R/L) + thứ tự số (1–10) với IoU `≥ 0.50` | Độ chính xác nhận diện giải phẫu |

**Quy tắc tính bắt buộc:**
1. Tính Dice/IoU/Precision/Recall cho **mỗi xương có ground-truth dương tính, được xác nhận hợp lệ**; prediction rỗng $\rightarrow$ Dice/IoU/Recall = `0`. Không coi kênh chưa được gán nhãn là negative.
2. **Macro Dice** = trung bình Dice của các xương hợp lệ **trong từng ảnh**, rồi trung bình đều trên các ảnh test có ground-truth hợp lệ. **S0 và S1 phải dùng cùng tập đối tượng hợp lệ được xác định từ ground truth**. Không tự gán Dice `1` cho hai masks rỗng.
3. Với xương được xác nhận vắng mặt: báo cáo số lần dự đoán dương tính giả **riêng**, không cộng vào macro Dice chính. Với mẫu ground truth dương nhưng prediction rỗng, HD95/ASSD là `undefined` và phải đếm số trường hợp đó.
4. Báo cáo thêm **Dice/IoU từng lớp R1…R10, L1…L10**, `n_images`, `n_valid_ribs`, các trường hợp excluded/undefined. Hoàn nguyên mask về kích thước ảnh gốc trước metric hình học; **không báo cáo mm** khi không có pixel spacing đáng tin.
5. **Rib identification recall:** Ghép cặp **một-một** theo IoU cực đại (yêu cầu IoU $\ge 0.50$), không tái sử dụng prediction. Báo cáo kèm class-agnostic localization recall và số lượng nhầm bên (wrong-side) / nhầm thứ tự xương (wrong-index).
6. **Đánh giá test cuối cùng:** Đánh giá trên 49 ảnh official holdout chỉ được chạy **1 lần duy nhất** sau khi đã chọn xong checkpoint tốt nhất bằng validation macro Dice.

---

## 6. Phân tích S0/S1 và báo cáo (Statistical Analysis & Reporting)

### 6.1. Phương pháp so sánh ghép cặp (Paired Comparison)
- Cả hai mô hình S0 và S1 được đánh giá trên cùng **49 ảnh official holdout test** dưới cùng **seed 42**.
- Mọi chỉ số được ghép cặp trực tiếp trên cùng ảnh test $i$ (hoặc cùng bệnh nhân):
  $$\Delta\text{Metric}_i = \text{Metric}(\text{S1})_i - \text{Metric}(\text{S0})_i$$
- Báo cáo macro Dice, IoU, Precision, Recall, HD95, ASSD và Rib identification recall của từng điều kiện, cùng với chênh lệch trung bình $\Delta\text{Metric}$.
- **Loại bỏ hoàn toàn yêu cầu mean ± SD giữa các seeds:** Do thí nghiệm được rút gọn về 1 seed duy nhất (42), không còn tính toán hay báo cáo độ lệch chuẩn giữa các seeds.

### 6.2. Khoảng tin cậy Paired Bootstrap 2.000 lần (95% Bootstrap CI)
- Thực hiện **paired bootstrap với 2.000 lần resample** (có hoàn lại) ở cấp **patient** (hoặc cấp ảnh khi không có mã bệnh nhân, ghi rõ giới hạn này).
- Trong mỗi lần resample $b \in \{1, \dots, 2000\}$:
  1. Rút mẫu ngẫu nhiên có hoàn lại các đối tượng test với kích thước mẫu bằng kích thước tập test gốc ($N = 49$).
  2. Giữ nguyên cặp dự đoán $(\text{S0}_i, \text{S1}_i)$ trên cùng đối tượng $i$ đã rút.
  3. Tính chênh lệch trung bình trong mẫu bootstrap:
     $$\Delta\text{Dice}^{*(b)} = \frac{1}{N} \sum_{i \in \text{sample}^{(b)}} \left(\text{Dice}(\text{S1})_i - \text{Dice}(\text{S0})_i\right)$$
- **95% Bootstrap CI:** Xác định bằng phương pháp phân vị thực nghiệm (percentile bootstrap), lấy giá trị tại phân vị **2.5%** và **97.5%** của phân phối 2.000 giá trị $\Delta\text{Dice}^*$.
- Tuyệt đối không resample ở cấp pixel hay cấp từng xương sườn đơn lẻ như các quan sát độc lập, vì các pixel và xương sườn trong cùng một ảnh có tương quan không gian mạnh mẽ.

### 6.3. Giới hạn thống kê bắt buộc phải nêu rõ (Statistical Limitations of Single-Seed Evaluation)
Trong mọi báo cáo khoa học và bài báo, nhóm bắt buộc phải giải trình minh bạch giới hạn thống kê của việc sử dụng 1 seed:
1. **Chỉ đo lường Test-set Sampling Variability:** Phép paired bootstrap 2.000 lần chỉ lượng hóa mức độ không chắc chắn do kích thước hữu hạn của tập test ($N=49$ ảnh). Khoảng tin cậy này cho biết hiệu quả vượt trội (nếu có) có ổn định trên quần thể bệnh nhân thử nghiệm hay không.
2. **Không lượng hóa được Optimization / Algorithmic Stochasticity:** Việc huấn luyện trên 1 seed duy nhất (42) không thể đo lường phương sai sinh ra từ quá trình huấn luyện ngẫu nhiên (ngẫu nhiên khi khởi tạo trọng số decoder/head, thứ tự xáo trộn mini-batch, tính không tất định của CUDA AMP/cuDNN, worker scheduling). Do đó, không thể khẳng định mức cải thiện $\Delta\text{Dice}$ có bất biến khi đổi sang seed khác hay không, hoặc liệu S0/S1 có rơi vào cực tiểu cục bộ thuận lợi/bất lợi ngẫu nhiên.
3. **Khuyến nghị mở rộng:** Ghi nhận rõ việc chạy đa seed (ví dụ 3–5 seeds) là hướng nghiên cứu mở rộng cần thiết khi có thêm ngân sách tính toán HPC để kiểm định giả thuyết $H_0: \mathbb{E}[\Delta\text{Dice}] \le 0$ trên phân phối liên runs.

### 6.4. Nội dung báo cáo định tính và định lượng
- Báo cáo chi tiết điểm số từng xương (`R1–R10, L1–L10`).
- Minh họa trực quan các ca tiêu biểu (overlays): ca cải thiện rõ rệt, ca không đổi, và ca dự đoán sai lệch / suy giảm.
- Phân tích lỗi giải phẫu: xương sườn chồng lấp, vùng rìa đỉnh phổi/vòm hoành, nhầm lẫn xương sườn số 1 và xương đòn.
- Báo cáo chi phí điện toán: thời gian huấn luyện (elapsed time), peak VRAM, tổng GPU-hours của S0 so với S1 (bao gồm cả pha DRR pretrain).
- Báo cáo trung thực kết quả ngay cả khi $\Delta\text{Dice} \le 0$. Tuyệt đối không diễn giải việc tăng Dice thuần túy là cải tiến lâm sàng hay khẳng định novelty chỉ vì đã áp dụng DRR.

---

## 7. Run tracking, tên file và lưu trữ

**Quy ước Run ID:** `<TASK>-<CONDITION>-<SEED>-<SEQ>` — ví dụ: `SEG-S0-42-001`, `SEG-S1-42-001`. Mỗi run có ID duy nhất, không ghi đè; các failed runs vẫn phải lưu đầy đủ log và lý do lỗi.

**Bảo tồn lịch sử run S0 đã hoàn thành:**
- Run `SEG-S0-42-001` (seed 42, 100 epochs, best_val_macro_dice `0.4878`) đã hoàn thành và được lưu trữ nguyên vẹn tại `experiments/runs/SEG-S0-42-001/` và `models/checkpoints/SEG-S0-42_best.pt`.
- Toàn bộ metadata, hash cấu hình (`1c0e2259...`), hash split (`e3d5ce8c...`), và SHA-256 của weights được giữ nguyên vẹn làm mốc đối chứng lịch sử và baseline chính thức cho v1.1.

**Dữ liệu tự động lưu mỗi run:**
`run_id`, UTC timestamps, status, Git commit SHA, resolved config + SHA-256, dataset/split/DRR manifest hashes, seed (42), source weights/revision, software versions, GPU/VRAM telemetry, training steps/epochs, effective batch, optimizer/scheduler/loss, loss curves, validation metrics, best epoch, checkpoint SHA-256, elapsed time, lỗi và HF revision sau xuất bản. Tuyệt đối không ghi patient identifiers vào metadata công khai.

| Nơi lưu | Nội dung |
|---|---|
| **GitHub** | `src/`, `scripts/`, `configs/`, `tests/`, `docs/`; số liệu tổng hợp không nhạy cảm |
| **Local/Lab / HPC `/datastore/` (Git ignored)** | CT/CXR gốc, DRR, manifests hạn chế, all runs, intermediate checkpoints, predictions |
| **HF `ribmap-x-team/rib-seg-no-drr`** | Best/approved S0 weights (seed 42) + config + model card + provenance |
| **HF `ribmap-x-team/rib-seg-drr-ft`** | Best/approved S1 weights (seed 42) + config + model card + provenance |

- Chỉ upload checkpoint đã qua review quyền dữ liệu, model license, config/metrics và hash. **Không upload raw data, mọi epoch, cache hoặc token.**
- Mỗi model release ghi **HF full commit SHA**; ứng dụng và báo cáo pin đúng `repo_id + revision + filename`.
- Không dùng checkpoint làm bằng chứng khoa học nếu thiếu code commit, config, split/manifest hash hoặc metric validation.

---

## 8. Quy trình bắt buộc và kiểm soát thay đổi

### Quy trình thực hiện tổng thể:
$$\begin{aligned}
\text{Data/DUA review} &\longrightarrow \text{label QC} \longrightarrow \text{freeze splits} \\
&\longrightarrow \text{DRR calibration \& QC (}\ge \text{10 CT)} \longrightarrow \text{smoke test} \longrightarrow \text{freeze configs} \\
&\longrightarrow \text{SEG-S0 (seed 42 - DONE)} \longrightarrow \text{SEG-S1 (seed 42: pretrain } \rightarrow \text{fine-tune)} \\
&\longrightarrow \text{validation checkpoint selection} \longrightarrow \text{one final holdout test evaluation} \\
&\longrightarrow \text{paired statistics (2,000 bootstrap CI)} \longrightarrow \text{review} \longrightarrow \text{HF release} \longrightarrow \text{app integration}
\end{aligned}$$

- Mọi thay đổi split, label mapping, primary metric, tiền xử lý hoặc kiến trúc phải thông qua PR và tăng **protocol version** trước khi chạy lại; giữ lịch sử thay đổi minh bạch.
- Coding agents chỉ triển khai giao thức đã khóa; **không tự đổi tham số, test split, metrics, checkpoint rule, quyền dữ liệu, repo visibility** hoặc tự công bố kết quả.
- **Tiêu chuẩn hoàn thành run:** Có bản ghi đầy đủ (`run_metadata.json`), checkpoint xác minh mã băm SHA-256, metrics validation, file log và lệnh tái lập môi trường.
- **Tiêu chuẩn hoàn thành nghiên cứu S0/S1:** Cặp run S0 (seed 42) và S1 (seed 42) hoàn tất trên cùng split, bảng điểm trên test thật (49 ảnh), khoảng tin cậy 95% paired bootstrap (2.000 lần), phân tích lỗi, và model revisions có thể truy xuất.

---

## References

1. [VinDr-RibCXR (MIDL 2021)](https://2021.midl.io/papers/a5) — baseline và bộ nhãn từng xương.
2. [RibSeg v2 (IEEE TMI)](https://doi.org/10.1109/TMI.2023.3313627) — CT và nhãn giải phẫu.
3. [Metrics Reloaded (Nature Methods, 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11182665/) — nguyên tắc lựa chọn metric.
4. [CLAIM 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11304031/) — chuẩn báo cáo nghiên cứu AI ảnh y khoa.
5. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) — giới hạn tính tái lập.

## FRAC-01 v1 — Phụ lục kiểm kê và quyết định khả thi (15/12/2026)

Phụ lục ghi nhận kết quả kiểm kê. Giao thức SEG-S0/S1 giữ nguyên phiên bản 1.1.
Đã khóa dữ liệu v1 theo ID ảnh. Nhóm chưa duyệt mở huấn luyện DET-F0/F1.

### Quy tắc nhãn và chia tập

- Chỉ nhận lớp `Rib fracture`. Tọa độ xyxy trên ảnh 384 × 384 phải hữu hạn,
  đúng thứ tự và nằm trong ảnh. Giữ CSV gốc để phát hiện lỗi bị che khi cắt tọa độ.
  **Giới hạn độ phân giải & tỷ lệ khung hình:** bộ Kaggle `384 × 384` đã ép vuông
  ảnh X-quang ngực dọc (méo tỷ lệ khung hình) và giảm độ phân giải ~6–8 lần so với
  DICOM gốc (~2.000–3.000 px), có nguy cơ làm mờ/mất tín hiệu tổn thương mảnh như
  gãy xương sườn. Do đó `384 × 384` hiện **chỉ dùng cho bước kiểm kê và QA v1**;
  nếu nhóm phê duyệt mở `DET-F0/F1`, cần quyết định rõ việc sử dụng DICOM gốc từ
  PhysioNet kèm tiền xử lý giữ nguyên tỷ lệ khung hình (aspect-preserving resize +
  padding ở độ phân giải `512 × 512` hoặc cao hơn, tương đồng S0/S1) thay vì huấn
  luyện trực tiếp trên PNG `384 × 384` ép vuông.
- Ghép BBox của các bác sĩ khác nhau trên cùng ảnh nếu IoU ≥ 0,5.
  Một cụm được tính là có hỗ trợ từ nhiều bác sĩ khi có ít nhất hai người,
  mọi cặp đạt ngưỡng, không lặp bác sĩ và ảnh không có phiếu No finding mâu thuẫn.
  Cụm một người, chuỗi bắc cầu và bất đồng cần đọc lại. Không coi vùng chưa
  xác minh là nền. Giữ từng BBox đồng thuận của test chính thức độc lập.
- Tách No finding đồng thuận khỏi ảnh có bệnh khác. Nhóm thứ hai chỉ là
  ứng viên âm tính. Loại nhãn thiếu, lỗi và bất đồng khỏi tập âm tính.
- Dùng split FRAC-01 v1 seed 42 trong [bàn giao](frac_task1_handoff.md).
  Giữ nguyên 3.000 ảnh test chính thức ngoài mọi tập nội bộ. Không dùng test
  để điều chỉnh ngưỡng. Bất kỳ thay đổi thành viên nào cần tạo phiên bản mới.
  F0 và F1 phải dùng cùng tập ảnh thật nếu được duyệt.
- CT dùng phân vùng RibFrac chính thức. ID ổ gãy dương với mã loại -1 vẫn là
  ổ gãy. Không suy ra tính nhìn thấy trên DRR chỉ từ phép chiếu hình học.

### Quyết định triển khai

| Nhánh | Quyết định hiện tại | Điều kiện xem xét lại |
|---|---|---|
| FRAC-02 | Có thể phát triển và kiểm thử phép chiếu | Xác thực hash volume và camera S1 trước khi phát hành nhãn chiếu. Đánh giá khả năng nhìn thấy từng tổn thương. |
| DET-F0 | Chưa mở training. Dữ liệu chỉ hỗ trợ đề xuất thử nghiệm thăm dò | Rà soát nhãn và trùng ảnh, xác minh quyền dùng, thống nhất mục tiêu đánh giá và phê duyệt giao thức. |
| DET-F1 | Chưa mở training | Đạt điều kiện F0 và có nhãn DRR qua QA độc lập với tập đánh giá. |
| FRAC-04 | Cho phép thử thuật toán liên kết và cơ chế trả về chưa xác định | Chỉ báo cáo độ chính xác số sườn khi có nhãn bên và số sườn do chuyên gia xác nhận. |

Sau khi lọc, 88 ảnh dương tính nội bộ có 36 ảnh chứa ít nhất một cụm đạt
tiêu chí nhiều bác sĩ. Validation và test nội bộ mỗi tập chỉ có 6 ảnh loại này.
Chưa có căn cứ để khóa ngưỡng số ca tối thiểu hay kết luận hiệu năng lâm sàng.
