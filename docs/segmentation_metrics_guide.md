# Tổng hợp Độ đo Đánh giá Phân đoạn & Định danh Xương sườn (RibMap-X Protocol v1.1)

Tài liệu này tổng hợp toàn bộ độ đo được sử dụng cho bài toán phân đoạn 20 kênh xương sườn (`R1..R10, L1..L10`) trên ảnh X-quang ngực (`VinDr-RibCXR`), theo `docs/RibMap-X_experiment_protocol.md` v1.1 và `src/ribmapx/evaluation/metrics.py`.

---

## 1. Quy tắc tiền xử lý & kênh hợp lệ trước khi tính độ đo
- **Activation & Ngưỡng (Threshold):** Sigmoid độc lập trên từng kênh (không dùng Softmax/Argmax vì các xương sườn có thể chồng lấn trong ảnh 2D), nhị phân hóa tại ngưỡng cố định **`0.50`**.
- **Kênh hợp lệ (Valid Channels):** Chỉ tính trên các xương có nhãn ground-truth hợp lệ (`valid_channels == True`); các kênh chưa xác minh/thiếu nhãn được loại trừ, không coi là âm tính.

---

## 2. Độ đo chính (Primary Metric)
- **Macro Dice:**
  - Tính **Dice** cho từng xương ground-truth hợp lệ trong mỗi ảnh:
    $$\text{Dice} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$
  - Lấy **trung bình trên các xương hợp lệ của từng ảnh** để ra `image_macro_dice`, sau đó lấy **trung bình đều trên toàn bộ số ảnh** (`dataset_macro_dice`).
  - Dùng để chọn checkpoint tốt nhất (`best_val_macro_dice`) và làm tiêu chí chính so sánh `SEG-S0` vs `SEG-S1`.

---

## 3. Độ đo phụ (Secondary Metrics)
| Độ đo | Ý nghĩa | Cách tính tóm tắt |
|---|---|---|
| **Macro IoU (Jaccard)** | Độ chồng lấn vùng phân đoạn | $\frac{TP}{TP + FP + FN}$, trung bình theo cùng quy tắc Macro Dice |
| **Precision** | Độ chính xác dự đoán dương tính | $\frac{TP}{TP + FP}$ |
| **Recall** | Độ phủ ground-truth | $\frac{TP}{TP + FN}$ |
| **HD95 (px)** | Sai số biên cực đại (bỏ 5% nhiễu) | Bách phân vị thứ 95 của khoảng cách bề mặt đối xứng (càng nhỏ càng tốt) |
| **ASSD (px)** | Sai số biên trung bình | Khoảng cách bề mặt đối xứng trung bình giữa biên dự đoán và GT (càng nhỏ càng tốt) |
| **Rib Identification Recall** | Tỷ lệ nhận diện đúng danh tính xương (`R1..R10, L1..L10`) | Tỷ lệ xương GT hợp lệ được gán đúng nhãn giải phẫu (IoU $\ge 0.50$ trên đúng kênh) |

---

## 4. Độ đo so sánh Ablation (`SEG-S0` vs `SEG-S1`)
- **$\Delta\text{Dice}$:** $\Delta\text{Dice} = \text{Dice}(\text{S1}) - \text{Dice}(\text{S0})$ trên cùng 49 ảnh official holdout.
- **Paired Bootstrap 95% CI:** Thực hiện **2.000 lần** lấy mẫu lặp có ghép cặp (cấp patient nếu có `patient_id`, hoặc cấp ảnh) để tính khoảng tin cậy 95% và $p$-value hai phía.
- **Kết quả thực tế (seed 42, 49 holdout):**
  - `SEG-S0`: Macro Dice `0.4871`, Rib ID Recall `0.1776`
  - `SEG-S1`: Macro Dice `0.6797`, Rib ID Recall `0.6071`
  - **$\Delta\text{Dice} = +0.1926$** (95% CI: `[+0.1650, +0.2186]`, $p = 0.0000$).
  - *Lưu ý:* Chỉ chạy 1 seed (`42`) theo Protocol v1.1, không tính `mean ± SD` giữa các seeds.
