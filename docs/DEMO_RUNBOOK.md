# RibMap-X v1.0.0 — Kịch bản Trình diễn cho Giảng viên (Demo Runbook)

**Thời lượng gợi ý:** `10–12 phút` · **Đối tượng:** Giảng viên đánh giá đồ án SE374  
**Nguyên tắc:** Chỉ sử dụng ảnh công khai CC0 (`chest-pa.png`) hoặc dữ liệu nghiên cứu đã được phép & khử định danh. **Không mở 49 ảnh holdout VinDr-RibCXR hoặc 188 ảnh test X-Raydar** như dữ liệu tinh chỉnh; nhấn mạnh ứng dụng là **nguyên mẫu nghiên cứu, không phải công cụ chẩn đoán lâm sàng**.

---

## 1. Checklist chuẩn bị trước giờ trình diễn (T-15 phút)

1. Trên máy có Python 3.12 và quyền đọc model, chuẩn bị cả hai cặp trước buổi demo. Chọn cùng thiết bị khi cài và khi chạy lại.
   ```powershell
   .\scripts\run_app.ps1 -PrepareOnly -Device auto -SegModel SEG-S1 -DetModel F1-PROJECTED
   .\scripts\run_app.ps1 -PrepareOnly -Device auto -SegModel SEG-S0 -DetModel F0 -ScoreMode val_fp_0.5
   ```
2. Kiểm tra đường dẫn CC0 in ra ở bước chuẩn bị. Trong checkout là `data/viewer/chest-pa.png`. Gói chỉ có mã dùng `~/.cache/ribmapx/chest-pa.png`. Giữ nguyên nội dung gói đã kiểm.
3. Nếu dùng hai gói đầy đủ thay cho cache Hub, chạy lệnh trong đúng gói cho từng cặp và chuẩn bị venv bên ngoài. Thử lại với `-Offline` trước khi đến lớp. Khi GPU không dùng được, chuẩn bị riêng cả venv CPU.
4. Đóng các tab không cần thiết, đặt độ phân giải trình duyệt `1440×900` hoặc `1920×1080`, bật sẵn 2 file demo dự phòng:
   - 1 file ảnh lỗi giả (`corrupt.png` chỉ chứa text `broken`) để trình diễn bắt lỗi.
   - 1 file DICOM tổng hợp không chứa thông tin bệnh nhân (nếu muốn demo Window/Level + thước đo mm).
5. **Kịch bản dự phòng mất mạng:** Thêm cờ `-Offline` (PowerShell) hoặc `--offline` (Bash/CLI) — mọi model đã cache vẫn được xác minh SHA-256 cục bộ trước khi nạp.

---

## 2. Luồng trình diễn chi tiết (10–12 phút)

### Phần A — Kiến trúc tối giản, bảo mật & khởi động tự động (`2 phút`)
- Chạy một lệnh khởi động cho **`SEG-S1` + `F1-PROJECTED`**:
  ```powershell
  .\scripts\run_app.ps1 -Device auto -Offline -SegModel SEG-S1 -DetModel F1-PROJECTED -OpenBrowser
  ```
- Chỉ ra trên terminal:
  - Python/PyTorch/CUDA được tự động kiểm tra.
  - Kiểm tra tên, SHA-256 và nguồn của hai model. Với gói đầy đủ, cả hai đến từ gói.
  - Server chỉ lắng nghe loopback `127.0.0.1:8765`, không ghi file bệnh nhân ra ổ đĩa.
- Mở nhanh `http://127.0.0.1:8765/api/health` → `{"status":"ok","version":"1.0.0","segmentation_ready":true,"detection_ready":true,...}`.

### Phần B — Màn hình khởi động sạch & nạp tập nhiều ảnh (`2 phút`)
- Trình duyệt mở **màn hình khởi động sạch chuẩn release** (không tự nạp ảnh mẫu hay khung minh họa), hiển thị trạng thái thực tế của máy chủ (`v1.0.0`, phân đoạn, detector, thiết bị CPU/GPU, xử lý RAM cục bộ).
- Bấm **Mở cả thư mục** hoặc kéo thả nhiều tệp X-quang vào cửa sổ để mở **bảng Tập phim** bên trái (hoặc chuyển sang thanh ngang bên dưới).
- Bấm **Phân tích tất cả** để chạy tuần tự toàn bộ tập (tránh xung đột GPU/RAM), chuyển qua lại tức thì bằng `PageUp / PageDown` hoặc click thẻ, lọc `Nghi gãy` / `Chờ` / `Lỗi`, và thử nút **ẩn tên tệp cục bộ**.
- Chỉ ra **quy ước giải phẫu chuẩn PA**: `R1–R10` (bên phải bệnh nhân = bên trái ảnh), `L1–L10` (bên trái bệnh nhân = bên phải ảnh).
- Mở **Chọn lớp xương**: bật/tắt từng xương hoặc cả bên `R`/`L`, rê chuột lên `R6` và `R7` để chứng minh **20 kênh sigmoid độc lập, bảo toàn vùng chồng lấp giải phẫu (không dùng Softmax/Argmax)**.
- Chuyển chế độ `1` (**Ảnh gốc**) / `2` (**Lớp phủ**) / `3` (**So sánh** kéo vạch).

### Phần C — Suy luận thực tế End-to-End bằng một Inference Entrypoint duy nhất (`2.5 phút`)
- Mở tệp X-quang cần trình diễn bằng **+ Mở phim (`O`)** (mọi lượt tải đều đi qua `POST /api/analyze` thực tế; endpoint `/api/sample` đã bị gỡ khỏi bản release).
- Chỉ ra thanh thông tin góc trái: `S1 · F1 · GPU/CPU · <thời gian thực tế>`, `20/20` kênh xương sườn được phân đoạn.
- Nhấn nút **Thông tin phiên đọc** (cạnh logo) để show: `SEG-S1` (`run_id`, `SHA-256`), `F1-PROJECTED` (`SHA-256`), thiết bị chạy.
- Với cấu hình mặc định, lượt tải lên này cho 0 box. Để minh họa thao tác với một dự đoán, chuyển cả cặp model lẫn chế độ ngưỡng và mở cổng `8766`.
  ```powershell
  .\scripts\run_app.ps1 -Port 8766 -SegModel SEG-S0 -DetModel F0 -ScoreMode val_fp_0.5 -Offline
  ```
  Mở `chest-pa.png`. S0/F0 ở ngưỡng `0,40163` dự đoán một vùng liên kết với **L5**, điểm phát hiện khoảng `0,5665`. Ảnh mẫu thiếu nhãn đối chứng. Chỉ trình bày cách khôi phục tọa độ, gán sườn, duyệt và xuất kết quả.
- Giải thích **cơ chế Abstention (`Chưa xác định`)**: khi 2 xương chồng lấp (`ambiguous_overlap`), biên điểm quá sát (`margin < 0.08`), hoặc thiếu mask (`no_rib_masks`), hệ thống **từ chối đoán mò** (`rib_id = null`) và nêu lý do tiếng Việt.

### Phần D — Zoom/Pan, Độ tương phản, Đo đạc & Tính nhất quán tọa độ (`2 phút`)
- Phóng to (`+` / cuộn chuột) tới `250–300%`, kéo pan → bấm **Khoanh vùng (`B`)** vẽ 1 khung thủ công `T`, dịch chuyển 1 px bằng phím mũi tên, nhấn `Ctrl+Z` / `Ctrl+Y` (lịch sử 100 bước).
- Mở **Điều chỉnh** → tăng **Tương phản / Độ sáng / Đảo màu** (hoặc kéo chuột phải chỉnh **Window/Level** trên DICOM). Nhấn mạnh: **thay đổi hiển thị chỉ áp dụng cho lớp xem 8-bit, tuyệt đối không làm biến đổi mask gốc, tọa độ box hay tensor đầu vào model**.
- Bấm `F` (toàn khung) và thu hẹp cửa sổ → giao diện co giãn mượt mà, không tràn ngang.

### Phần E — Báo cáo nháp & Xuất dữ liệu chuẩn nghiên cứu (`1.5 phút`)
- Nhấn `R` mở **Báo cáo nháp** → nhập ghi chú ngắn → bấm **In / PDF** để xem bản in có đóng dấu **`DRAFT — NOT FOR CLINICAL USE`**.
- Mở **Xuất kết quả**:
  - **Ảnh có chú thích PNG** (chỉ vẽ lớp đang bật, bỏ khung đã bác bỏ).
  - **Ảnh phân đoạn PNG** (tổng hợp 20 kênh).
  - **Mask nhị phân PNG** riêng của xương đang chọn (`0/255`, không chữ/watermark).
  - Với L5, so sánh mask nhị phân hiển thị và **Mask dùng để liên kết**. Mask thứ hai nội suy xác suất về lưới gốc trước khi lấy ngưỡng.
  - **JSON** giữ liên kết gốc, quy tắc tạo mask và kết quả duyệt. Kiểm tra ghi chú, chữ in trên ảnh và nội dung bản in trước khi chia sẻ.

### Phần F — Kiểm thử bất thường & Kết nối nghiên cứu (`1 phút`)
- Thả file lỗi `corrupt.png` → ứng dụng hiển thị toast lỗi tiếng Việt thân thiện (`422`), **phim đang đọc và lịch sử chỉnh sửa được giữ nguyên**.
- Chỉ nhanh kết quả **CI và gói ứng viên**:
  - `scripts/audit_repo_privacy.py` kiểm tra tệp do Git quản lý theo quy tắc đã khai báo.
  - Xem manifest và checksum của đúng bản ZIP do CI tạo.
  - `Dockerfile` multi-stage chạy non-root với `/api/health`.

---

## 3. Hỏi đáp nhanh với Giảng viên (Cheat-sheet)

| Câu hỏi thường gặp | Trả lời ngắn gọn & chính xác |
|---|---|
| **DRR pretraining có cải thiện thật sự không?** | **Có trên phân đoạn xương sườn** (49 holdout VinDr-RibCXR, seed 42): `SEG-S1` đạt Macro Dice **`0.6797`** vs `SEG-S0` **`0.4871`** (`+0.1926`, 95% CI `[+0.1650, +0.2186]`, 0/2.000 lượt bootstrap có Δ ≤ 0, Rib ID Recall `+0.4296`). **Lưu ý giới hạn 1 seed** và bootstrap cấp ảnh. |
| **Tại sao không dùng Softmax cho 20 xương sườn?** | Vì trên phim X-quang 2D, xương trước và sau chồng lấp giải phẫu. Softmax tạo cạnh tranh giả; `20` kênh sigmoid độc lập giữ nguyên vùng giao nhau. |
| **Nhánh phát hiện gãy đã sẵn sàng lâm sàng chưa?** | **Chưa.** Job 482608 có 188 ảnh và 23 box. Theo thứ tự TP/FP/FN ở 0,50, F0 có 0/46/23 và F1 có 0/0/23. Ở ngưỡng khóa trên validation, F0 có 0/83/23 (0,40163) và F1 có 1/12/22 (0,20162). Box khớp duy nhất bị từ chối gán số do chồng lấp. Chưa có số sườn tham chiếu trên ảnh thật. |
| **Ứng dụng có lưu ảnh bệnh nhân hay chạy lại huấn luyện không?** | **Không.** Mọi xử lý nằm trong RAM, không lưu file upload, không cần CT/dataset/script huấn luyện; kết quả nghiên cứu và app dùng chung duy nhất `RibMapXPipeline`. |
| **Nếu không có GPU thì sao?** | Dùng `-Device cpu` với venv CPU đã chuẩn bị. Khi chọn CUDA mà phép thử thiết bị hoặc NMS lỗi, trình khởi chạy dừng và báo lỗi. |
