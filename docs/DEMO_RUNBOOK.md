# RibMap-X v1.0.0 — Kịch bản Trình diễn cho Giảng viên (Demo Runbook)

**Thời lượng gợi ý:** `10–12 phút` · **Đối tượng:** Giảng viên đánh giá đồ án SE374  
**Nguyên tắc:** Chỉ sử dụng ảnh công khai CC0 (`chest-pa.png`) hoặc dữ liệu nghiên cứu đã được phép & khử định danh. **Không mở 49 ảnh holdout VinDr-RibCXR hoặc 188 ảnh test X-Raydar** như dữ liệu tinh chỉnh; nhấn mạnh ứng dụng là **nguyên mẫu nghiên cứu, không phải công cụ chẩn đoán lâm sàng**.

---

## 1. Checklist chuẩn bị trước giờ trình diễn (T-15 phút)

1. Kiểm tra nguồn mạng/token hoặc sẵn sàng chế độ `--offline` (đã cache 4 model HF).
2. Xác nhận GPU (nếu demo trên máy có RTX 5060) hoặc dùng `--device cpu`:
   ```powershell
   .\.venv-runtime\Scripts\python.exe scripts\bootstrap_app.py --check-env
   ```
3. Đảm bảo đã tải phim mẫu công khai CC0 (`data/viewer/chest-pa.png`):
   ```powershell
   .\scripts\run_app.ps1 -PrepareOnly -Device auto
   ```
4. Đóng các tab không cần thiết, đặt độ phân giải trình duyệt `1440×900` hoặc `1920×1080`, bật sẵn 2 file demo dự phòng:
   - 1 file ảnh lỗi giả (`corrupt.png` chỉ chứa text `broken`) để trình diễn bắt lỗi.
   - 1 file DICOM tổng hợp không chứa thông tin bệnh nhân (nếu muốn demo Window/Level + thước đo mm).
5. **Kịch bản dự phòng mất mạng:** Thêm cờ `-Offline` (PowerShell) hoặc `--offline` (Bash/CLI) — mọi model đã cache vẫn được xác minh SHA-256 cục bộ trước khi nạp.

---

## 2. Luồng trình diễn chi tiết (10–12 phút)

### Phần A — Kiến trúc tối giản, bảo mật & khởi động tự động (`2 phút`)
- Chạy một lệnh khởi động thống nhất (mặc định **`SEG-S1` + `F1-PROJECTED`**, tự chọn CUDA nếu có):
  ```powershell
  .\scripts\run_app.ps1 -Device auto -OpenBrowser
  ```
- Chỉ ra trên terminal:
  - Python/PyTorch/CUDA được tự động kiểm tra.
  - Cả hai checkpoint được **tải từ pinned HF revision và xác minh SHA-256** (`fail-closed`) **1 lần duy nhất lúc khởi động**.
  - Server chỉ lắng nghe loopback `127.0.0.1:8765`, không ghi file bệnh nhân ra ổ đĩa.
- Mở nhanh `http://127.0.0.1:8765/api/health` → `{"status":"ok","version":"1.0.0","segmentation_ready":true,"detection_ready":true,...}`.

### Phần B — Phim mẫu CC0, Tour tương tác & Bản đồ 20 xương sườn (`2 phút`)
- Trang chủ tự nạp phim mẫu CC0 với 2 khung **minh họa (`M01`, `M02`)** (tách biệt rõ khỏi kết quả AI).
- Bấm **Trình diễn** để tua nhanh tính năng; nhấn **Esc** để dừng.
- Chỉ ra **quy ước giải phẫu chuẩn PA**: `R1–R10` (bên phải bệnh nhân = bên trái ảnh), `L1–L10` (bên trái bệnh nhân = bên phải ảnh).
- Mở **Chọn lớp xương**: bật/tắt từng xương hoặc cả bên `R`/`L`, rê chuột lên `R6` và `R7` để chứng minh **20 kênh sigmoid độc lập, bảo toàn vùng chồng lấp giải phẫu (không dùng Softmax/Argmax)**.
- Chuyển chế độ `1` (**Ảnh gốc**) / `2` (**Lớp phủ**) / `3` (**So sánh** kéo vạch).

### Phần C — Suy luận thực tế End-to-End bằng một Inference Entrypoint duy nhất (`2.5 phút`)
- Mở lại đúng tệp `data/viewer/chest-pa.png` bằng nút **+ Mở phim** (đi qua `POST /api/analyze` thực tế — **không** trả 2 khung minh họa!).
- Chỉ ra thanh thông tin góc trái: `S1 · F1 · GPU/CPU · <thời gian thực tế>`, `20/20` kênh xương sườn được phân đoạn.
- Nhấn nút **Thông tin phiên đọc** (cạnh logo) để show: `SEG-S1` (`run_id`, `SHA-256`), `F1-PROJECTED` (`SHA-256`), thiết bị chạy.
- *(Khuyến nghị trình diễn thêm đường **dương tính AI thật**)*: Khởi chạy cửa sổ thứ 2 trên cổng `8766` với:
  ```powershell
  .\scripts\run_app.ps1 -Port 8766 -SegModel SEG-S0 -DetModel F0 -ScoreMode val_fp_0.5 -NoFetchSample
  ```
  Mở `chest-pa.png` → hệ thống trả `1` vùng AI thật **`L5`** (`score = 0.5665`), chứng minh đầy đủ luồng **Detector (`2048px`) → Native restoration → FRAC-04 Anatomical Association → UI Review (`Xác nhận`/`Bác bỏ`, phím `A`/`X`)**.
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
  - **JSON** (giữ nguyên mảng `associations` của FRAC-04, `masks`, `reviews`, `visible_ribs`, **không chứa header DICOM/thông tin định danh bệnh nhân**).

### Phần F — Kiểm thử bất thường & Kết nối nghiên cứu (`1 phút`)
- Thả file lỗi `corrupt.png` → ứng dụng hiển thị toast lỗi tiếng Việt thân thiện (`422`), **phim đang đọc và lịch sử chỉnh sửa được giữ nguyên**.
- Chỉ nhanh kết quả **CI/CD & Kiểm thử tự động**:
  - `scripts/audit_repo_privacy.py` (`0` ảnh y khoa, `0` checkpoint, `0` secret trên GitHub).
  - Gói triển khai tối giản `build_release_bundle.py` (~`465 KB` code/config, không chứa dataset/CT/DRR/training scripts).
  - `Dockerfile` multi-stage chạy non-root với `/api/health`.

---

## 3. Hỏi đáp nhanh với Giảng viên (Cheat-sheet)

| Câu hỏi thường gặp | Trả lời ngắn gọn & chính xác |
|---|---|
| **DRR pretraining có cải thiện thật sự không?** | **Có trên phân đoạn xương sườn** (49 holdout VinDr-RibCXR, seed 42): `SEG-S1` đạt Macro Dice **`0.6797`** vs `SEG-S0` **`0.4871`** (`+0.1926`, 95% CI `[+0.1650, +0.2186]`, `p < 0.0005`, Rib ID Recall `+0.4296`). **Lưu ý giới hạn 1 seed** và bootstrap cấp ảnh. |
| **Tại sao không dùng Softmax cho 20 xương sườn?** | Vì trên phim X-quang 2D, xương trước và sau chồng lấp giải phẫu. Softmax tạo cạnh tranh giả; `20` kênh sigmoid độc lập giữ nguyên vùng giao nhau. |
| **Nhánh phát hiện gãy đã sẵn sàng lâm sàng chưa?** | **Chưa.** Trên 188 ảnh test X-Raydar (`23` box, Job `482608`), AP/FROC còn rất thấp (`F1`: `FROC 0.04969`, `TP=1/FP=12`; `F0`: `FROC 0.00000`, `TP=0/FP=46`). Đây là nhánh nghiên cứu thăm dò; không phát hiện box **không** loại trừ gãy xương. |
| **Ứng dụng có lưu ảnh bệnh nhân hay chạy lại huấn luyện không?** | **Không.** Mọi xử lý nằm trong RAM, không lưu file upload, không cần CT/dataset/script huấn luyện; kết quả nghiên cứu và app dùng chung duy nhất `RibMapXPipeline`. |
| **Nếu không có GPU thì sao?** | Tự động chuyển sang CPU qua `--device auto`; khi có NVIDIA GPU (như RTX 5060 `cu128`), tốc độ tăng tốc đáng kể (chi tiết trong `docs/DEPLOYMENT_GUIDE.md`). |
