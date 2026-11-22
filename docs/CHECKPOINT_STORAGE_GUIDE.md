# RibMap-X — Model Checkpoints & Storage Policy

Tài liệu hướng dẫn quản lý, lưu trữ và tải các file trọng số (model weights/checkpoints) cho các thành viên trong nhóm nghiên cứu RibMap-X.

---

## 1. Quy định bất biến (Non-Negotiable Policy)

> [!WARNING]
> **TUYỆT ĐỐI KHÔNG COMMIT FILE CHECKPOINT (`.pt`, `.pth`, `.ckpt`, `.safetensors`) LÊN GITHUB.**
> 
> * Mỗi file checkpoint nặng từ **70MB - 80MB**. Nếu commit trực tiếp vào Git history, repository sẽ nhanh chóng phình lên hàng GB, gây nghẽn mạng và vi phạm quy định nghiên cứu của đề tài ([AGENTS.md](../AGENTS.md)).
> * Mọi file trong thư mục `models/` và `experiments/runs/` đều đã được đưa vào `.gitignore`.

---

## 2. Nơi lưu trữ và Cách tải Checkpoints cho Members

Các thành viên có thể lấy trọng số mô hình đã huấn luyện theo 3 kênh dưới đây:

### Kênh 1: GitHub Releases (Khuyên dùng khi làm việc trên máy cá nhân)
Mỗi checkpoint hoàn thành sẽ được gắn vào mục **Releases** của GitHub repo (không tốn dung lượng clone code).
* **Cách tải qua giao diện:**
  1. Truy cập vào GitHub repo $\rightarrow$ Chọn mục **Releases** ở thanh bên phải.
  2. Chọn bản phát hành tương ứng (ví dụ: `v0.1-seg-s0-baseline`).
  3. Bấm tải file `SEG-S0-42_best.pt` và lưu vào thư mục `models/checkpoints/` trên máy bạn.
* **Cách tải bằng lệnh GitHub CLI:**
  ```bash
  gh release download v0.1-seg-s0-baseline -p "SEG-S0-42_best.pt" -D models/checkpoints/
  ```

### Kênh 2: Trực tiếp trên Server HPC UIT (Không cần tải qua mạng)
Nếu bạn đang làm việc trực tiếp trên server HPC của trường:
* Trọng số đã có sẵn tại thư mục shared:
  ```bash
  /datastore/khanhnd/vixray/ribmap-x/models/checkpoints/SEG-S0-42_best.pt
  ```
* Bạn có thể link trực tiếp hoặc copy sang thư mục làm việc của bạn:
  ```bash
  mkdir -p models/checkpoints
  cp /datastore/khanhnd/vixray/ribmap-x/models/checkpoints/SEG-S0-42_best.pt models/checkpoints/
  ```

### Kênh 3: Google Drive chung của Nhóm
* Toàn bộ checkpoint được sao lưu dự phòng trên Google Drive của nhóm tại thư mục `RibMap-X_Artifacts/Checkpoints/`.
* Sử dụng `gdown` để tải nhanh về máy:
  ```bash
  # Cài gdown nếu chưa có: pip install gdown
  # gdown <FILE_ID> -O models/checkpoints/SEG-S0-42_best.pt
  ```

---

## 3. Bảng tra cứu Checksums (SHA-256)

Trước khi chạy đánh giá (`evaluate_s0.py`) hoặc sử dụng checkpoint, hãy kiểm tra mã băm SHA-256 để đảm bảo file tải về không bị lỗi đường truyền:

| Model | Seed | File Name | Dung lượng | SHA-256 Checksum |
|---|:---:|---|:---:|---|
| **SEG-S0** | 42 | `SEG-S0-42_best.pt` | ~76.2 MB | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` |
| **SEG-S0** | 42 | `last.pt` | ~76.2 MB | `4efd272b14ab7d14d45fe4e408aa3f787890e89d96f0e3d807f25184a3ad05fd` |

* **Lệnh kiểm tra trên Linux/macOS:**
  ```bash
  sha256sum models/checkpoints/SEG-S0-42_best.pt
  ```
* **Lệnh kiểm tra trên Windows (PowerShell):**
  ```powershell
  Get-FileHash models\checkpoints\SEG-S0-42_best.pt -Algorithm SHA256
  ```
