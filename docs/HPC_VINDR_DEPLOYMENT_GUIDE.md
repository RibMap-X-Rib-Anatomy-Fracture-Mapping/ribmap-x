# Hướng dẫn Triển khai & Huấn luyện SEG-S0 trong thư mục `vixray` trên HPC-UIT

Tài liệu này hướng dẫn chi tiết quy trình thiết lập môi trường, lấy dữ liệu **VinDr-RibCXR** từ Google Drive và thực thi huấn luyện mô hình **RibMap-X SEG-S0** trên hệ thống tính toán hiệu năng cao **HPC – UIT** khi sử dụng chung thư mục không gian làm việc `vixray` trên `/datastore/`.

---

## 1. Cấu trúc thư mục trong không gian `vixray`

Khi dùng chung tài khoản và clone repo về trong thư mục `vixray` đã có sẵn, toàn bộ đường dẫn trong các script đã được thiết kế theo cơ chế **tự động nhận diện tương đối (Dynamic Auto-Detection)**:

```text
/datastore/<user>/vixray/                     <-- Thư mục vixray có sẵn
│
├── envs/                                     <-- Môi trường ảo Python
│   └── ribmapx/
│
├── data/                                     <-- (Lựa chọn 1: Để dataset tại đây)
│   ├── Data.zip                              (~2.5 GB)
│   └── Annotations.zip                       (~3 MB)
│
└── ribmap-x/                                 <-- Thư mục repo vừa clone về
    ├── configs/segmentation/s0.yaml
    ├── data/                                 <-- (Lựa chọn 2: Để dataset ngay trong repo)
    │   ├── Data.zip
    │   └── Annotations.zip
    ├── scripts/
    │   ├── train_s0.py                       (Entrypoint chính huấn luyện S0)
    │   ├── setup_hpc_env.sh                  (Script cài đặt môi trường 1-click)
    │   └── run_hpc_s0.sh                     (Script Slurm nộp job sbatch)
    ├── experiments/runs/                     (Artifacts, logs, metadata, checkpoints)
    └── models/checkpoints/                   (Best checkpoint xuất ra)
```

> **LƯU Ý:** Bạn có thể đặt `Data.zip` và `Annotations.zip` ở **thư mục `vixray/data/`** hoặc **ngay trong `ribmap-x/data/`**, script `train_s0.py` và `run_hpc_s0.sh` đều sẽ **tự động dò tìm và nạp chính xác**, không cần gõ đường dẫn tuyệt đối thủ công.

---

## 2. Các quy định cốt lõi của HPC-UIT cần ghi nhớ

Theo hướng dẫn chính thức [Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx](file:///d:/UIT/SE374/ribmap-x/docs/Huong_Dan_Su_Dung_Tai_Nguyen_HPC.docx):

1. **Tuyệt đối không lưu vào `/home/<username>`**: Thư mục `/home` bị giới hạn cứng **10 GB**. Lưu dữ liệu hoặc venv vào đây sẽ bị hệ thống tự động khóa tài khoản nộp job Slurm! Mọi thứ phải nằm trong `/datastore/.../vixray/`.
2. **Không chạy training trên Login Node (`hpc.uit.edu.vn`)**: Login node chỉ dùng để clone repo, setup môi trường và nộp lệnh `sbatch`. Toàn bộ quá trình huấn luyện GPU phải do Slurm điều phối.
3. **Phân bổ tài nguyên**:
   - `normal` (Mặc định trong script): `--partition=normal --account=uit --gres=gpu:2g.35gb:1` (GPU MIG 35 GB, 4 CPU, 16 GB RAM).
   - `small` (Nếu muốn xếp hàng nhanh hơn): `--partition=small --account=uit --gres=gpu:1g.18gb:1` (GPU MIG 18 GB, 4 CPU, 16 GB RAM).

---

## 3. Cách đưa dữ liệu VinDr-RibCXR từ Google Drive vào `vixray`

Module `vindr.py` của dự án **đọc trực tiếp từ file `.zip`**, không cần giải nén ra hàng nghìn file con.

Bạn chọn **1 trong 3 cách** sau để tải 2 file `Data.zip` và `Annotations.zip` vào `vixray`:

### Cách 1: Dùng `gdown` (Nhanh nhất nếu bật link public: "Anyone with link can view")
1. Lấy File ID từ link Google Drive (Ví dụ link: `https://drive.google.com/file/d/1a2b3c4d5e.../view?usp=sharing` $\rightarrow$ File ID là `1a2b3c4d5e...`).
2. Trên terminal HPC:
   ```bash
   # Kích hoạt venv
   source /datastore/$USER/vixray/envs/ribmapx/bin/activate
   mkdir -p /datastore/$USER/vixray/data

   # Tải Data.zip và Annotations.zip
   gdown https://drive.google.com/uc?id=<FILE_ID_DATA_ZIP> -O /datastore/$USER/vixray/data/Data.zip
   gdown https://drive.google.com/uc?id=<FILE_ID_ANN_ZIP>  -O /datastore/$USER/vixray/data/Annotations.zip
   ```

### Cách 2: Dùng `rclone` (Chuẩn nhất cho Google Drive riêng tư, an toàn & tự động resume)
1. Cấu hình rclone một lần:
   ```bash
   rclone config
   # Nhập n (New remote) -> Đặt tên: gdrive -> Chọn Google Drive -> Scope 1 -> Use auto config: n -> Xác thực qua browser máy cá nhân.
   ```
2. Đồng bộ file vào `vixray`:
   ```bash
   rclone copy gdrive:VinDR-RibCXR/Data.zip /datastore/$USER/vixray/data/ --progress
   rclone copy gdrive:VinDR-RibCXR/Annotations.zip /datastore/$USER/vixray/data/ --progress
   ```

### Cách 3: Kéo thả qua MobaXterm SFTP (Nếu máy cá nhân đã tải sẵn file)
1. Mở MobaXterm, kết nối SSH vào `hpc.uit.edu.vn`.
2. Ở khung SFTP bên trái, chuyển tới đường dẫn thư mục `vixray/data/` (hoặc `vixray/ribmap-x/data/`).
3. Kéo thả 2 file `Data.zip` và `Annotations.zip` vào đó.

---

## 4. Quy trình chạy 1-Click trên HPC-UIT

### Bước 1: Chuyển vào thư mục `vixray` và clone repo
```bash
ssh <username>@hpc.uit.edu.vn

# Chuyển vào thư mục vixray có sẵn trên datastore
cd /datastore/$USER/vixray

# Clone repo về
git clone https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x.git
cd ribmap-x
```

### Bước 2: Thiết lập môi trường (Chọn 1 trong 2 cách: Conda hoặc Venv)

#### Lựa chọn A: Tự tạo bằng Conda (Khuyên dùng nếu bạn quen quản lý Conda)
```bash
# 1. Tạo conda env mới với Python 3.12 (khuyên dùng đặt tên ribmapx)
conda create -n ribmapx python=3.12 -y
conda activate ribmapx

# 2. Cài PyTorch có CUDA 12.1 (chuẩn cho GPU HPC UIT)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Cài đặt các thư viện locked chuẩn xác của dự án
pip install -r requirements_s0.txt
pip install -e .
```
*(Nếu bạn đặt tên conda env khác `ribmapx`, trước khi submit job Slurm chỉ cần chạy: `export CONDA_ENV=<tên_env_của_bạn>`)*

#### Lựa chọn B: Dùng script tự động tạo Virtualenv
```bash
bash scripts/setup_hpc_env.sh
```
*Script sẽ tự động tạo virtualenv tại `../envs/ribmapx`, cài PyTorch CUDA 12.1 và các gói cần thiết.*

### Bước 3: Nộp Job Huấn luyện qua Slurm (1 lệnh duy nhất)
```bash
sbatch scripts/run_hpc_s0.sh
```

**Quá trình tự động diễn ra trong Job:**
1. Khởi tạo node GPU MIG 35 GB (`2g.35gb:1`).
2. Tự động chạy **Pipeline Smoke Test** trên GPU để xác minh toàn bộ luồng PyTorch, CUDA, U-Net++, Accumulation và Metrics hoạt động ổn định.
3. Tự động quét và phát hiện `Data.zip` và `Annotations.zip` trong `ribmap-x/data/` hoặc `vixray/data/` hoặc `vixray/`.
4. Tiến hành huấn luyện **SEG-S0** trên 196 ảnh VinDr-RibCXR (156 train, 40 validation nội bộ).
5. Tự động lưu `best.pt`, `last.pt`, `run_metadata.json`, `training_history.csv` vào `experiments/runs/SEG-S0-42-001/` và xuất best weights sang `models/checkpoints/`.

---

## 5. Các lệnh giám sát job

```bash
# Xem trạng thái job (Pending hoặc Running)
squeue -u $USER

# Xem log huấn luyện thời gian thực
tail -f logs/s0_*.out

# Xem log lỗi nếu có
tail -f logs/s0_*.err

# Hủy job nếu cần
scancel <JOB_ID>
```
