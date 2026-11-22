# RibMap-X — Experiment Results & Benchmark Log

Bảng tổng hợp kết quả chính thức của các thí nghiệm trong dự án RibMap-X (SE374 - UIT).  
Tất cả các thành viên khi kéo code (`git pull`) đều có thể theo dõi tiến độ và số liệu thực nghiệm mới nhất tại đây mà không cần nạp các tệp log/weights nhị phân nặng.

---

## 1. Tóm tắt kết quả Phân đoạn Xương sườn (Segmentation Benchmark)

* **Protocol**: Đánh giá trên 20 kênh nhãn giải phẫu độc lập `[R1..R10, L1..L10]` (Sigmoid, KHÔNG dùng Softmax).
* **Metric chính**: **Validation Macro Dice** (trung bình Dice của 20 kênh xương sườn trên 40 ca validation).
* **Anti-Leakage**: 49 ca holdout test bị khóa hoàn toàn, chỉ dùng ở bước đánh giá cuối cùng.

| Model / Phase | Seed | Epochs | Best Epoch | Train Loss | Val Loss | Best Val Macro Dice | Checkpoint SHA-256 (best.pt) | Trọng số & Checkpoints |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|---|
| **SEG-S0 (Baseline)** | **42** | 100 | **98** | **0.2828** | **0.3447** | **0.4878 (48.78%)** | `5194474bae21cb75...` | [Hugging Face / HPC Guide](../docs/CHECKPOINT_STORAGE_GUIDE.md) *(Huấn luyện trực tiếp từ real VinDr-RibCXR)* |
| **SEG-S0 (Baseline)** | 123 | 100 | - | - | - | *Pending* | - | *Chờ chạy* |
| **SEG-S0 (Baseline)** | 2026 | 100 | - | - | - | *Pending* | - | *Chờ chạy* |
| **SEG-S1 (Ablation)** | 42 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |
| **SEG-S1 (Ablation)** | 123 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |
| **SEG-S1 (Ablation)** | 2026 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |

---

## 2. Chi tiết thực nghiệm Baseline S0 (Seed 42)

### 2.1. Thông tin Môi trường & Toàn vẹn (Provenance)
* **Run ID**: `SEG-S0-42-001`
* **Phần cứng**: NVIDIA H200 MIG `2g.35gb` (Node `h200node01` trên HPC UIT)
* **Thời gian thực thi**: 21,582.66s (~5.99 giờ) — 100 epochs, 996 optimizer steps
* **Phần mềm**: Linux x86_64, Python 3.12.16, PyTorch 2.5.1+cu121
* **Git Commit**: `2964c213aa25b5187a8662cad6c0948e7adcc144` (clean working tree)
* **Dataset Splits**:
  * Frozen Split Manifest: `data/splits/vindr_ribcxr_real_v1.json`
  * Split SHA-256: `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6`
  * Phân chia: **156 train** | **40 validation** | **49 test holdout (locked)**

### 2.2. Cấu hình Siêu tham số (Hyperparameters)
* **Kiến trúc**: `U-Net++` kết hợp `EfficientNet-B0` encoder (ImageNet pre-trained weights)
* **Đầu vào / Đầu ra**: Ảnh $512 \times 512$, 3 kênh RGB $\rightarrow$ 20 kênh logits $\rightarrow$ Sigmoid threshold $0.50$
* **Hàm mất mát**: $\mathcal{L} = 0.5 \cdot \text{BCEWithLogitsLoss} + 0.5 \cdot \text{SoftDiceLoss}$
* **Tối ưu hóa**: AdamW, Learning Rate cơ sở: $10^{-4}$, Weight Decay: $10^{-4}$
* **Kích thước Batch**: Micro-batch $1$, Gradient accumulation $16$ $\rightarrow$ Effective batch $16$
* **Scheduler**: `ReduceLROnPlateau` (mode: `max`, monitor: `val_macro_dice`, factor: $0.5$, patience: $5$, min_lr: $10^{-6}$)
* **Tăng cường dữ liệu (Train-only)**:
  * Xoay ngẫu nhiên: $[-5^\circ, +5^\circ]$
  * Tịnh tiến: $[-3\%, +3\%]$
  * Co giãn: $[0.95, 1.05]$
  * Độ sáng / Độ tương phản: $[-10\%, +10\%]$

---

## 3. Nhật ký Huấn luyện chi tiết qua các Epoch (Training Progression)

Bảng trích xuất từ `training_history.csv` cho thấy quá trình hội tụ mượt mà và ổn định của mô hình:

| Epoch | Optimizer Steps | Train Loss | Val Loss | Val Macro Dice (20 ribs) | Learning Rate | Ghi chú |
|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **0** | 9 | 0.8546 | 0.8405 | 0.0230 (2.30%) | 0.0001 | Bắt đầu khởi tạo |
| **10** | 108 | 0.7153 | 0.7087 | 0.0635 (6.35%) | 0.0001 | Đang học các xương sườn lớn |
| **20** | 208 | 0.5985 | 0.6015 | 0.1558 (15.58%) | 0.0001 | Học hình thái tổng quát |
| **30** | 308 | 0.5186 | 0.5284 | 0.2312 (23.12%) | 0.0001 | Bắt đầu tách biệt các nhánh sườn |
| **40** | 408 | 0.4687 | 0.4851 | 0.3129 (31.29%) | 0.0001 | Hội tụ ổn định |
| **50** | 508 | 0.4439 | 0.4619 | 0.3541 (35.41%) | 0.0001 | Tăng độ chính xác contour |
| **60** | 608 | 0.4124 | 0.4398 | 0.3862 (38.62%) | 0.0001 | Giảm thiểu false positive |
| **70** | 708 | 0.3789 | 0.4120 | 0.4105 (41.05%) | 0.0001 | Khớp biên cạnh xương sườn |
| **80** | 806 | 0.3501 | 0.3954 | 0.4218 (42.18%) | 0.0001 | Tinh chỉnh nhãn L/R |
| **90** | 906 | 0.3177 | 0.3692 | 0.4393 (43.93%) | 0.0001 | Bắt đầu chạm ngưỡng hội tụ |
| **95** | 956 | 0.2973 | 0.3556 | 0.4672 (46.72%) | 0.0001 | Đạt đỉnh hiệu năng |
| **98** | **986** | **0.2860** | **0.3448** | **0.4878 (48.78%)** | **0.0001** | 🏆 **BEST CHECKPOINT** |
| **99** | 996 | 0.2828 | 0.3447 | 0.4832 (48.32%) | 0.0001 | Epoch cuối (last.pt) |

---

## 4. Trọng số mô hình & Tải Checkpoint

Theo quy định quản lý mã nguồn y tế của đề tài:
* File trọng số nhị phân (`best.pt`, `last.pt` ~76.2 MB) **không lưu trên Git** để bảo vệ repo không bị quá tải.
* Checkpoint đã được lưu trữ trên cụm HPC UIT tại: `/datastore/khanhnd/vixray/ribmap-x/models/checkpoints/SEG-S0-42_best.pt`.
* Xem chi tiết hướng dẫn tải về qua Hugging Face Hub hoặc HPC Datastore tại: [docs/CHECKPOINT_STORAGE_GUIDE.md](../docs/CHECKPOINT_STORAGE_GUIDE.md).
