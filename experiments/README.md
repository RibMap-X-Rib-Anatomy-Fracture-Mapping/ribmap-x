# RibMap-X — Experiment Results & Benchmark Log

Bảng tổng hợp kết quả chính thức của các thí nghiệm trong dự án RibMap-X (SE374 - UIT).  
Tất cả các thành viên khi kéo code (`git pull`) đều có thể theo dõi tiến độ và số liệu thực nghiệm mới nhất tại đây.

---

## 1. Tóm tắt kết quả Phân đoạn Xương sườn (Segmentation)

* **Protocol**: Đánh giá trên 20 kênh nhãn giải phẫu độc lập `[R1..R10, L1..L10]` (Sigmoid, KHÔNG dùng Softmax).
* **Metric chính**: **Validation Macro Dice** (trung bình Dice của 20 kênh xương sườn trên 40 ca validation).
* **Anti-Leakage**: 49 ca holdout test bị khóa hoàn toàn, chỉ dùng ở bước đánh giá cuối cùng.

| Model / Phase | Seed | Epochs | Best Epoch | Train Loss | Val Loss | Best Val Macro Dice | Checkpoint SHA-256 (best.pt) | Ghi chú & Trọng số |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|---|
| **SEG-S0 (Baseline)** | **42** | 100 | **98** | **0.2828** | **0.3447** | **0.4878 (48.78%)** | `5194474bae21cb75...` | [GitHub Release / Drive](../models/README.md) *(Huấn luyện trực tiếp từ real VinDr-RibCXR)* |
| **SEG-S0 (Baseline)** | 123 | 100 | - | - | - | *Pending* | - | *Chờ chạy* |
| **SEG-S0 (Baseline)** | 2026 | 100 | - | - | - | *Pending* | - | *Chờ chạy* |
| **SEG-S1 (Ablation)** | 42 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |
| **SEG-S1 (Ablation)** | 123 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |
| **SEG-S1 (Ablation)** | 2026 | 100 | - | - | - | *Pending* | - | *Pretrain trên RibSeg v2 DRR trước khi fine-tune* |

---

## 2. Chi tiết thực nghiệm Baseline S0 (Seed 42)

* **Run ID**: `SEG-S0-42-001`
* **Thời gian thực thi**: 21,582.66s (~5.99 giờ) trên cụm HPC UIT node `h200node01` (NVIDIA H200 MIG 2g.35gb).
* **Cấu hình mô hình**: `U-Net++` kết hợp encoder `EfficientNet-B0` (khởi tạo weights ImageNet).
* **Hàm mất mát**: `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`.
* **Tiến trình huấn luyện**:
  * Epoch 0: Train Loss = 0.8546, Val Loss = 0.8405, Val Macro Dice = 0.0230.
  * Epoch 50: Train Loss = 0.4439, Val Loss = 0.4619, Val Macro Dice = 0.3541.
  * Epoch 98 (Best): Train Loss = 0.2860, Val Loss = 0.3448, **Val Macro Dice = 0.4878**.
* **Đường dẫn artifact chi tiết trên server HPC**:
  * Config runtime: `experiments/runs/SEG-S0-42-001/resolved_config.yaml`
  * Metadata & Git commit: `experiments/runs/SEG-S0-42-001/run_metadata.json`
  * Nhật ký từng epoch: `experiments/runs/SEG-S0-42-001/training_history.csv`
