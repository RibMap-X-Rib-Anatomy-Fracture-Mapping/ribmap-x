# RibMap-X `v1.0.0` — Báo cáo Đo đạc Hiệu năng, Tài nguyên & Tương đương Số học (`APP-04`)

**Phiên bản báo cáo:** `1.0` · **Ngày đo:** `2026-12-25` (`UTC+7`) · **Mã nguồn:** nhánh `feat/app-04-deployment-release` (từ `main @ a4109e6`)  
**Dữ liệu tổng hợp máy đọc (Git-tracked):** [app04_benchmark_summary.json](app04_benchmark_summary.json) (`SHA-256: 04308e707b295c38a440c7b970838599d6e2743d278a3c5d63b966ad1b75126f`)  
**Phạm vi:** Đo đạc kỹ thuật **inference runtime, HTTP API, RAM RSS, VRAM, scaling độ phân giải, tương đương CPU vs GPU (pixel-wise 20-channel Dice & detection parity), kích thước đóng gói, container và khả năng chịu lỗi**. **Không** thay thế đánh giá định lượng lâm sàng hay kết quả ablation chính thức trên tập holdout (xem [eval_ablation_handoff.md](eval_ablation_handoff.md) và [pipeline_handoff.md](pipeline_handoff.md)).

---

## 1. Cấu hình Phần cứng & Phần mềm Thử nghiệm (Hardware & Software Testbed)

| Thành phần | Giá trị quan sát trực tiếp |
|---|---|
| **Hệ điều hành** | `Microsoft Windows 11 Pro` (`10.0.26100`, Build `26100`, `x86_64`) |
| **CPU** | `Intel(R) Core(TM) i5-14400F` — `10` nhân vật lý / `16` luồng logic |
| **RAM hệ thống** | `31.79 GiB` |
| **GPU** | `NVIDIA GeForce RTX 5060` (Blackwell, Compute Capability **`12.0` / `sm_120`**, `8,151 MiB` vật lý / `8,123.8 MiB` khả dụng trong PyTorch, Driver **`621.01`**) |
| **Python (clean CPU & GPU venv)** | `3.12.15` |
| **PyTorch / TorchVision (CPU venv)** | `torch 2.16.0+cpu` / `torchvision 0.29.2+cpu` (`4` Torch threads) |
| **PyTorch / TorchVision (GPU venv)** | `torch 2.11.0+cu128` / `torchvision 0.26.0+cu128` (CUDA **`12.8`**) |
| **Thư viện runtime chung** | `ribmapx 1.0.0` (cài từ minimal bundle), `numpy 1.26.4`, `opencv-python-headless 4.11.0.86`, `pillow 13.0.0`, `pydicom 3.0.2`, `segmentation-models-pytorch 0.6.0`, `timm 1.0.32`, `safetensors 0.8.0`, `huggingface-hub 2.8.0`, `PyYAML 6.0.5`, `starlette 1.11.2`, `uvicorn 0.58.0` (`+ httpx 0.29.0` chỉ phục vụ `TestClient`) |
| **Độ sạch môi trường** | `0` gói nghiên cứu bị cấm (`nibabel`, `scipy`, `matplotlib`, `pandas`, `onnxruntime`, `pytorch_lightning`, `monai`) trong cả clean CPU venv, clean GPU venv và Docker image |

---

## 2. Phương pháp Đo đạc & Kiểm soát Thực nghiệm (Methodology)

1. **Cô lập tiến trình (`--isolated`):** Mỗi cấu hình (`s1_f1_default`, `s1_f1_val_fp05`, `s1_only`, `s0_f0_val_fp05`) được thực thi trong một **tiến trình OS Python hoàn toàn mới** để đảm bảo chỉ số `PeakWorkingSetSize` (RAM RSS đỉnh) và `vram_after_load` **không bị nhiễm chéo** high-water mark từ profile trước.
2. **Tách bạch Cold Warmup và Steady-State (Warm):**
   - Mỗi test case chạy **1 lượt cold warmup trực tiếp** (`cold_first_direct_ms`) **và 1 lượt cold warmup HTTP `POST /api/analyze`** (`cold_first_http_ms`) trước khi đo lặp.
   - **CPU (`torch 2.16.0+cpu`, 4 threads):** `n = 2` warm runs/case trên `synth_512x512` và `cc0_chest_pa` (`1956×2412`).
   - **RTX 5060 GPU (`torch 2.11.0+cu128`):** `n = 5` warm runs/case trên đủ `4` độ phân giải (`512×512`, `1024×1024`, `1956×2412`, `3000×2500`).
3. **Đồng bộ CUDA chính xác:** Toàn bộ nhánh inference gọi `torch.cuda.synchronize(device)` trước và sau `perf_counter()` để loại bỏ sai số do kernel CUDA chạy bất đồng bộ.
4. **Đo bộ nhớ chính xác trên Windows 64-bit:**
   - **RAM RSS:** Gọi `kernel32.K32GetProcessMemoryInfo` với `GetCurrentProcess.restype = wintypes.HANDLE` (64-bit) ghi nhận `rss_before_load`, `rss_after_load`, `rss_after_infer`, và `peak_rss_mib` (`PeakWorkingSetSize`).
   - **VRAM GPU:** `torch.cuda.reset_peak_memory_stats()` sau warmup, ghi `vram_after_load_mib`, `peak_vram_allocated_mib` (tensor thực dùng), và `peak_vram_reserved_mib` (allocator caching pool).
5. **Ảnh đầu vào kiểm thử thực:** `data/viewer/chest-pa.png` (Stillwaterising, CC0, Wikimedia Commons, PA CXR gốc `1956×2412`, `4,198,015 B`, `SHA-256: a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1`) — không dùng dữ liệu bệnh nhân.
6. **Tương đương số học pixel-wise:** Xuất mặt nạ nhị phân `20` kênh chưa pad (`[20, 415, 512]`, ngưỡng `0.50`) trên CPU và GPU để tính **exact pixel-wise Dice** từng xương `R1..R10, L1..L10`, sai số diện tích kênh và sai số hộp/điểm/candidate của `L5`.

---

## 3. Khởi động lạnh, Xác minh SHA-256 & Bộ nhớ Nạp Model (Offline Cache)

| Profile | Model (`Seg` / `Det` / `Score Mode`) | Startup CPU (ms) | Startup GPU (ms) | RSS trước nạp (CPU / GPU, MiB) | RSS sau nạp (CPU / GPU, MiB) | VRAM sau nạp (MiB) |
|---|---|---:|---:|---:|---:|---:|
| `s1_f1_default` | `SEG-S1` + `F1-PROJECTED` (`0.50`) | `1,092.32` | `1,438.75` | `332.92 / 623.88` | `535.60 / 838.25` | `193.45` |
| `s1_f1_val_fp05` | `SEG-S1` + `F1-PROJECTED` (`0.20162`) | `1,015.17` | `1,397.93` | `333.66 / 624.66` | `535.99 / 880.93` | `193.45` |
| `s1_only` | `SEG-S1` only (`--no-det`) | `166.08` | `297.63` | `333.05 / 625.59` | `365.18 / 764.81` | `25.36` |
| `s0_f0_val_fp05` | `SEG-S0` + `F0` (`0.40163`) | `1,124.58` | `1,728.41` | `333.91 / 624.48` | `552.99 / 839.60` | `193.45` |

> **Nhận xét:** Quá trình nạp + kiểm tra SHA-256 toàn bộ checkpoint chỉ diễn ra **1 lần lúc khởi động** (`0.17–1.73 s`), hoàn toàn không lặp lại ở từng HTTP request. Mức VRAM nền chỉ `25.36 MiB` cho `SEG-S1` và `193.45 MiB` khi nạp đồng thời cả `SEG` + `Faster R-CNN ResNet-50 FPN v2`.

---

## 4. Kết quả Chính — Ảnh X-quang Ngực Thực `1956×2412` (`chest-pa.png`)

### 4.1. Suy luận trực tiếp (`RibMapXPipeline.run_inference`)

| Profile | Thiết bị | Cold 1st (ms) | Mean ± SD (ms) | Median (ms) | P95 (ms) | Min–Max (ms) | Seg med (ms) | Det med (ms) | Assoc/OH med (ms) | Speedup (med) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s1_f1_default`** | CPU (`n=2`) | `13,137.46` | `13,344.16 ± 417.25` | `13,344.16` | `13,639.20` | `13,049.12–13,639.20` | `467.46` | `12,873.67` | `3.02` | — |
| **`s1_f1_default`** | **RTX 5060 (`n=5`)** | **`466.91`** | **`484.44 ± 28.74`** | **`482.99`** | **`521.54`** | `444.09–521.54` | **`88.62`** | **`383.45`** | `3.94` | **`27.63×`** |
| **`s1_f1_val_fp05`** | CPU (`n=2`) | `12,463.90` | `12,647.02 ± 103.88` | `12,647.02` | `12,720.47` | `12,573.57–12,720.47` | `417.32` | `12,226.69` | `3.01` | — |
| **`s1_f1_val_fp05`** | **RTX 5060 (`n=5`)** | **`465.87`** | **`483.56 ± 25.36`** | **`483.24`** | **`519.71`** | `455.43–519.71` | **`98.25`** | **`378.55`** | `3.45` | **`26.17×`** |
| **`s1_only`** | CPU (`n=2`) | `419.15` | `411.69 ± 37.57` | `411.69` | `438.25` | `385.12–438.25` | `408.39` | — | `3.30` | — |
| **`s1_only`** | **RTX 5060 (`n=5`)** | **`90.92`** | **`97.02 ± 4.20`** | **`96.45`** | **`101.15`** | `91.12–101.15` | **`92.57`** | — | `3.88` | **`4.27×`** |
| **`s0_f0_val_fp05`** *(1 box `L5`)* | CPU (`n=2`) | `13,116.25` | `13,542.12 ± 151.93` | `13,542.12` | `13,649.55` | `13,434.69–13,649.55` | `418.20` | `12,243.33` | `880.59` | — |
| **`s0_f0_val_fp05`** *(1 box `L5`)* | **RTX 5060 (`n=5`)** | **`1,657.95`** | **`1,613.49 ± 37.42`** | **`1,607.45`** | **`1,665.73`** | `1,563.17–1,665.73` | **`95.16`** | **`375.64`** | `1,126.82` | **`8.42×`** |

### 4.2. Toàn trình HTTP API (`POST /api/analyze`: decode + inference + PNG/base64 + JSON) & Bộ nhớ Cô lập

| Profile | Thiết bị | Cold 1st HTTP (ms) | Warm HTTP Mean ± SD (ms) | HTTP Median (ms) | HTTP P95 (ms) | HTTP OH med (ms) | Speedup HTTP | Peak RSS (MiB) | Peak VRAM Alloc / Res (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`s1_f1_default`** | CPU (`n=2`) | `13,510.35` | `13,508.64 ± 352.18` | `13,508.64` | `13,757.67` | `+164.48` | — | `2,636.89` | — |
| **`s1_f1_default`** | **RTX 5060 (`n=5`)** | `739.83` | `757.71 ± 20.07` | **`765.13`** | `780.36` | `+282.14` | **`17.66×`** | **`1,847.37`** | **`2,153.95 / 2,866.00`** |
| **`s1_f1_val_fp05`** | CPU (`n=2`) | `12,461.57` | `12,950.67 ± 178.38` | `12,950.67` | `13,076.81` | `+303.65` | — | `2,641.69` | — |
| **`s1_f1_val_fp05`** | **RTX 5060 (`n=5`)** | `671.76` | `751.45 ± 23.15` | **`742.53`** | `787.44` | `+259.29` | **`17.44×`** | **`1,896.08`** | **`2,153.95 / 2,866.00`** |
| **`s1_only`** | CPU (`n=2`) | `655.47` | `652.34 ± 18.79` | `652.34` | `665.62` | `+240.65` | — | **`726.55`** | — |
| **`s1_only`** | **RTX 5060 (`n=5`)** | `387.10` | `367.75 ± 12.17` | **`369.43`** | `384.35` | `+272.98` | **`1.77×`** | **`1,445.68`** | **`218.58 / 334.00`** |
| **`s0_f0_val_fp05`** | CPU (`n=2`) | `13,435.07` | `13,699.12 ± 14.58` | `13,699.12` | `13,709.44` | `+157.00` | — | `2,658.36` | — |
| **`s0_f0_val_fp05`** | **RTX 5060 (`n=5`)** | `1,994.04` | `1,948.56 ± 122.50` | **`1,977.44`** | `2,034.63` | `+369.99` | **`6.93×`** | **`2,476.45`** | **`2,153.95 / 2,866.00`** |

> **Phát hiện kỹ thuật đáng giá cho báo cáo:**
> 1. Trên CPU, **nhánh detector `Faster R-CNN ResNet-50 FPN v2 @ 2048 px` chiếm ~96–97%** tổng thời gian suy luận (`12.2–12.9 s`), còn `U-Net++ EfficientNet-B0 @ 512 px` chỉ tốn `~0.41 s`.
> 2. Khi **không có box nào vượt ngưỡng** (như `SEG-S1 + F1-PROJECTED` trên `chest-pa.png`), cơ chế **deferred native upscaling** bỏ qua bước nội suy 20 kênh về `1956×2412` và centerline distance transform, giữ chi phí liên kết **`< 4 ms`**.
> 3. Khi **có `>= 1` box** (`SEG-S0 + F0 @ val_fp_0.5` phát hiện `L5`), bước CPU-side `restore_prob_mask_to_original` + `cv2.distanceTransform` cho `20` kênh ở độ phân giải gốc chiếm `880.59 ms` (CPU) / `1,126.82 ms` (GPU) — đây là **nút cổ chai chính trên GPU** (lớn gấp `2.4×` tổng thời gian chạy cả hai mạng nơ-ron `95.16 + 375.64 = 470.80 ms`!) và là hướng tối ưu tự nhiên cho phiên bản sau.
> 4. Độ trễ HTTP API bổ sung cố định khoảng `157–370 ms` chủ yếu do decode/encode ảnh xem trước `1956×2412` và 20 PNG mask base64.

---

## 5. Khảo sát Mở rộng theo Độ phân giải (Resolution Scaling)

### RTX 5060 GPU (`n = 5` warm runs/case)

| Profile | `512×512` (med / SD / P95 / HTTP) | `1024×1024` (med / SD / P95 / HTTP) | `1956×2412` CC0 (med / SD / P95 / HTTP) | `3000×2500` (med / SD / P95 / HTTP) |
|---|---:|---:|---:|---:|
| **`s1_f1_default`** | `390.47 / 14.28 / 408.20 / 451.68 ms` | `402.82 / 13.07 / 407.06 / 497.45 ms` | `482.99 / 28.74 / 521.54 / 765.13 ms` | `521.14 / 6.12 / 527.05 / 1,026.00 ms` |
| **`s1_f1_val_fp05`** | `382.05 / 10.65 / 389.85 / 454.26 ms` | `403.73 / 21.74 / 422.45 / 516.03 ms` | `483.24 / 25.36 / 519.71 / 742.53 ms` | `525.88 / 26.10 / 557.65 / 1,010.16 ms` |
| **`s1_only`** | `51.35 / 6.36 / 60.91 / 114.74 ms` | `63.12 / 16.70 / 96.24 / 183.12 ms` | `96.45 / 4.20 / 101.15 / 369.43 ms` | `121.14 / 10.93 / 143.59 / 620.95 ms` |
| **`s0_f0_val_fp05`** | `383.24 / 6.32 / 388.34 / 435.11 ms` | `397.64 / 19.96 / 430.96 / 532.53 ms` | `1,607.45 / 37.42 / 1,665.73 / 1,977.44 ms` | `512.14 / 10.13 / 529.48 / 996.10 ms` |

- **Peak VRAM GPU bất biến theo độ phân giải ảnh gốc** (`2,153.95 MiB` alloc / `2,866.00 MiB` reserved cho dual-model; `218.58 MiB` alloc / `334.00 MiB` reserved cho `s1_only`), nhờ cơ chế letterbox cố định `512×512` (segmentation) và `2048×2048` (detection). Nhờ vậy ứng dụng chạy an toàn trên cả GPU laptop `4–8 GB` VRAM với ảnh X-quang `3000×2500` px.

### CPU Reference (`512×512` vs `1956×2412`, `n = 2` warm runs/case)

| Profile | `512×512` Direct med / HTTP med | `1956×2412` CC0 Direct med / HTTP med |
|---|---:|---:|
| **`s1_f1_default`** | `12,794.94 / 12,828.83 ms` | `13,344.16 / 13,508.64 ms` |
| **`s1_f1_val_fp05`** | `12,088.14 / 12,195.96 ms` | `12,647.02 / 12,950.67 ms` |
| **`s1_only`** | `388.94 / 410.48 ms` | `411.69 / 652.34 ms` |
| **`s0_f0_val_fp05`** | `12,184.79 / 12,037.87 ms` | `13,542.12 / 13,699.12 ms` |

---

## 6. Kiểm định Tương đương Số học CPU vs RTX 5060 GPU (`cc0_chest_pa`, Grid `[415, 512]`)

### 6.1. Bảng Pixel-wise Dice đầy đủ cả `20` kênh xương sườn (`R1–R10, L1–L10`)

| Kênh | `SEG-S1` CPU (px) | `SEG-S1` GPU (px) | Diff | **`SEG-S1` Dice** | `SEG-S0` CPU (px) | `SEG-S0` GPU (px) | Diff | **`SEG-S0` Dice** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R1` | `1,838` | `1,841` | `+3` | `0.999185` | `2,489` | `2,488` | `-1` | `0.999799` |
| `R2` | `2,761` | `2,761` | `0` | **`1.000000`** | `2,189` | `2,188` | `-1` | `0.999772` |
| `R3` | `3,318` | `3,320` | `+2` | `0.999699` | `38` | `38` | `0` | **`1.000000`** |
| `R4` | `5,724` | `5,726` | `+2` | `0.999825` | `4,330` | `4,330` | `0` | `0.998845` |
| `R5` | `5,274` | `5,279` | `+5` | `0.999337` | `6,326` | `6,331` | `+5` | `0.999447` |
| `R6` | `5,743` | `5,740` | `-3` | `0.999216` | `4,004` | `4,001` | `-3` | `0.999625` |
| `R7` | `4,352` | `4,353` | `+1` | `0.999196` | `3,263` | `3,264` | `+1` | `0.999847` |
| `R8` | `4,102` | `4,102` | `0` | **`1.000000`** | `2,844` | `2,847` | `+3` | `0.999473` |
| `R9` | `3,427` | `3,427` | `0` | `0.999708` | `2,754` | `2,757` | `+3` | `0.999456` |
| `R10` | `2,334` | `2,331` | `-3` | `0.998499` | `0` | `0` | `0` | *(cả hai rỗng)* |
| `L1` | `2,108` | `2,107` | `-1` | `0.999763` | `1,278` | `1,275` | `-3` | `0.998042` |
| `L2` | `2,423` | `2,424` | `+1` | `0.999794` | `1,430` | `1,427` | `-3` | `0.998250` |
| `L3` | `2,831` | `2,833` | `+2` | `0.999647` | `1,362` | `1,360` | `-2` | `0.999265` |
| `L4` | `4,465` | `4,467` | `+2` | `0.999552` | `2,516` | `2,515` | `-1` | `0.999801` |
| `L5` | `4,986` | `4,986` | `0` | `0.999799` | `3,440` | `3,439` | `-1` | `0.999273` |
| `L6` | `5,292` | `5,294` | `+2` | `0.999811` | `726` | `727` | `+1` | `0.999312` |
| `L7` | `3,717` | `3,718` | `+1` | `0.999597` | `3,940` | `3,940` | `0` | `0.999746` |
| `L8` | `3,630` | `3,632` | `+2` | `0.999174` | `2,697` | `2,698` | `+1` | `0.999815` |
| `L9` | `3,367` | `3,370` | `+3` | `0.999555` | `2,360` | `2,364` | `+4` | `0.998730` |
| `L10` | `959` | `967` | `+8` | **`0.995846`** | `1,667` | `1,668` | `+1` | `0.998501` |
| **Tổng kết** | **`20/20`** | **`20/20`** | max `8` | **Mean `0.999360` / Min `0.995846`** | **`19/19`** | **`19/19`** | max `5` | **Mean `0.999316` / Min `0.998042`** |

### 6.2. Tương đương Detection & Anatomical Association (`SEG-S0 + F0 @ val_fp_0.5`)

- **Số phát hiện:** CPU `1` vs GPU `1` (cả hai đều gán **`status = "assigned"`, `rib_id = "L5"`, `side = "L"`**).
- **Tọa độ `bbox_xyxy`:**
  - CPU: `[1940.6532, 669.9743, 2179.7896, 1144.1836]`
  - GPU: `[1940.6422, 669.8035, 2179.7546, 1144.1124]`
  - Sai lệch tuyệt đối tối đa: **`0.1708 px`** (trên ảnh gốc `1956×2412` ≈ **`0.007%`** bề rộng ảnh).
- **Điểm `det_score`:** CPU `0.566468` vs GPU `0.566947` (Δ = **`+0.000479`**).
- **Top-5 `rib_candidates`:** trùng khớp **100% thứ hạng** (`L5 > L7 > L4 > L6 > L10`):

| Rank | Rib ID | Score (CPU / GPU) | Δ Score | Overlap (CPU / GPU) | Distance px (CPU / GPU) | Seg Conf (CPU / GPU) |
|---:|---|---|---:|---:|---:|---:|
| 1 | **`L5`** | `0.565282 / 0.565337` | `+0.000055` | `0.2449 / 0.2449` | `0.24 / 0.20` | `0.7664 / 0.7663` |
| 2 | `L7` | `0.429072 / 0.429177` | `+0.000105` | `0.1501 / 0.1502` | `67.41 / 67.38` | `0.8758 / 0.8756` |
| 3 | `L4` | `0.395497 / 0.396037` | `+0.000539` | `0.1558 / 0.1558` | `103.54 / 103.02` | `0.9018 / 0.9019` |
| 4 | `L6` | `0.327753 / 0.327833` | `+0.000080` | `0.0889 / 0.0889` | `86.38 / 86.33` | `0.5532 / 0.5532` |
| 5 | `L10` | `0.276403 / 0.276333` | `-0.000070` | `0.0443 / 0.0444` | `120.23 / 120.35` | `0.5841 / 0.5840` |

---

## 7. Bản đo lịch sử ngày 25/12/2026

> Bảng này mô tả phiên bản trước khi bổ sung đủ tài liệu và sửa PR. Dùng [biên bản kiểm thử hệ thống](APP04_SYSTEM_TEST_REPORT.md) cho bản ứng viên hiện tại. Đặc biệt, số tệp, SHA của ZIP, số test và chi phí xuất mask liên kết có thể thay đổi.

| Hạng mục kiểm thử | Kết quả trực tiếp |
|---|---|
| **Minimal deployment bundle** (`build_release_bundle.py`) | **`56` files**, **`465,362 B`** uncompressed, **`192,817 B`** zip (`SHA-256: d6e719762910323731ecbdcd5692e92d9d43a84ad231c87ba866e9d87c3af621`), `clean: true` |
| **Docker image** (`ribmapx-runtime:1.0.0`) | **`1.94 GB`** (`ID: 9e9c31669da7`), non-root **`uid: 10001`**, `ISOLATION_OK`, live `/api/health` `200 OK`, `/api/status` `version: 1.0.0` |
| **Privacy / secrets / LF audit** (`audit_repo_privacy.py`) | **PASSED** (`922` tracked files, `0` violations) |
| **Offline `pytest -q tests`** | **`449 passed, 2 warnings`** (`133.70s`, `0` failures) |
| **Playwright Chrome E2E (`6/6` passed)** | Offline: `check_workbench.py`, `check_associations.py`, `check_release_e2e.py` (zoom/pan, contrast/brightness/invert, DICOM W/L, resize/focus, `422`/`413`/`503`). Live real models: `check_viewer.py` (`SEG-S1` local), `check_release_e2e.py --live` (`SEG-S1 + F1-PROJECTED` RTX 5060), `check_release_e2e.py --live --expect-ai` (`SEG-S0 + F0` live `L5` RTX 5060) |
| **Lint / format / lockfile / scripts** | `ruff check` (`0` errors), `ruff format --check` (`118` files formatted), `uv lock --check` (`66` pkgs), `compileall` (`0`), `run_app.ps1` AST (`0` errors), Git Bash `bash -n scripts/run_app.sh` (`0`) |
| **HF Model Card sync** (`sync_hf_model_cards.py`) | `4/4` local cards valid; `4` HF PRs opened (`rib-seg-drr-ft#1`, `rib-seg-no-drr#1`, `rib-frac-det-f0#1`, `rib-frac-det-f1-projected#1`) |

---

## 8. Giới hạn Đo đạc & Đe dọa Tính hợp lệ (Threats to Validity — Dành cho Báo cáo Khoa học)

1. **Chênh lệch phiên bản PyTorch giữa CPU và CUDA `cu128`:** Clean CPU venv cài `torch 2.16.0+cpu` (`torchvision 0.29.2+cpu`) từ index CPU mặc định, còn clean GPU venv cài `torch 2.11.0+cu128` (`torchvision 0.26.0+cu128`) do đây là bản wheel CUDA 12.8 mới nhất hỗ trợ Blackwell `sm_120` tại thời điểm đo (`2026-12-25`). Tỷ số tăng tốc phản ánh **môi trường triển khai thực tế**, không phải so sánh vi kiến trúc thuần cùng một commit Torch.
2. **Môi trường Windows WDDM Desktop:** GPU chia sẻ bộ nhớ đồ họa và lịch trình với các ứng dụng desktop đang mở, tạo độ lệch chuẩn nhẹ (`SD 4.2–37.4 ms` trên direct GPU). Các tác vụ server Linux headless/CUDA TCC thường có độ jitter thấp hơn.
3. **Kích thước mẫu thời gian (`n = 2` CPU / `n = 5` GPU):** `n = 2` trên CPU được chọn để giữ thời gian chạy hợp lý vì Faster R-CNN `2048 px` mất `~12–13 s`/lượt; các giá trị `P95` ở `n = 2` tương đương giá trị `max`.
4. **Một ảnh X-quang thực công khai (`chest-pa.png`) + 3 ảnh tổng hợp:** Đo đạc phản ánh độ trễ và tương đương trên một máy trạm đơn người dùng, **không** đại diện cho tải đa người dùng đồng thời hay phân phối ảnh lâm sàng đa trung tâm.
5. **Đo qua `Starlette TestClient` (in-process ASGI):** `http_api_roundtrip` bao gồm đầy đủ decode/encode ảnh, JSON serialization và middleware bảo mật, nhưng **không** tính độ trễ mạng TCP/TLS hay upload qua LAN/WAN.
6. **Không bao gồm chi phí GPU-hours huấn luyện:** Chi phí huấn luyện được ghi riêng tại [eval_ablation_handoff.md](eval_ablation_handoff.md) (`SEG-S0`: `5.995 GPU-h`; `SEG-S1`: `4.749 GPU-h`) và [frac_task3_handoff.md](frac_task3_handoff.md) (`F0`: `52.0 min`; `F1`: `102.2 min`).

---

## 9. Checksum Nguồn Gốc & Lệnh Tái lập

- **Raw JSON (gitignored cục bộ):**
  - `outputs/benchmarks/app04_cpu_isolated.json` — `SHA-256` ghi trong [app04_benchmark_summary.json](app04_benchmark_summary.json) (`raw_provenance.cpu_raw_json.sha256`).
  - `outputs/benchmarks/app04_gpu_isolated.json` — `SHA-256` ghi trong [app04_benchmark_summary.json](app04_benchmark_summary.json) (`raw_provenance.gpu_raw_json.sha256`).
- **Lệnh tái lập chính xác:**
```powershell
# Isolated CPU benchmark (compact: 512x512 + CC0 1956x2412, 2 warm runs/case)
python scripts/benchmark_runtime.py --device cpu --isolated --cases compact --runs 2 --offline `
  --save-masks-npz outputs/benchmarks/masks_cpu --output outputs/benchmarks/app04_cpu_isolated.json

# Isolated RTX 5060 GPU benchmark (all 4 resolutions, 5 warm runs/case) + exact Dice comparison
python scripts/benchmark_runtime.py --device cuda --isolated --cases all --runs 5 --offline `
  --save-masks-npz outputs/benchmarks/masks_gpu `
  --compare-json outputs/benchmarks/app04_cpu_isolated.json `
  --compare-masks-dir outputs/benchmarks/masks_cpu `
  --output outputs/benchmarks/app04_gpu_isolated.json
```
