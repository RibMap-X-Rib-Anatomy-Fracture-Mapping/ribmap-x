# RibSeg v2 + RibFrac CT Data Preparation, Cloud Sourcing & Task 2 Handoff

Tài liệu này tổng hợp kết quả xác minh trực tiếp từ nguồn gốc **RibSeg v2** (`HINTLab/RibSeg`, nhánh `ribsegv2`, IEEE TMI 2023) và **RibFrac** (MICCAI 2020, Zenodo), quy ước nhãn & hệ tọa độ đã kiểm chứng thực nghiệm, và **3 giải pháp lấy/stream dữ liệu không tốn ổ cứng máy cá nhân (~78 GB)**.

---

## 1. Xác minh phiên bản, nguồn dữ liệu và quyền sử dụng

| Thành phần | Nguồn chính thức | Quy mô & định dạng | Giấy phép |
|---|---|---|---|
| **Nhãn 3D RibSeg v2** | Google Drive (`1ZZGGrhd0y1fLyOZGo_Y-wlVUP4lkHVgm` → `ribseg_v2.zip`, ~580 MiB) từ [HINTLab/RibSeg](https://github.com/HINTLab/RibSeg/tree/ribsegv2) | 660 file nhãn 3D `ribseg_v2/seg/RibFrac{1..660}-rib-seg.nii.gz` + 660 centerlines `ribseg_v2/cl/RibFrac{1..660}.npz` | **CC BY-NC 4.0** (nghiên cứu phi thương mại); code Apache-2.0 |
| **Bảng errata chính thức của tác giả** | Google Sheet (`1lz9liWPy8yHybKCdO3BCA9K76QH8a54XduiZS_9fK70`) | 73 ca duy nhất có ghi chú (`missing_labeling`, `label wrong`, thiếu xương sườn tự do 11–12, cắt cụt vùng phổi) | Công khai |
| **CT gốc RibFrac (đủ 660 ca)** | 4 Zenodo open-access records: `3893508` (36.6 GB, 1–300), `3893498` (14.6 GB, 301–420), `3893496` (8.7 GB, 421–500), `3993380` (17.9 GB, 501–660) | 660 CT ngực–bụng `.nii.gz` (~**77.8 GB** tổng cộng); **hỗ trợ HTTP Range `206 Partial Content`** | **CC BY-NC 4.0** (mở hoàn toàn, không cần đăng nhập) |
| **Mirror Hugging Face (500 ca lẻ)** | [`MedOtter/RibFrac2020`](https://huggingface.co/datasets/MedOtter/RibFrac2020) | 500 file lẻ `images/RibFrac{1..500}-image.nii.gz` + `train.jsonl` / `val.jsonl` (không có 160 ca test 501–660) | **CC BY-NC 4.0** (ungated) |

---

## 2. Phát hiện quan trọng đã kiểm chứng thực nghiệm (Chống lỗi đảo Trái/Phải & Orientation)

1. **Label encoding thực tế của tác giả RibSeg v2** *(đã kiểm chứng trên NIfTI RAS+ affine của 12 ca trải dài train/val/test VÀ đối chiếu mốc giải phẫu tim/gan trực tiếp trên ảnh CT `RibFrac1` + `RibFrac491`)*:
   - `0` = Background
   - **`1..12` = Xương sườn bên TRÁI bệnh nhân (`L1..L12`)**, từ trên xuống dưới (`RAS_x < 0`, `LPS_x > 0`, nửa lồng ngực chứa tim)
   - **`13..24` = Xương sườn bên PHẢI bệnh nhân (`R1..R12`)**, từ trên xuống dưới (`RAS_x > 0`, `LPS_x < 0`, nửa lồng ngực phía trên gan)
   - **Ánh xạ chuẩn sang 20 kênh RibMap-X (`R1..R10, L1..L10`)**:
     - Kênh `0..9` (`R1..R10`) $\leftarrow$ raw ID `13..22`
     - Kênh `10..19` (`L1..L10`) $\leftarrow$ raw ID `1..10`
     - Raw ID `11` (`L11`), `12` (`L12`), `23` (`R11`), `24` (`R12`) bị loại khỏi 20 kênh mục tiêu (không gom làm nhãn âm tính).
2. **Orientation không đồng nhất trong RibFrac**:
   - Đã kiểm tra NIfTI-1 header trên **đủ 660/660 ca** (`RibFrac1..500` qua metadata HF + `RibFrac501..660` qua HTTP Range header probe): **659/660 ca là `LPS`**, **1 ca duy nhất là `RAS` (`RibFrac491`)**! Nếu không chuẩn hóa theo NIfTI affine về **LPS**, `RibFrac491` sẽ bị xoay ngược 180° cả trục Trái–Phải và Trước–Sau.
   - `ribseg_data.py` tự động từ chối file thiếu `sform/qform`, chuẩn hóa cả CT và label theo affine sang **LPS** chuẩn (`aff2axcodes == ('L', 'P', 'S')`), bảo toàn tọa độ vật lý RAS/LPS đến độ chính xác $10^{-6}$ mm, kiểm tra khoảng cách Trái/Phải cả tổng thể lẫn từng cặp xương `(R_k, L_k)`, và phát hiện sớm ảnh hằng/nhiễu hoặc lệch mask vào mô mềm.
3. **Các ca lỗi / cắt cụt đã được ghi nhận và loại tự động (QA = `excluded`, 13/660 ca)**:
   - **Mất nhãn hoàn toàn (toàn 0)**: `RibFrac452`, `RibFrac485`, `RibFrac490`.
   - **Tác giả xác nhận sai nhãn (`label wrong`)**: `RibFrac462`, `RibFrac471`, `RibFrac487`.
   - **CT chỉ quét một phần phổi (thiếu đa số xương / `Z < 180 mm`)**: `RibFrac446`, `RibFrac448`, `RibFrac461`, `RibFrac474`, `RibFrac540`, `RibFrac570` (`Z = 179.1 mm`, thiếu `R9, R10, L9, L10`), `RibFrac652`.
   - **Ca chỉ thiếu xương sườn tự do 11–12** (ví dụ `RibFrac300`): vẫn đủ 20/20 xương mục tiêu `R1..R10, L1..L10` $\rightarrow$ **`QA = valid`**.

---

## 3. Ba cách lấy / dùng dataset KHÔNG tải 78 GB về máy cá nhân

### Cách 1 (Khuyên dùng nhất cho training S1) — Kéo thẳng lên HPC-UIT `/datastore/` (không giải nén)

Trên **HPC-UIT** (băng thông trung tâm dữ liệu cao, lưu trên `/datastore/`, tuyệt đối không lưu vào `/home/`), `ribseg_data.py` đọc `.nii.gz` **trực tiếp từ bên trong file `.zip`**, không cần giải nén gấp đôi dung lượng:

```bash
ssh <username>@hpc.uit.edu.vn
cd /datastore/$USER/vixray/ribmap-x

# Tải trực tiếp RibSeg v2 (580 MB) + 4 file RibFrac ZIP (77.8 GB) vào /datastore/ kèm kiểm tra MD5
bash scripts/fetch_ribseg_cloud.sh --target /datastore/$USER/vixray/data/ribseg_v2

# Chạy kiểm kê full-volume 660 CT & khóa/bảo toàn split (không cần giải nén!)
# Thêm --reuse-existing-split nếu muốn giữ nguyên split v1 đã khóa và chỉ cập nhật CT manifest
python3 scripts/inspect_ribseg.py \
  --ct-source /datastore/$USER/vixray/data/ribseg_v2/ribfrac-train-images-1.zip \
              /datastore/$USER/vixray/data/ribseg_v2/ribfrac-train-images-2.zip \
              /datastore/$USER/vixray/data/ribseg_v2/ribfrac-val-images.zip \
              /datastore/$USER/vixray/data/ribseg_v2/ribfrac-test-images.zip \
  --seg-source /datastore/$USER/vixray/data/ribseg_v2/ribseg_v2.zip \
  --author-errata-csv /datastore/$USER/vixray/data/ribseg_v2/ribseg_v2_description.csv \
  --split-out data/splits/ribseg_ct_v1.json \
  --manifest-out data/processed/ribseg_ct_manifest.json \
  --qa-samples 10
```

### Cách 2 (0 GB ổ cứng máy cá nhân — Stream qua HTTP Range / Hugging Face API)

Dùng ngay trên máy cá nhân hoặc bất kỳ môi trường nào để audit, kiểm tra trực quan 10 ca QC (Task 2), hoặc render DRR theo từng ca mà **chỉ tải từng file CT đang xử lý vào RAM rồi giải phóng**:

```bash
# Kiểm kê đủ 660 ca từ Zenodo/GDrive TOC + NIfTI header probe (~800 KB) + stream đầy đủ 8 ca đại diện vào RAM để QC & xuất overlay PNG
python scripts/inspect_ribseg.py \
  --remote \
  --sample-ids RibFrac1 RibFrac10 RibFrac300 RibFrac421 RibFrac491 RibFrac471 RibFrac501 RibFrac570 \
  --split-out data/splits/ribseg_ct_v1.json \
  --manifest-out data/processed/ribseg_ct_manifest.json \
  --qa-overlays-dir outputs/ribseg_qa

# Xác minh toàn vẹn cả split manifest lẫn CT manifest (read-only)
python scripts/inspect_ribseg.py \
  --verify-split data/splits/ribseg_ct_v1.json \
  --verify-manifest data/processed/ribseg_ct_manifest.json
```

Hoặc dùng trực tiếp API Python trong Task 2 (stream từng ca CT + nhãn):

```python
from ribmapx.drr import (
    RIBFRAC_ZENODO_RECORDS,
    RIBSEG_V2_GDRIVE_URL,
    CompositeNiftiSource,
    RemoteHuggingFaceCTSource,
    RemoteZipNiftiSource,
    load_ct_and_rib_masks,
)

seg_src = RemoteZipNiftiSource(RIBSEG_V2_GDRIVE_URL, suffix_filter=".nii.gz")
ct_src = RemoteHuggingFaceCTSource()  # RibFrac1..500 trực tiếp từng file lẻ
# Hoặc đủ 660 ca qua Zenodo HTTP Range:
# ct_src = CompositeNiftiSource([RemoteZipNiftiSource(r["url"]) for r in RIBFRAC_ZENODO_RECORDS])

vol = load_ct_and_rib_masks(ct_src, seg_src, "RibFrac491")
print(vol.orientation, vol.ct_lps.shape, vol.spacing_lps, vol.valid_channels.sum())
```

### Cách 3 — Kéo thẳng về Google Drive qua Google Colab (không qua máy cá nhân)

Nếu bạn muốn lưu trên Google Drive (cần Drive đủ ~80 GB cho raw CT, **hoặc chỉ ~2 GB nếu render thẳng DRR trên Colab rồi xóa CT tạm ở `/tmp`**):

```python
# Chạy trên Google Colab (0 MB tải về máy cá nhân)
from google.colab import drive
drive.mount("/content/drive")

# Kéo trực tiếp RibSeg v2 (580 MB) + 1 subset (hoặc all) thẳng sang Google Drive:
!git clone https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x.git /content/ribmap-x
!bash /content/ribmap-x/scripts/fetch_ribseg_cloud.sh \
    --target /content/drive/MyDrive/ribmapx_data/ribseg_v2 \
    --subset val   # Đổi thành 'all' nếu Drive có >= 85 GB trống; hoặc '--labels-only' để stream CT rồi chỉ lưu DRR 2D (~2 GB)!
```

---

## 4. API bàn giao chính thức cho Task 2 (PA-like DRR Renderer)

Task 2 nạp CT và 20 nhãn xương sườn bằng **cùng một API thống nhất** (không cần đoán orientation, thứ tự kênh, hay partition):

```python
import json
from pathlib import Path
from ribmapx.drr import (
    RibSegCTDataset,
    open_local_sources,
    assign_drr_views_to_split,
    verify_no_ct_split_leakage,
)

ct_source = open_local_sources([
    "data/raw/ribfrac/ribfrac-train-images-1.zip",
    "data/raw/ribfrac/ribfrac-train-images-2.zip",
    "data/raw/ribfrac/ribfrac-val-images.zip",
    "data/raw/ribfrac/ribfrac-test-images.zip",
])
seg_source = open_local_sources("data/raw/ribseg_v2.zip")
split_manifest = json.loads(Path("data/splits/ribseg_ct_v1.json").read_text(encoding="utf-8"))
ct_manifest = json.loads(Path("data/processed/ribseg_ct_manifest.json").read_text(encoding="utf-8"))

train_ds = RibSegCTDataset(ct_source, seg_source, split_manifest, "train", ct_manifest=ct_manifest)
val_ds = RibSegCTDataset(ct_source, seg_source, split_manifest, "val", ct_manifest=ct_manifest)

vol = train_ds[0]
# vol.ct_lps:        float32 (Nx, Ny, Nz) Hounsfield Units, canonical LPS
# vol.label_map_lps: uint8   (Nx, Ny, Nz) 0=bg/ignored, 1..10=R1..R10, 11..20=L1..L10
# vol.valid_channels: bool   (20,)        True iff rib channel exists in 3D GT
# vol.spacing_lps:   tuple   (dx_L, dy_P, dz_S) in mm
# vol.affine_ras / vol.affine_lps: exact 4x4 float64 affines
# vol.iter_rib_masks(): yields (channel_idx, label_name, bool_3d_mask) with O(1) memory
# vol.rib_masks_20ch(): returns stacked (20, Nx, Ny, Nz) uint8 binary volume
print(vol.pa_projection_contract())
```

### Hợp đồng tọa độ LPS cho PA Projection (Task 2)
- **Trục 0 (`L`, `0 → Nx-1`)**: từ **Phải bệnh nhân → Trái bệnh nhân** $\Rightarrow$ khớp trực tiếp từ **Trái ảnh → Phải ảnh** trên phim PA X-quang ngực (`R1..R10` bên trái ảnh, `L1..L10` + bóng tim bên phải ảnh).
- **Trục 1 (`P`, `0 → Ny-1`)**: từ **Trước (Anterior, detector)** → **Sau (Posterior, nguồn tia X)** $\Rightarrow$ chùm tia PA đi theo chiều `-axis_1` (từ Posterior về Anterior).
- **Trục 2 (`S`, `0 → Nz-1`)**: từ **Dưới (Inferior)** → **Trên (Superior)** $\Rightarrow$ hàng ảnh 2D từ trên xuống dưới là `Superior → Inferior` (lật trục 2 khi rasterize).

---

## 5. Task 2 — Hiệu chuẩn Camera PA, Render DRR & Dataset 20 Kênh cho S1

### 5.1. Tham số Camera PA đã hiệu chuẩn thực nghiệm & khóa (`configs/drr/pa_calibrated_v1.yaml`)

Hiệu chuẩn thực nghiệm được chạy hoàn toàn trên 6 ca CT RibSeg v2 đa dạng cực trị (`RibFrac1`, `RibFrac138`, `RibFrac147`, `RibFrac164`, `RibFrac491`, `RibFrac639`) qua stream RAM-only — **tuyệt đối không chạm tới 49 ảnh holdout VinDr-RibCXR** (tuân thủ Protocol v1.1 §2 & §3.2):

| Tham số | Giá trị đã khóa | Căn cứ hiệu chuẩn thực nghiệm |
|---|---|---|
| `projection_mode` | `perspective_pa` | Chùm tia nón Posterior → Anterior; phóng đại xương trước `1.049–1.069×`, xương sau `1.187–1.213×` (khớp hình học X-quang ngực PA đứng lâm sàng) |
| `centering_mode` | `ribcage_center` | Bắt buộc: `volume_center` cắt mất `R1, L1` trên CT ngực–bụng cao (`RibFrac138`, `Z=586 mm`, tâm volume lệch tâm khung sườn 93 mm) |
| `sdd_mm` (SID) | `1800.0 mm` | Khoảng cách tiêu chuẩn lâm sàng 1.8 m cho X-quang ngực đứng PA |
| `sod_mm` / `odd_mm` | `1600.0 mm` / `200.0 mm` | Độ phóng đại tâm `M = 1.125×`; khoảng hở xương sườn trước tới detector `84.3–116.3 mm` (ngay cả trên CT FOV 500 mm) |
| `detector_size_mm` | `460.0 × 460.0 mm` | Pixel pitch `0.8984 mm/px` tại `512×512`; bao trọn 100% khung sườn (`242–317 mm` ngang, `226–390 mm` cao), **0 xương bị cắt biên** trên toàn bộ 12 ca pilot |
| `ray_step_mm` ($\Delta t$) | `1.0 mm` | Sai số L2 tương đối của DRR chỉ **`0.056%`** và Macro Dice 20 kênh **`0.9968`** so với mốc mịn `0.5 mm` ở tốc độ gấp ~2× |
| `hu_min` / `hu_max` / $\mu_{\text{water}}$ | `-1000` / `2000 HU` / `0.02 mm⁻¹` | Định luật Beer-Lambert $P(u,v) = \int \mu(s)\,ds = -\ln(I/I_0)$ (MONOCHROME2: xương sáng, phổi tối) |
| `mask_hit_threshold_mm` | `0.5 mm` | Ngưỡng chiều dài đoạn giao tia–xương vật lý chiếu đồng bộ 20 kênh nhị phân độc lập (KHÔNG dùng argmax) |
| `camera_config_sha256` | `b1c5a7bc029d69f1...11452a6` | Khóa cứng trong `configs/drr/pa_calibrated_v1.yaml` và mọi `drr_manifest.json` |

### 5.2. Kết quả nghiệm thu Pilot QC 12 ca CT đa dạng (Protocol v1.1 §3.4 — trước khi sinh hàng loạt)

Đã stream, render, xuất dữ liệu (`data/processed/drr_pa_pilot_v1/`) và kiểm tra trực quan toàn bộ 12 ảnh overlay 4 khung (`outputs/drr_qa/`):

- **Kết quả tổng hợp:** **12/12 ca `QA = VALID`** (8 `train` + 4 `val`), **20/20 xương sườn** trên mọi ca, **0 xương rơi**, **0 xương chạm biên**, **0 cảnh báo**.
- **Độ phủ & hướng PA:** Độ phủ ngang `59.8%–78.5%`, dọc `57.6%–95.1%`; khoảng cách Trái–Phải `171.6–255.9 px` (kể cả ca RAS gốc `RibFrac491` sau chuẩn hóa LPS); bóng tim và vòm hoành trái nằm đúng phía bên phải ảnh.
- **Bảo toàn chồng lấp giải phẫu:** `18.3%–37.3%` pixel vùng xương có $\ge 2$ xương sườn chồng lên nhau (`9,024–22,273 px/ảnh`, tối đa 3 xương chồng đồng thời) — được lưu nguyên vẹn trong tensor `[20, 512, 512]` `.npz`.
- **Dung lượng thực tế:** 12 ca DRR (PNG 16-bit lossless + 20-ch `.npz`) chỉ tốn **`3.89 MB`** (~332 KB/ca) $\Rightarrow$ **toàn bộ 647 ca CT hợp lệ sau khi render chỉ tốn ~215 MB** (nhẹ hơn ~360× so với 78 GB CT 3D gốc!).

### 5.3. Lệnh chạy Bulk DRR theo Phương án 3 (Khuyên dùng: API Stream + Temp Node Tính Toán)

#### A. Phương án 3 trên UIT-HPC (0 GB CT trên `/datastore/`, tự dọn temp node sau khi xong)

`scripts/run_hpc_drr.sh` mặc định chạy ở chế độ **`DATA_MODE=stream_tmp`** (Phương án 3):
- Khi job Slurm chạy, `scripts/stage_hpc_dataset_tmp.sh` chỉ tải **~580 MiB** `ribseg_v2.zip` + `ribseg_v2_description.csv` vào temp cục bộ của compute node (`$SLURM_TMPDIR` hoặc `/tmp/ribmapx_drr_...`).
- Từng CT RibFrac được stream trực tiếp qua Hugging Face / Zenodo HTTP Range vào RAM để render PA DRR rồi giải phóng ngay — **0 GB CT 3D gốc trên `/datastore/`** và **0 GB tồn đọng ở `/home/`**.
- Khi job kết thúc (hoặc bị hủy/`trap EXIT INT TERM`), toàn bộ thư mục temp trên node tính toán được tự động xóa sạch.
- Dữ liệu xuất ra chỉ là **~215 MB** ảnh DRR 2D + 20-ch `.npz` (dạng thư mục hoặc gói 1 file `.tar.gz` duy nhất).

```bash
# Kiểm tra kết nối HTTPS ra Hugging Face / Zenodo (trên compute node hoặc trước khi submit)
bash scripts/stage_hpc_dataset_tmp.sh --mode check-net

# 1. Chạy 1 GPU job duy nhất (mặc định DATA_MODE=stream_tmp, có --resume + checkpoint mỗi 10 ca):
sbatch scripts/run_hpc_drr.sh

# 2. Hoặc chạy song song tối đa 3 shard (tuân thủ giới hạn max 3 job chạy đồng thời của UIT-HPC):
sbatch --array=0-2 scripts/run_hpc_drr.sh
bash scripts/run_hpc_drr.sh --merge-only 3

# 3. Tùy chọn đóng gói thành 1 file .tar.gz duy nhất (~215 MB) và tự xóa thư mục DRR rời trong temp:
EPHEMERAL_OUTPUT=1 DRR_ARCHIVE_OUT=/datastore/$USER/vixray/data/drr_pa_v1.tar.gz \
    sbatch scripts/run_hpc_drr.sh

# 4. Tùy chọn tải đủ 78 GB ZIP vào node /tmp nếu node có >= 90 GB trống rồi tự xóa sau khi render:
DATA_MODE=stage_tmp sbatch scripts/run_hpc_drr.sh
```

> **Fallback nếu compute node UIT-HPC bị chặn Internet outbound (`check-net` báo lỗi):**
> Tải `ribseg_v2.zip` + 4 file RibFrac ZIP (hoặc chỉ file `drr_pa_v1.tar.gz` ~215 MB render từ Colab) tại login/DTN vào `/datastore/$USER/vixray/data/`, rồi chạy với `DATA_MODE=local_datastore sbatch scripts/run_hpc_drr.sh`.

#### B. Staging Dataset vào Temp Node khi Huấn luyện (`SEG-S1` Pretrain & Fine-tune)

Để không giữ dữ liệu giải nén trên `/datastore/` chung trong lúc huấn luyện, job Slurm training gọi `scripts/stage_hpc_dataset_tmp.sh` để kéo `drr_pa_v1.tar.gz` (~215 MB) và/hoặc `Data.zip`/`Annotations.zip` của VinDr (~2.5 GB) vào `$JOB_TMP` trên node tính toán, xác minh SHA-256 trước khi train, chỉ ghi checkpoints/logs về `/datastore/`, và tự xóa `$JOB_TMP` khi xong:

```bash
NODE_TMP="${SLURM_TMPDIR:-/tmp}/ribmapx_train_${USER}_${SLURM_JOB_ID:-$$}"
trap 'bash scripts/stage_hpc_dataset_tmp.sh --mode cleanup --dest "${NODE_TMP}" || true' EXIT INT TERM

# 1. Stage & verify SHA-256 cho bộ PA DRR (~215 MB) vào temp của compute node:
bash scripts/stage_hpc_dataset_tmp.sh \
    --mode drr-archive \
    --source /datastore/$USER/vixray/data/drr_pa_v1.tar.gz \
    --split-manifest data/splits/ribseg_ct_v1.json \
    --verify-checksums \
    --dest "${NODE_TMP}"

# 2. (Giai đoạn fine-tune S1) Stage & verify VinDr-RibCXR (~2.5 GB) vào node temp:
bash scripts/stage_hpc_dataset_tmp.sh \
    --mode vindr \
    --images-source /datastore/$USER/vixray/data/Data.zip \
    --annotations-source /datastore/$USER/vixray/data/Annotations.zip \
    --dest "${NODE_TMP}"

# Train đọc từ ${NODE_TMP}/drr_pa_v1 và ${NODE_TMP}/vindr; checkpoint vẫn lưu vào /datastore/.../experiments/runs/
```

#### B. Trên Google Colab + Google Drive (0 GB trên máy cá nhân, chỉ lưu ~215 MB DRR lên Drive!)

Không cần lưu 78 GB CT lên Drive! Stream từng CT qua `--remote` vào RAM trên Colab GPU, render rồi ghi thẳng ~215 MB DRR vào Google Drive (an toàn nếu Colab ngắt nhờ `--resume` + `--checkpoint-every 10`):

```python
from google.colab import drive
drive.mount("/content/drive")

!git clone https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x.git /content/ribmap-x
%cd /content/ribmap-x
!pip install -q -e .

# Bước 1 (nếu chưa copy data/splits/ribseg_ct_v1.json lên Drive/Colab — vì /data/ là Git-ignored):
# Tái tạo đúng split bất biến seed 42 (SHA-256 96c4b038...) trực tiếp từ remote metadata (~30 giây, 0 GB)
!python scripts/inspect_ribseg.py \
    --remote \
    --sample-ids RibFrac1 \
    --split-out data/splits/ribseg_ct_v1.json \
    --manifest-out data/processed/ribseg_ct_manifest.json \
    --qa-overlays-dir /tmp/ribseg_qa

# Bước 2: Render toàn bộ 647 CT trực tiếp vào Google Drive (~215 MB tổng cộng, 0 GB CT raw trên Drive/máy!)
!python scripts/render_drr_dataset.py \
    --remote \
    --camera-config configs/drr/pa_calibrated_v1.yaml \
    --split-manifest data/splits/ribseg_ct_v1.json \
    --ct-manifest data/processed/ribseg_ct_manifest.json \
    --output-dir /content/drive/MyDrive/ribmapx_data/drr_pa_v1 \
    --qa-overlays-dir /content/drive/MyDrive/ribmapx_data/drr_qa \
    --qa-overlays-limit 15 \
    --device auto \
    --checkpoint-every 10 \
    --resume
```

#### C. Kiểm tra toàn vẹn Manifest, Anti-Leakage và SHA-256 (Read-Only)

```bash
python scripts/render_drr_dataset.py \
    --verify-manifest data/processed/drr_pa_pilot_v1/drr_manifest.json \
    --split-manifest data/splits/ribseg_ct_v1.json \
    --verify-checksums
```

### 5.4. API nạp DRR Dataset cho huấn luyện SEG-S1 (100% Parity với S0)

```python
import json
from pathlib import Path
from torch.utils.data import DataLoader
from ribmapx.drr import DRRSegmentationDataset, collate_drr
from ribmapx.preprocessing.vindr import load_config

# Dùng cấu hình DRR pretraining đã khóa theo Protocol v1.1 §4 (preprocessing & augmentation đồng nhất 100% với s0.yaml)
cfg = load_config("configs/segmentation/s1_pretrain.yaml")
split_manifest = json.loads(Path("data/splits/ribseg_ct_v1.json").read_text(encoding="utf-8"))

train_ds = DRRSegmentationDataset(
    dataset_root="data/processed/drr_pa_v1",
    manifest="data/processed/drr_pa_v1/drr_manifest.json",
    config=cfg,
    split="train",
    split_manifest=split_manifest,
    verify_checksums=True,
)
val_ds = DRRSegmentationDataset(
    dataset_root="data/processed/drr_pa_v1",
    manifest="data/processed/drr_pa_v1/drr_manifest.json",
    config=cfg,
    split="val",
    split_manifest=split_manifest,
    verify_checksums=True,
)

train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_drr)
# Trả về đúng contract Trainer S0/S1: image [B,3,512,512], masks [B,20,512,512], valid_channels [B,20]
```

---

### 5.5. Kết quả nghiệm thu thực tế 647 CT trên UIT-HPC NVIDIA H200 (Job `198225`) & Hướng dẫn Bàn giao

Toàn bộ 647 CT hợp lệ đã được stream, render, hậu kiểm QA 2D và đóng gói trên node **`h200node01` (`NVIDIA H200 MIG 1g.18gb`)**:

- **Trạng thái Job `198225`:** `SUCCEEDED` (`exit_code = 0`, commit `9313bcd75bc9670b6f8e8942b457292e716fc68e`).
- **CUDA vs CPU Deterministic Parity:** `max_abs_diff = 7.00e-07`, `cuda_vs_det_diff = 0.0`, `mask_macro_dice = 1.0`, `masks_exact_cuda_vs_det = True`.
- **Thống kê Split & Anti-Leakage:**
  - Tổng catalog: `660` CT (`659 LPS`, `1 RAS` = `RibFrac491` đã chuẩn hóa về `LPS`).
  - Loại trừ ở Task 1 (3D CT QA / Author Errata): `13` CT (`RibFrac446, 448, 452, 461, 462, 471, 474, 485, 487, 490, 540, 570, 652`).
  - Đưa vào render Task 2: `647` CT (`517 train`, `130 val`).
  - `core_partitions_sha256` (bất biến theo `seed=42`, `partitions`, `excluded_ids`): `a92c523264cb1f9aba4a7b6a1249262f367b26f7f36e39499c94d6f3a6e8241b`.
  - `ct_split_sha256` (kèm đối chiếu `vindr_ribcxr_real_v1.json`, `overlaps = 0`): `c6d48e849383e277b4e3da1ac0932c4f9bfe871c7c7e0710cd00c6863584e1d4`.
- **Thống kê 2D PA DRR Dataset (`drr_pa_v1`):**
  - Tổng số ca đã render: `647 / 647` (`mean = 1.775 s/CT`, tổng dung lượng `227.66 MB`).
  - Đạt chuẩn `QA = VALID`: **`646 / 647` ca (`99.85%`)** — gồm **`516` mẫu `train`** và **`130` mẫu `val`**.
  - Bị bộ lọc 2D QA tự động loại (`QA = EXCLUDED`): **`1` ca** (`RIBSEG-0439_pa_00` / `RibFrac439`, lý do `dropped_3d_ribs_in_projection` do mảnh nhãn `R4` dị biệt sát trung thất).
  - Bảo toàn chồng lấp xương sườn trên 20 kênh độc lập: trung bình **`14,262.2 px` / ảnh (`27.15%` diện tích xương)**, tối thiểu `4,729 px`.
  - `drr_manifest_sha256`: `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b` (`file_checksums_verified = True`).
  - Bản nén `.tar.gz`: `drr_pa_v1.tar.gz` (**`224.38 MB`**, `sha256 = 15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685`).

#### Quy trình giải nén & sử dụng gói dữ liệu bàn giao (dành cho thành viên không dùng chung HPC cũ)

Vì GitHub không lưu ảnh y tế và thư mục `/data/` (theo `.gitignore` và `AGENTS.md`), người nhận bàn giao chỉ cần kéo nhánh `main` về và nhận gói dữ liệu **`drr_pa_v1.tar.gz` (`224.38 MB`) + `ribseg_ct_v1.json` + `ribseg_ct_manifest.json`** (qua Google Drive / OneDrive), sau đó đặt vào cây thư mục local hoặc HPC/Colab của mình:

```bash
# 1. Giải nén bộ DRR 2D (~224 MB) vào data/processed/drr_pa_v1
mkdir -p data/processed/drr_pa_v1 data/splits
tar -xzf drr_pa_v1.tar.gz -C data/processed/drr_pa_v1

# 2. Đặt ribseg_ct_v1.json vào data/splits/ và ribseg_ct_manifest.json vào data/processed/
#    rồi chạy kiểm tra toàn vẹn SHA-256 của toàn bộ 647 ảnh PNG + 647 mask NPZ:
python scripts/render_drr_dataset.py \
    --verify-manifest data/processed/drr_pa_v1/drr_manifest.json \
    --split-manifest data/splits/ribseg_ct_v1.json \
    --verify-checksums
```

