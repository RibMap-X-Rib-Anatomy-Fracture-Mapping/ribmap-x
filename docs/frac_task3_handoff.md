# FRAC-03 · Detector gãy xương sườn với X-Raydar

- **Trạng thái**: dữ liệu X-Raydar train/val đã kiểm tra tại máy phát triển. Có thể nộp F0 trên UIT-HPC. F1-PROJECTED cần nhãn DRR chiếu tự động. F1 có nhãn DRR do người đọc kiểm tra cần bản phát hành FRAC-02 đã duyệt.
- **Giao thức**: [FRAC-XRAYDAR-v1](RibMap-X_experiment_protocol.md#frac-xraydar-v1--det-f0), [kiến trúc](frac03_design.md), [phê duyệt dataset](../configs/detection/approval.json).
- **Bên tiếp nhận**: nhóm chạy UIT-HPC, FRAC-02 và FRAC-04. Đối chiếu [nguồn CT](frac_task1_handoff.md) và [nhãn DRR](frac_task2_handoff.md).

## 1. Dữ liệu thật và phạm vi kết quả

F0 học trực tiếp trên X-Raydar từ trọng số COCO. F1 học trước trên DRR RibFrac rồi fine-tune trên chính tập X-Raydar của F0. Detector dùng Faster R-CNN ResNet-50 FPN v2, một lớp `rib_fracture`, khung ảnh 2048 px và seed 42. Nhánh phân đoạn S0/S1 tiếp tục dùng bộ ảnh và giao thức của riêng nhánh đó.

Nguồn có 979 ảnh, trong đó 140 ảnh đồng thuận dương. Sau kiểm kê, 78 ảnh có box từ một người đọc, 18 ảnh có ít nhất một cặp box của hai người đọc đạt IoU ≥ 0,30, và 44 ảnh dương có hai người đọc nhưng thiếu cặp box đạt ngưỡng. Giữ 44 ảnh đó ngoài các tập. Cặp box được ghép một-một và dùng trung bình tọa độ. Vùng chưa ghép được đánh dấu ignore nếu ảnh có ít nhất một khung ghép. Mã băm PNG nguồn là duy nhất trong 979 mục. File phát hành không có mã bệnh nhân. Đánh giá là ở cấp ảnh. [Dataset card](https://huggingface.co/datasets/dnamodel/xraydar-multimodal) · [Trang dự án](https://x-raydar.info/).

| Tập | Ảnh | Ảnh dương | Ảnh âm | Box dương | Vùng ignore |
|---|---:|---:|---:|---:|---:|
| Train | 598 | 61 | 537 | 76 | 10 |
| Validation | 149 | 15 | 134 | 23 | 4 |
| Test giữ riêng | 188 | 20 | 168 | Giữ riêng | Giữ riêng |

## 2. Khóa dữ liệu và đầu ra ngoài Git

| Mục | Giá trị |
|---|---|
| Revision Hugging Face | `ef4ba6ff8cbaca02d835b51a10380e31ba3250fa` |
| SHA-256 `annotations.jsonl` | `2b7e09d306320b63c9b8cb43d22e49343b8a1a6520addef5a6ddba84e0f071fd` |
| SHA-256 kế hoạch | `73c0feb4fa41814a2c53f15febec480029dd024b2e02ca917b75676c0abe1ac4` |
| SHA-256 thành viên các split | `e99dc2522bfbbb1ca5db799eec77578d115d61e22bdd142ad3084b9d90193823` |
| SHA-256 manifest hoàn chỉnh | `7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635` |
| Đầu ra mặc định trên HPC | `/datastore/khanhnd/vixray/data/fracture/releases/xraydar_v1.json` |
| Dung lượng PNG train và validation | 2.114.685.670 byte, lưu vào scratch của node khi chạy |
| COCO_V1 | SHA-256 `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf` trong `$TORCH_HOME/hub/checkpoints/` |

`xraydar.py` tạo kế hoạch seed 42 trước khi tải ảnh, kiểm tra SHA-256 từng PNG và giữ báo cáo văn bản ngoài manifest. `release.py` xác minh geometry, các mã băm nguồn và danh sách thành viên trên đường nạp train. `data.py` đưa ảnh xám vào tensor `[3, 2048, 2048]`, giữ tỉ lệ khi resize, rồi đồng bộ khung dương và ignore. `scripts/train_fracture.py --stage-xraydar` sinh manifest nếu chưa có, sau đó train với cùng thư mục scratch vừa tải. Khi resume, job đối chiếu cùng manifest và nạp lại các ảnh từ nguồn nếu chạy trên node mới.

## 3. Lệnh UIT-HPC

Từ login node, chạy trong checkout `/datastore/khanhnd/vixray/ribmap-x-frac`. Lệnh F0 đầu tiên tự tạo manifest rồi train trong cùng job. Chỉ PNG train/validation đi vào scratch. Phần bền vững gồm manifest, log và checkpoint trong vùng dự án. Có thể đặt `XRAYDAR_ROOT` nếu đã có thư mục ảnh PNG gốc được cấp quyền, hoặc `XRAYDAR_RELEASE` để chọn đường dẫn manifest tương đương. `MODE=prepare` tạo riêng manifest khi cần chạy kiểm tra dữ liệu trước.

```bash
cd /datastore/khanhnd/vixray/ribmap-x-frac
git switch main && git pull --ff-only origin main
MODE=train CONDITION=F0 bash scripts/run_hpc_fracture.sh
```

Run F0 mặc định là `experiments/runs/XRAYDAR-DET-F0-42-001/`. Job `.err` in tiến độ `X-Raydar staged 747/747 PNGs` khi nạp đủ ảnh. Log train tiếp tục ghi epoch và chỉ số validation.

`MODE=full-f1` nộp **một job**. Runner dùng lại `detector_projected.json` nếu đã có. Khi chưa có nhãn và không đặt `RIBFRAC_ROOT`, job tải đúng 489 CT RibFrac train/validation cùng nhãn vào scratch của node, ghép với bộ PA S1 đã có rồi chiếu nhãn. Tiếp đó, pipeline pretrain trên DRR, chọn `pretrain/best.pt` theo FROC validation và dùng checkpoint này để khởi tạo fine-tune trên X-Raydar. [Nguồn CT, nhãn và mã băm](frac_task2_handoff.md#8-tải-nguồn-và-tạo-nhãn-tự-động-trên-uit-hpc).

```bash
MODE=full-f1 bash scripts/run_hpc_fracture.sh
```

Run mặc định là `experiments/runs/XRAYDAR-DET-F1-PROJECTED-42-001/`. `DRR_ROOT` mặc định trỏ tới `/datastore/khanhnd/vixray/data/drr_pa_v1`, có manifest và thư mục `images/`, `masks/` đã giải nén. Chỉ đặt `RIBFRAC_ROOT` khi muốn dùng kho CT và mask đã giải nén. Có thể đặt `RIBSEG_ARCHIVE` để dùng lại ZIP RibSeg hợp lệ. Lượt tải từ xa cần khoảng 58 GiB scratch và HTTPS từ compute node tới Hugging Face, Zenodo và Google Drive nếu phải tải ZIP RibSeg. Giữ manifest nhãn trong `data/fracture/releases/drr_projected`, CT gốc ở scratch. Khi chạy tiếp trên cùng phiên bản code và cùng môi trường Slurm, đặt `RESUME=1 SEQ=<số cũ> MODE=full-f1`. Pipeline kiểm tra lại nguồn và cấu hình của checkpoint. `MODE=train CONDITION=F1` với release đã duyệt độc lập sẽ dùng `DRR_RELEASE` chuẩn và trạng thái DRR trong `approval.json`.

## 4. Kiểm tra và phân tích

Máy phát triển đã tải 747 PNG từ revision khóa, xác minh kích thước file và SHA-256 từng ảnh, mở PNG, kiểm tra tất cả tọa độ qua loader, phát hành manifest với SHA-256 ở mục 2 và nạp một ảnh dương thật vào dataloader ở 2048 px. Toàn bộ 355 kiểm thử đã qua, cùng Ruff và kiểm tra cú pháp Bash. Lượt này chưa chạy optimizer trên dữ liệu X-Raydar. Tập dành cho test chỉ có metadata ID, SHA PNG và nhóm nhãn trong danh sách, không tải pixel trong bước này.

Sau khi thêm `MODE=full-f1`, toàn suite đạt 359 kiểm thử. Kiểm thử Slurm giả lập xác nhận chỉ một job được nộp và cả hai đường dùng lại hoặc tạo manifest DRR đều chuyển sang lệnh train F1. Ruff và cú pháp Bash đạt. Chưa chạy `MODE=full-f1` với CT RibFrac và GPU thật trên UIT-HPC.

Bản tự tải CT và nhãn đạt 362 kiểm thử. Pilot dữ liệu thật đã đi từ tải nguồn đến tạo và nạp `detector_projected.json` cho 8 CT. [Chi tiết nguồn và kết quả xác minh](frac_task2_handoff.md#8-tải-nguồn-và-tạo-nhãn-tự-động-trên-uit-hpc). F0 X-Raydar job 477771 đã hoàn tất 49 epoch và chọn epoch 28 theo FROC, với FROC trung bình 0,08075 trên validation. Chưa có kết quả F1 UIT-HPC để so với mốc này.

Ở khung đầu vào 2048, tính kích thước box bằng căn bậc hai của diện tích sau resize giữ tỷ lệ. Box nhỏ nhất và trung vị lần lượt là 56,0 và 162,3 px trong train, 95,4 và 149,7 px trong validation. Cả 23 box validation đều ở ngoài các nhóm dưới 32 px. Đây là kích thước vùng đánh dấu. Chiều dài hoặc bề rộng của đường gãy có thể nhỏ hơn vùng đó. Vì mỗi box chiếm khoảng 4,35 điểm phần trăm recall theo ổ gãy, báo cáo kết quả như so sánh thăm dò và giữ giới hạn đánh giá cấp ảnh do thiếu mã bệnh nhân. [CLAIM 2024](https://github.com/RSNA/CLAIM/blob/main/claim_full.md).

1. Nộp F0 và ghi job ID. Kiểm tra pha tải ảnh, manifest và epoch train đầu tiên.
2. Xác nhận đầu vào CT hoặc nhãn DRR ở [FRAC-02](frac_task2_handoff.md). Chạy F1-PROJECTED khi có bản phát hành phù hợp.
3. So sánh checkpoint trên cùng validation X-Raydar bằng `scripts/compare_fracture.py`. Báo cáo mAP, precision, recall, FROC, FP/ảnh và số ổ gãy nhỏ. Lưu ý validation có 23 box dương, báo cáo cả mẫu số khi nhận xét cải thiện.
4. Sau khi chốt mô hình và ngưỡng, đánh giá một lần trên test dự phòng với nhãn tương ứng. Protocol này chưa có kết quả test hoặc kết luận hiệu năng trên bệnh nhân độc lập.

### Chạy thử toàn tuyến bằng ảnh tổng hợp

Các đường dẫn dưới đây tính từ `experiments/runs/` trên máy phát triển. Chưa có URI chia sẻ. Đã kiểm tra SHA-256 của best và đối chiếu last với metadata. Không dùng các tệp này để khởi tạo lần huấn luyện chính thức.

| Đường dẫn | Byte | Giây/stage | SHA-256 của best.pt |
|---|---:|---:|---|
| `SMOKE-DET-F0-42-006/finetune/best.pt` | 173466506 | 73,609 | `c6aa585daa06409e80c1091242386e770a30b74ffb517d2fea977bfe1b6cf7a7` |
| `SMOKE-DET-F1-42-006/pretrain/best.pt` | 173466442 | 71,140 | `c21e47541916c8746cc7fa5150d298c271aeb2b5b2fb20f831b42efa22b26d02` |
| `SMOKE-DET-F1-42-006/finetune/best.pt` | 173466506 | 78,156 | `acf5cba5f6c8095f6a874bbe99841624fce700cd5483f45029fa87bd72043239` |
| `SMOKE-DET-F1-42-005/pretrain/best.pt` | 173472215 | 20,828 | `e5aa561cf375eed26f4cbc9641bc8ba7e14d683694e9a95db0f4ac599a749c8d` |
| `SMOKE-DET-F1-42-005/finetune/best.pt` | 173472279 | 2,625 | `e5cb6074f0d79f4a13a7afcf41e7d7d90be5d8c9d7e329cf0bef3d54cca724df` |

**006** dùng CPU, PyTorch 2.5.1, TorchVision 0.20.1, `OMP_NUM_THREADS=4`, ảnh 2048 và COCO. Mỗi stage chạy 1 epoch, 1 lần cập nhật AdamW. Lệnh so sánh trả `scope=synthetic_only`, `same_environment=true`, 2 ảnh validation với 5 box nhân tạo.

```bash
python scripts/train_fracture.py --full-smoke --device cpu --condition F0 --sequence 6 --workers 2
python scripts/train_fracture.py --full-smoke --device cpu --condition F1 --sequence 6 --workers 2
python scripts/compare_fracture.py experiments/runs/SMOKE-DET-F0-42-006 experiments/runs/SMOKE-DET-F1-42-006
```

**005** kiểm tra riêng CUDA trên RTX 5060, PyTorch 2.9.1+cu128, TorchVision 0.24.1+cu128 bằng `python scripts/train_fracture.py --condition F1 --smoke-test --device cuda --sequence 5`. Ảnh 128, mỗi stage 2 epoch, 4 cập nhật thành công và 0 bước bị bỏ qua. VRAM đỉnh pretrain 898.509.824 byte và fine-tune 1.070.701.056 byte. Lần 004 với scale 65.536 đã dừng vì tất cả bước bị bỏ qua. Scale đầu 256 khắc phục lỗi trong lần 005. Chưa đo VRAM và thông lượng ở 2048 trên GPU của trường.

## Xác minh smoke 2048 trên UIT-HPC

Đã đọc log job **470566**, run **`SMOKE-DET-F1-42-001`** ngày 2026-12-20. Chương trình báo `completed`. Log ghi nhận NVIDIA H200 MIG **2g.35gb**, Python 3.12.16, Torch 2.5.1+cu121 và TorchVision 0.20.1+cu121 trên commit `c13f2c164a59f0d06a1f83b5ca6af80981dc96d6`. Đã đối chiếu SHA cấu hình và SHA mã của 15 tệp với cây Git.

| Giai đoạn | Epoch | Cập nhật optimizer | Giây | VRAM đỉnh PyTorch cấp phát |
|---|---:|---:|---:|---:|
| Pretrain tổng hợp | 1 | 1 | 8,945 | 4,050 GiB |
| Fine-tune tổng hợp | 1 | 1 | 4,329 | 4,053 GiB |

Log stderr chỉ có hai dòng tiến độ epoch. Log stdout ghi SHA của cả best và last ở mỗi giai đoạn. Chưa có tệp checkpoint hoặc báo cáo `sacct` của job này trong bản tải về để đối chiếu độc lập. Nguồn `logs/frac03-470566.out` có SHA-256 `e40364bd1152360a4339e5d236989fa3faa7271df1003bc29518c73385fe6498`. Tệp `logs/frac03-470566.err` có SHA-256 `2627b1b0835d399bb37e1e346fec18c27bb456d1e07067625dbbbd8fa49087e0`. Các điểm validation thuộc ảnh tổng hợp. Giữ GPU này làm cấu hình HPC ban đầu khi dữ liệu thật được duyệt vì smoke đã chạy đủ hai giai đoạn ở 2048.
