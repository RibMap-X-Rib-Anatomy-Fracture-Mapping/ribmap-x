# FRAC-03 · Detector gãy xương sườn và huấn luyện F0/F1

| Mục | Bàn giao |
|---|---|
| Ngày và tác giả | 2026-12-20, Codex |
| Mã nguồn | `feat/fracture-det`, nền `origin/main` tại `c88572d00badf6be399148ac9a529cd0cbfff5ee`. |
| Giao thức | [v1.1 và phụ lục FRAC-01 v1](RibMap-X_experiment_protocol.md). Thiết kế FRAC-03 đã khóa trong mã. Phê duyệt chạy thật đang chờ. |
| Trạng thái | READY_FOR_HANDOFF cho phần triển khai. DET-F0 và DET-F1 trên dữ liệu nghiên cứu đều **BLOCKED**. |
| Đã đọc | AGENTS, registry, filepath, task1, s1_task1–3, s1_drr_hpc_run_report, eval_ablation, frac_task1, frac_task2, pipeline_handoff và roadmap. |
| Bên tiếp nhận | Nhóm duyệt dữ liệu, nhóm chạy UIT-HPC, sau đó FRAC-04 và tích hợp ứng dụng. |

## 1. Phạm vi và kết quả

Đã triển khai một detector Faster R-CNN ResNet-50 FPN v2 độc lập với segmentation. Đọc [căn cứ lựa chọn, kiểm tra hình học và quy tắc đánh giá](frac03_design.md) trước khi sửa cấu hình. Có loader, kiểm tra release, augmentation, train, validation, chọn checkpoint, resume theo epoch, so sánh và job Slurm.

Đã chạy smoke 2048 trên CPU và UIT-HPC. Log job 470566 xác nhận cả hai giai đoạn F1 tổng hợp hoàn tất trên H200 MIG 2g.35gb. Dữ liệu detector y khoa, huấn luyện thật và checkpoint phát hành vẫn chờ phê duyệt. Chưa hiệu chuẩn confidence, gán số sườn hay xuất ONNX. Giao diện 512 của viewer chưa nhận trực tiếp checkpoint này.

## 2. Bất biến và điều kiện mở gate

- Giữ nguyên protocol SEG, các tập test và seed 42. Không khởi tạo detector từ segmentation. F0 và F1 dùng cùng ảnh thật, cách lấy mẫu, mô hình, loss, training và validation. F1 chỉ chuyển tham số và buffer từ checkpoint tốt nhất của chính giai đoạn DRR trong run. Không chuyển optimizer và không khởi tạo từ F0.
- [FRAC-01](frac_task1_handoff.md) là bằng chứng kiểm kê. Giữ nguyên bundle lịch sử, kể cả trường `training_status=BLOCKED`. Lấy đúng manifest v1, không chia lại. Chỉ đọc tệp lịch sử để kiểm tra tính toàn vẹn và lấy dòng train/val. Không sử dụng annotation hoặc pixel test cho huấn luyện, chọn checkpoint hoặc tinh chỉnh. Cách chia dựa trên ID ảnh, chưa chứng minh độc lập theo bệnh nhân.
- [FRAC-02](frac_task2_handoff.md) chỉ chấp nhận bản phát hành `detector.json` v2 đã duyệt. Phải dùng `official_split` của RibFrac, kiểm tra `s1_split` riêng. Không dùng pilot, `manifest.json` ứng viên, nhãn hình học thô hoặc mask 20 xương làm GT gãy. Cần giữ ID ổ có mã loại -1, phân biệt ignore với âm tính.
- **Cơ chế phê duyệt được đề xuất trong mã**. Nhóm duyệt qua PR nâng phiên bản phần DET của protocol. [approval.json](../configs/detection/approval.json) lưu mã sửa đổi tại `protocol_amendment`, SHA-256 tệp protocol đã sửa và tệp cấu hình. Mã đọc tiêu đề Markdown đúng mẫu `## <mã sửa đổi> — DET-F0` và thêm tiêu đề tương ứng cho DET-F1 khi được duyệt. Điều kiện F0 bao gồm trạng thái APPROVED, DUA, xử lý ảnh trùng và xét duyệt nhãn, cùng SHA-256 tệp release thực. F1 yêu cầu toàn bộ điều kiện F0, duyệt độc lập bản DRR, ngưỡng mm đã khóa trên train và SHA-256 tệp release DRR. Không có cờ CLI vượt gate. Checksum phát hiện sai khác, quyền phê duyệt dựa trên review của nhóm.
- `--check-gate` chỉ kiểm tra quyết định. Khi chạy, loader kiểm tra lại tệp, manifest và các partition trước khi tải model. Không chép release nhạy cảm vào Git. Không ghi ID ảnh hoặc ghi chú reviewer trong báo cáo tổng hợp.

## 3. Tệp và hợp đồng API

| Tệp mới | Chức năng |
|---|---|
| [frac03.yaml](../configs/detection/frac03.yaml), [approval.json](../configs/detection/approval.json) | Cấu hình duy nhất và trạng thái phê duyệt tách rời. |
| [release.py](../src/ribmapx/detection/release.py) | `load_config()`, `approval(condition)`, `review_template(bundle, output)`, `load_real(bundle, release, root, expected)`, `load_drr(release, root, gate)`. |
| [real_staging.py](../src/ribmapx/detection/real_staging.py), [kaggle_source.py](../src/ribmapx/detection/kaggle_source.py) | `stage_training_data` và `stage_review_data` đưa các DICOM được chọn vào scratch riêng trên node Slurm. Nguồn Kaggle dùng ZIP của cuộc thi theo mặc định. |
| [data.py](../src/ribmapx/detection/data.py) | `FractureDataset(samples, split, config)`, `make_loader(dataset, workers=0)`, `prepare`, `restore`, `EpochSampler`. |
| [model.py](../src/ribmapx/detection/model.py) | `FractureDetector(config, pretrained=True)`, `ReviewedRPN`, `ReviewedRoIHeads`, mask bỏ qua mẫu nền. |
| [fracture.py](../src/ribmapx/evaluation/fracture.py) | `evaluate_detections(predictions, targets, evaluation)`. Mỗi target có boxes, ignore_boxes và size_px. |
| [trainer.py](../src/ribmapx/detection/trainer.py), [pipeline.py](../src/ribmapx/detection/pipeline.py) | `train_epoch`, `validate`, `fit`, `load_state`, `run_pipeline(condition, sequence, ...)`. |
| [train_fracture.py](../scripts/train_fracture.py), [run_hpc_fracture.sh](../scripts/run_hpc_fracture.sh), [requirements_frac03.txt](../requirements_frac03.txt) | CLI và job Slurm. |
| [audit_fracture_anchors.py](../scripts/audit_fracture_anchors.py), [compare_fracture.py](../scripts/compare_fracture.py) | Độ phủ anchor và chênh lệch validation F1 trừ F0. |
| `tests/test_fracture_{detector,metrics,release,training}.py` | Kiểm tra mạng, loader, điểm, gate, chuyển trọng số, so sánh và resume. |
| [HANDOFF_INDEX.md](HANDOFF_INDEX.md), [filepath.md](filepath.md) | Đã đồng bộ bàn giao trên main và nội dung viewer cục bộ. |

### Release ảnh thật

Tạo bản mẫu riêng tư từ **bundle đã kiểm tra**. Lệnh từ chối ghi đè. Chỉ có danh sách train và val đã khóa. Không tự điền box hoặc mặc định âm tính.

```bash
python scripts/train_fracture.py --review-template --bundle outputs/frac01_v1
```

Sao chép `outputs/frac03/real_review_template.json` vào vùng lưu trữ hạn chế để duyệt. Giữ `schema_version=1`, `source=VinDr-CXR`, `class_names=["rib_fracture"]`, `bbox_format=xyxy_pixels_max_exclusive`, digest partition và khóa theo image ID. Cung cấp `review_ref` nội bộ. Mọi dòng cần có quyết định cuối. Giữ `split` và `label_group`. Ví dụ minh họa các trường cần duyệt trên phim có hai cụm, tọa độ giả.

```json
{
  "image_status": "positive_with_ignore",
  "image_relpath": "train/EXAMPLE.dicom",
  "image_sha256": "<SHA-256 tệp gốc>",
  "shape_hw": [2400, 2100],
  "boxes": [{"component_id": "EXAMPLE__comp_001", "bbox_xyxy": [205, 631, 237, 660]}],
  "ignore_boxes": [{"component_id": "EXAMPLE__comp_002", "bbox_xyxy": [420, 917, 459, 962]}]
}
```

- Dùng tên gốc của DICOM có stem khớp image ID. Mọi component của phim dương phải có đúng một box đã xác nhận hoặc một box ignore đã định vị trong hệ pixel gốc. Không đưa box 384 thẳng vào DICOM. Không tự thăng cấp cụm một người đọc.
- `positive_clean` có ít nhất một box và không có ignore. `positive_with_ignore` có cả hai. `confirmed_negative` có cả hai danh sách rỗng và phải được xác nhận trong đợt duyệt, kể cả ảnh có bệnh khác. Không có trạng thái âm tính cho phim chỉ có cụm chưa chắc chắn. Dùng `withheld` nếu phải loại cả phim, giữ lý do ở hồ sơ duyệt. Các trường hợp cần thay đổi thành viên, tách gộp lại cụm hoặc thêm ổ ngoài schema cần phiên bản mới.
- Dùng SHA-256 của tệp JSON hoàn thiện làm `real.reviewed_release_sha256`. Với DRR dùng SHA-256 **tệp** `detector.json` trong `drr.reviewed_release_sha256`. Loader còn đối chiếu digest chuẩn hóa bên trong, nguồn S1, hình học và file ảnh/mask.
- Mỗi mẫu trả `image` float32 [3,S,S] trong [0,1], `target` gồm `boxes` float32 [N,4], `labels` int64 [N] bằng 1, `ignore_boxes` float32 [M,4], và `meta` có index, original_shape, resized_shape, padding. Âm tính có [0,4]. Khi eval, model trả danh sách dict boxes, scores, labels. Dùng `restore` trước khi tính điểm. Không gộp nhiều dự đoán vào một GT.

### Artifact và checkpoint

`experiments/runs/[SMOKE-]DET-F{0,1}-42-NNN/pipeline_metadata.json` chứa định danh run. F0 có `finetune/`. F1 có thêm `pretrain/`. Mỗi stage có `resolved_config.json`, `run_metadata.json`, `history.json`, `training_history.csv`, `training.log`, `best_validation.json`, `best.pt`, `last.pt`. Epoch đánh số từ 0. `best.pt` có identity, model, epoch và validation. `last.pt` có thêm history, best, best_epoch, best_sha256, stale, optimizer, scheduler, scaler, rng. Chỉ tải checkpoint đáng tin cậy với `weights_only=True` sau khi kiểm tra hash.

`--resume` khôi phục cuối epoch trong cùng run và môi trường. Giữ nguyên cấu hình, seed, phiên bản mã và số worker. Ghi tệp qua tệp tạm và đổi tên. Nếu bị dừng giữa các lần thay thế checkpoint và metadata, kiểm tra hash có thể chặn resume. Bảo toàn bằng chứng lỗi, không sửa hash để bỏ qua. Không bảo đảm lặp lại từng bit giữa các GPU.

## 4. Tệp ngoài Git và cách chạy

| Tài nguyên | Nơi lưu và SHA-256 |
|---|---|
| Thiết kế | `configs/detection/frac03.yaml` · `a058bc8e2f3085184eef1976a4b89f5f91df11588072e1ab9d03eb65c633056a` |
| [COCO_V1](https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth) | `$TORCH_HOME/hub/checkpoints/` · 175.221.657 byte · `dd69338a24b8d7381807e247652bdc356325bcbaf1cd3e092e00e0a1a58706bf` |
| FRAC-01, chưa có URI chia sẻ được duyệt | [Bundle và đủ 4 mã băm](frac_task1_handoff.md) · partitions `a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8` |
| DRR S1, chỉ là ảnh nguồn | [Drive 1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m](https://drive.google.com/file/d/1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m/view) · archive `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` · manifest chuẩn hóa `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b` |
| Dữ liệu detector thật và DRR | Chưa có URI hoặc SHA-256 được duyệt. Xem [quy trình duyệt ảnh chiếu](frac_task2_handoff.md). |

**Clone nhánh FRAC-03 trên HPC.** Chạy từ thư mục dự án của bạn dưới `/datastore`. Giữ bản checkout S1 và dữ liệu cũ để dùng lại nguồn DRR.

```bash
git clone --branch feat/fracture-det --single-branch \
  https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x.git ribmap-x-frac
cd ribmap-x-frac
git rev-parse HEAD
```

**UIT-HPC**. Từ checkout dưới `/datastore`, chạy runner bằng Bash trên login node để kiểm tra môi trường và nộp Slurm. Runner dùng `PYTHON_BIN` hoặc `.venv` khi hệ đó đã đủ gói. Nếu thiếu, runner dựng môi trường Python 3.12 riêng ở `../envs/frac03`, cài PyTorch CUDA 12.1 và toàn bộ yêu cầu, tạo thư mục log rồi gọi `sbatch`. Các gói bao gồm pydicom, Kaggle, six và PhysioNet. Nộp bằng `sbatch` trực tiếp vẫn dùng cùng bước kiểm tra môi trường trên compute node. Có thể đặt `FRAC03_BOOTSTRAP_PYTHON` nếu Python 3.12 nằm ngoài PATH.

```bash
MODE=smoke CONDITION=F1 SEQ=1 bash scripts/run_hpc_fracture.sh
```

Khi cần thiết lập thủ công, dùng các lệnh dưới đây. Lệnh cache chỉ lấy trọng số khởi tạo công khai.

```bash
umask 077
mkdir -p logs
export TORCH_HOME="$PWD/../.cache/torch" PIP_CACHE_DIR="$PWD/../.cache/pip"
python3.12 -m venv ../envs/frac03
export PYTHON_BIN="$PWD/../envs/frac03/bin/python"
"$PYTHON_BIN" -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$PYTHON_BIN" -m pip install -r requirements_frac03.txt
"$PYTHON_BIN" scripts/train_fracture.py --cache-weights
MODE=smoke CONDITION=F1 SEQ=1 sbatch scripts/run_hpc_fracture.sh
```

Theo [hướng dẫn UIT-HPC](hpc_guide.txt), dùng `normal`, GPU MIG `2g.35gb:1`, 6 CPU và RAM 40G. Smoke dùng ảnh tổng hợp 2048, 1 epoch mỗi stage, tích lũy 2 và trọng số COCO. Quan sát `peak_vram_bytes`, thời gian, `amp_skipped`, số bước và Slurm log. Nếu đo đạc cho thấy thiếu VRAM, nộp lại với sequence mới và `sbatch --partition=large --gres=gpu:3g.71gb:1 scripts/run_hpc_fracture.sh`. Giữ nguyên mô hình và độ phân giải.

**Sau phê duyệt**. Đặt biến môi trường `BUNDLE` là thư mục FRAC-01, `REAL_ROOT` là gốc DICOM và `REAL_RELEASE` là JSON đã duyệt. Với F1 đặt thêm `DRR_ROOT` chứa drr_manifest.json và `DRR_RELEASE` trỏ tới detector.json v2. Các lệnh dưới đây là công thức triển khai, chưa nộp job.

```bash
"$PYTHON_BIN" scripts/train_fracture.py --check-gate --condition F0 &&
  MODE=train CONDITION=F0 SEQ=1 sbatch scripts/run_hpc_fracture.sh
"$PYTHON_BIN" scripts/train_fracture.py --check-gate --condition F1 &&
  MODE=train CONDITION=F1 SEQ=1 sbatch scripts/run_hpc_fracture.sh
```

Có thể đặt `END_EPOCH=N` để tạm dừng sau N epoch mỗi stage. Tiếp tục cùng lệnh và sequence với `RESUME=1`, bỏ giới hạn cũ. Khi cả hai hoàn tất, kiểm tra cặp validation bằng lệnh sau. Nếu `same_environment=false`, phải rà soát sai khác trước khi diễn giải.

```bash
"$PYTHON_BIN" scripts/compare_fracture.py experiments/runs/DET-F0-42-001 experiments/runs/DET-F1-42-001
```

### Tải DICOM trên node Slurm

`REAL_SOURCE=physionet` dùng [SDK chính thức của PhysioNet](https://physionet.org/news/post/physionet-python-package/). Cài SDK và đăng nhập một lần bằng tài khoản có quyền tải [VinDr-CXR v1.0.0](https://physionet.org/content/vindr-cxr/1.0.0/). Chạy các lệnh này trên login node với đúng `PYTHON_BIN` dùng trong job.

```bash
"$PYTHON_BIN" -m pip install 'physionet==0.11.0'
"$PYTHON_BIN" -m physionet login --no-browser
```

Giữ `BUNDLE` và `REAL_RELEASE` theo mô tả ở trên. Sau khi gate cho phép F0, nộp như sau.

```bash
MODE=train REAL_SOURCE=physionet CONDITION=F0 SEQ=1 sbatch scripts/run_hpc_fracture.sh
```

Chế độ này chỉ tải những ID train/val có DICOM trong release đã duyệt. Các ảnh withheld được bỏ qua. Job tải vào thư mục riêng trong `SLURM_TMPDIR`, `TMPDIR` của node hoặc `/tmp` và từ chối scratch dưới `/datastore`. Job đối chiếu SHA-256 của từng DICOM với release và dọn ảnh khi thoát bình thường hoặc xử lý SIGTERM. Kill cưỡng bức có thể để lại dữ liệu cho hệ thống dọn scratch. Cần có đủ dung lượng tạm và node tính toán truy cập được PhysioNet. Khi resume, DICOM được tải lại nếu node không còn thư mục tạm. `REAL_SOURCE=disk` tiếp tục dùng `REAL_ROOT` nếu có ảnh gốc ở vị trí được cấp quyền. Với F1, giữ `DRR_ROOT` trỏ vào DRR S1 hiện có và đặt `DRR_RELEASE` như trước.

Đã kiểm tra chữ ký SDK 0.11.0, cú pháp Bash, Ruff, 35 kiểm thử detector trên Torch 2.5.1+cpu và 355 kiểm thử toàn repo trên checkout sạch. Kiểm thử tải giả lập loại ảnh withheld và test, xác minh bytes và dọn ảnh sau thành công hoặc lỗi hash. Chưa tải DICOM thật trên UIT-HPC bằng cấu hình mới.

## 5. Bằng chứng kiểm tra và giới hạn

Đã kiểm tra trên cây làm việc trước commit, Windows, Python 3.12.15, `PYTHONPATH=src`, `PYTHONUTF8=1`, `OMP_NUM_THREADS=2` cho pytest.

- Checkout sạch của FRAC-03 dùng để push qua **353 kiểm thử** trong 122,13 giây với hai cảnh báo NumPy/NiBabel. Ruff lint, Ruff format, cú pháp Bash và `git diff --cached --check` đạt trên checkout này. Bộ 33 kiểm thử detector chạy lại đạt trong 14,29 giây với Torch 2.5.1+cpu và TorchVision 0.20.1+cpu. SHA-256 COCO và trạng thái khóa F0/F1 đã kiểm tra lại qua CLI.
- `python -m pytest -q tests` đạt **401 passed** trong 91,19 giây với PyTorch 2.15.0+cpu và TorchVision 0.29.2+cpu. Hai cảnh báo NumPy/NiBabel trong `tests/test_fracture_drr_pipeline.py` dòng 311 và 373.
- Môi trường riêng PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu, NumPy 1.26.4, pydicom 3.0.2, OpenCV 4.10 chạy `python -m pytest -q tests/test_fracture_detector.py tests/test_fracture_release.py tests/test_fracture_metrics.py tests/test_fracture_training.py` đạt **33 passed** trong 8,63 giây.
- `uv pip check`, `python -m compileall -q src scripts tests`, `bash -n scripts/run_hpc_fracture.sh`, `git diff --check` và `ruff check src scripts tests` đạt. Ruff 0.17.8 chạy `ruff format --check src scripts tests` chỉ báo tệp có sẵn chưa theo dõi `scripts/prepare_hf_release.py`. Giữ nguyên tệp đó. Kiểm tra lại với `--exclude scripts/prepare_hf_release.py` đạt.
- Cả hai lệnh `--check-gate` từ chối chạy như dự kiến. Không đọc ảnh y khoa hay chạy trên tập test cho các kiểm tra FRAC-03.
- So sánh độc lập với pycocotools 2.0.11 trên 30 ảnh tổng hợp, 60 GT, 210 dự đoán, không có vùng ignore. AP50 và AP75 trùng khớp, mAP lệch khoảng 1,1 × 10⁻¹⁶. Các tình huống ignore, trùng dự đoán và đồng điểm được kiểm tra riêng trong pytest.
- `python scripts/audit_fracture_anchors.py` khảo sát 4.096 vị trí tâm. Với box vuông cạnh 4, 8, 12, 16 px, tỷ lệ có anchor đạt IoU ≥ 0,50 lần lượt là 31,25%, 93,75%, 100%, 100%. Cấu hình gốc đạt 0% ở cả bốn cỡ. Đây là độ phủ hình học trước hồi quy. Chưa đo độ nhạy trên ảnh thật.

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

## 6. Việc tiếp theo

- [ ] Đồng bộ với main, đọc registry và các bàn giao FRAC-01–03. Đối chiếu SHA-256 ở mục 4, giữ dữ liệu trong vùng được cấp quyền.
- [ ] Xác minh DUA, nguồn DICOM gốc, trùng ảnh và khả năng trùng bệnh nhân. Kiểm kê ghi nhận 72/88 phim có cụm cần đọc lại. Chỉ lập release huấn luyện từ train/val, duyệt tọa độ gốc, vùng ignore, âm tính và ca loại. Giữ kín test.
- [ ] Với F1, khóa ngưỡng chiếu trên train, duyệt độc lập tính nhìn thấy của từng ổ và phát hành `detector.json` v2. Không dùng 29 ứng viên pilot làm nhãn mặc định.
- [ ] Ghi quyết định cho từng điều kiện trong PR giao thức, cập nhật mã băm ở `approval.json` khi được duyệt. Kiểm tra gate trước khi chạy. F0 có thể chạy khi đủ điều kiện riêng dù F1 còn chờ.
- [x] Kiểm tra log smoke 2048 trên UIT-HPC cho job 470566.
- [ ] Chạy F0/F1 đã duyệt theo mục 4. Kiểm tra hash, số ảnh và số GT thật ở từng stage.
- [ ] So sánh trên validation chung. Báo mAP, AP50, AP75, recall, precision, FROC, FP/ảnh và mẫu số. Giữ nguyên test cho đánh giá cuối theo giao thức đã duyệt.
- [ ] Lưu URI và SHA-256 đầu ra được phép chia sẻ, bổ sung bàn giao theo mẫu, cập nhật registry và filepath, chạy lại pytest và Ruff trước khi hợp nhất.

## Cập nhật kiểm kê dữ liệu Task 1 đã tải

Kiểm tra tại workspace `feat/fracture-det`, nền `c88572d00badf6be399148ac9a529cd0cbfff5ee`. Đã xác minh gói Task 1 và chuẩn bị danh sách lấy nguồn. **F0 và F1 trả mã 2 khi chạy `--check-gate`.** Lần kiểm kê này diễn ra trước smoke UIT-HPC.

| Đầu vào | Kết quả tại workspace | Phần còn thiếu |
|---|---|---|
| `BUNDLE` cho F0 và F1 | `outputs/frac01_v1/labels.json` và `split.json` đều đã tái tạo đúng SHA. Xem bằng chứng bên dưới. | Chuyển hai JSON qua nơi lưu trữ được cấp quyền trước khi chạy. |
| `REAL_ROOT` dùng chung | Gói ảnh `k384-001.zip` có 18.000 PNG và 2 CSV. SHA `c2b6dc619588d67efef106ba96532b8e74e51a8b73e2d32060138f9b359dca3e` trùng tên `k384.zip` trong hồ sơ. Workspace có 0 tệp `.dcm`/`.dicom` dưới `data/` và `outputs/`. | DICOM VinDr-CXR gốc cho các phim train/val được giữ. Gói hiện tại còn thiếu `annotations_train.csv` tọa độ gốc để đối chiếu nhãn khi duyệt. Lấy ảnh và CSV qua quyền truy cập [PhysioNet VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/). |
| `REAL_RELEASE` cho F0 và F1 | Có nhãn kiểm kê và danh sách ứng viên theo split. | JSON release do nhóm duyệt trên DICOM gốc, có box xác nhận, ignore, âm tính xác nhận và các ca loại. Nhóm cần đối chiếu quyền sử dụng, chồng lấn và duyệt bản sửa protocol cho F0. |
| `DRR_ROOT` cho F1 | `data/s1_task2_handoff/data/processed/drr_pa_v1/`. Manifest và cả 1.294 tệp được tham chiếu khớp SHA. Có 646 ảnh QA-valid, gồm 489 ảnh PA khớp cohort RibFrac train/val. | Dùng thư mục DRR đã giải nén trên HPC. Đường dẫn từng dùng được ghi trong [báo cáo S1](s1_drr_hpc_run_report.json). SHA của gói `data/drr_pa_v1.tar.gz` khớp mục 4. |
| `DRR_RELEASE` cho F1 | Gói Task 1 có 500 mask gãy 3D, 500 header 352 byte và mask RibSeg. Cả 489 mask giải phẫu tương ứng khớp SHA trong S1. | Chưa thấy `detector.json` v2 có BBox gãy 2D đã duyệt. Nếu nhóm chưa có release, FRAC-02 còn cần `RibFracN-image.nii.gz` đầy đủ khớp hash nguồn S1, khóa ngưỡng trên train, chiếu và đọc QA. Khi đã có release, job F1 đọc ảnh DRR, mask nguồn và JSON; CT voxel chỉ phục vụ khâu sản xuất release. |
| Phê duyệt trong repo | [approval.json](../configs/detection/approval.json) đang khóa cả hai. COCO_V1 đã được xác minh SHA trong cache phát triển. | Bản sửa giao thức ghi quyết định theo từng điều kiện, mã băm của release và dữ liệu đã được stage dưới vùng được phép trên HPC. Kiểm tra môi trường và chạy smoke 2048 trên GPU của trường. |

**Phiên bản của gói Drive.** `FRAC-01-v1-local.zip` có SHA `17e39fd521eb7ebb6d07e4ddec6318df4e23b993ba26e08fde821ff0bb840c6b` và chứa bốn manifest trước vòng review. SHA thành viên `split.json` cũ là `afc002b2c111d02ac4ceb4fc75e721a3ec6c5b31ea500e1bb6a6f390e72ccc9f`. Hash thành viên các tập là `a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8`. Sau review, PR #17 bổ sung provenance và cập nhật cờ overlap. Loader kiểm tra đúng byte của bản sau review đã khôi phục. Bản đối chiếu lại 500 header cho sai lệch affine tối đa 0 mm. `ct_geometry.json` và `validation.json` chính thức phục vụ đối chiếu, còn loader F0 chỉ đọc split và labels. Giữ test ngoài việc lấy ảnh cho train/val.

| Tệp đã chuẩn bị ngoài Git | Phạm vi | SHA-256 |
|---|---|---|
| `outputs/frac01_v1/split.json` | Bản hiện hành, khôi phục từ các đầu vào kể dưới đây | `6b71ccf634e51fcf49a891cbac0dcfabd675575390e3295f1542adbe9f5d6947` |
| `outputs/frac01_v1/labels.json` | Bản khớp byte với FRAC-01 hiện hành | `2ddbe80684328fdb7d6e8fc56795281109f217ee0f2a3b0547eb7776e6086a33` |
| `data/frac03_staging/vindr_cxr_development_inventory.csv` | Danh sách lấy DICOM riêng tư. 10.248 train + 2.196 val. 62 + 13 phim có ứng viên, 50 + 10 phim có cụm chưa được hỗ trợ. | `fbef23702202e0a9f70772b4c017e44d0d94f4daa2d0d0ec9489e806432f5e06` |
| `data/frac03_staging/ribfrac_pa_source_inventory.csv` | 420 train + 69 val theo official split, có tên NIfTI và hash CT/RibSeg S1 mong đợi | `e84f82406246d4664ee4535745c4dcde1d21aa03252ad91c18d7ce8ccdaee729` |

**Kết quả sau khi mở thư mục Drive của nhóm.** Đã lấy các CSV gốc, `k384_overlap.json` và `feasibility_report.json` ở khu vực hạn chế, đối chiếu mã băm nguồn trong inventory. Chạy lại `reader_review.build_reader_review`, `reconcile.reconcile` và `freeze_split.build_manifest` trên các đầu vào đó với ảnh 384 và CSV train_384 đã có. Hai digest trung gian lẫn digest của `split.json` khớp bản khóa sau review. Đã kiểm tra ingress bằng `--review-template`; kết quả là `outputs/frac03/real_review_template.json` cho 12.444 phim train/val, SHA `e039aef33663fc2205e4bc86e30a60ecfefdc3ffc7921f8529654e21ea555275`. Đây là hàng chờ với các dòng `unreviewed`. Bộ Drive Fracture chưa có release nhãn thật hay `detector.json` đã duyệt trong các thư mục đã kiểm tra.

**Điều kiện nộp.** Sau khi các release đã được duyệt và đặt đúng chỗ, chạy `--check-gate`, đối chiếu dữ liệu bằng `load_real` và thêm `load_drr` cho F1. Nếu smoke 2048 trên UIT-HPC chạy qua, nộp job `MODE=train` theo mục 4. F0 dùng được trước khi DRR được phát hành.

Chạy đoạn sau trên HPC với `PYTHON_BIN`, `BUNDLE`, `REAL_ROOT` và `REAL_RELEASE` đã export theo mục 4. Đặt `CONDITION=F1` và export thêm hai biến DRR để kiểm tra F1. Đoạn này xác minh dữ liệu với chính loader của job trước khi cấp GPU.

```bash
export CONDITION=F0
PYTHONPATH="$PWD/src" "$PYTHON_BIN" - <<'PY'
from os import environ
from pathlib import Path
from ribmapx.detection.release import approval, load_config, load_drr, load_real

condition = environ["CONDITION"]
load_config()
gate = approval(condition)
real = load_real(
    Path(environ["BUNDLE"]), Path(environ["REAL_RELEASE"]),
    Path(environ["REAL_ROOT"]), gate["real"]["reviewed_release_sha256"],
)
print("REAL", real.provenance["counts"])
if condition == "F1":
    drr = load_drr(
        Path(environ["DRR_RELEASE"]), Path(environ["DRR_ROOT"]), gate["drr"]
    )
    print("DRR", drr.provenance["counts"])
PY
```

## Xác minh smoke 2048 trên UIT-HPC

Đã đọc log job **470566**, run **`SMOKE-DET-F1-42-001`** ngày 2026-12-20. Chương trình báo `completed`. Log ghi nhận NVIDIA H200 MIG **2g.35gb**, Python 3.12.16, Torch 2.5.1+cu121 và TorchVision 0.20.1+cu121 trên commit `c13f2c164a59f0d06a1f83b5ca6af80981dc96d6`. Đã đối chiếu SHA cấu hình và SHA mã của 15 tệp với cây Git.

| Giai đoạn | Epoch | Cập nhật optimizer | Giây | VRAM đỉnh PyTorch cấp phát |
|---|---:|---:|---:|---:|
| Pretrain tổng hợp | 1 | 1 | 8,945 | 4,050 GiB |
| Fine-tune tổng hợp | 1 | 1 | 4,329 | 4,053 GiB |

Log stderr chỉ có hai dòng tiến độ epoch. Log stdout ghi SHA của cả best và last ở mỗi giai đoạn. Chưa có tệp checkpoint hoặc báo cáo `sacct` của job này trong bản tải về để đối chiếu độc lập. Nguồn `logs/frac03-470566.out` có SHA-256 `e40364bd1152360a4339e5d236989fa3faa7271df1003bc29518c73385fe6498`. Tệp `logs/frac03-470566.err` có SHA-256 `2627b1b0835d399bb37e1e346fec18c27bb456d1e07067625dbbbd8fa49087e0`. Các điểm validation thuộc ảnh tổng hợp. Giữ GPU này làm cấu hình HPC ban đầu khi dữ liệu thật được duyệt vì smoke đã chạy đủ hai giai đoạn ở 2048.

## Bản nháp review với tọa độ gốc

Đã tạo `outputs/frac03/real_review_draft.json` ngoài Git, SHA-256 `8649e415310e2ef55450394b4a0a357e77c2c595a8ec8d8426e736b5f57cadf4`. Các đầu vào khớp hash, gồm split, labels, template, CSV gốc, CSV 384 và bảng kích thước. So khớp từng dòng theo ID ảnh, bác sĩ và lớp giữa hai CSV train. Đối chiếu tọa độ sau resize và giới hạn kích thước tại cả 243 box thành viên trong train/val. Bản nháp có 157 cụm trên 75 ảnh, trong đó 52 cụm đạt tiêu chí hỗ trợ đa người đọc. Tọa độ từng người và trung bình ứng viên nằm trong `native_bbox_review_candidates`; `shape_hw` lấy từ bảng kích thước để đối chiếu DICOM. Mọi dòng còn `unreviewed`, hash DICOM chưa có và trường train `boxes`/`ignore_boxes` rỗng. Đã xác minh loader từ chối bản nháp.

Phiên PhysioNet 0.11.0 tại máy phát triển trả `authenticated=false`, `can_download=false` và yêu cầu đăng nhập. Kết quả ẩn danh chưa xác định quyền của tài khoản người dùng hoặc phiên HPC. Kiểm tra trên login node bằng `python -m physionet access vindr-cxr --version 1.0.0 --json`. Nếu `authenticated=false`, đăng nhập một lần bằng `python -m physionet login --no-browser` rồi kiểm tra lại. Chỉ đọc trạng thái và các mục còn thiếu. [Điều kiện truy cập của bộ dữ liệu](https://physionet.org/content/vindr-cxr/1.0.0/).

## Kiểm tra nguồn Kaggle và xuất release thật

[VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) là bộ DICOM do đơn vị tổ chức cung cấp. Trang dữ liệu liệt kê 18.000 ảnh và 14 lớp bất thường; danh sách lớp không có gãy sườn. Bài báo của nhóm mô tả bộ thi là một phiên bản đã sửa. Các điều khoản trên trang [Rules](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/rules) áp dụng cho việc tải và sử dụng. [Bài báo VinDr-CXR](https://pmc.ncbi.nlm.nih.gov/articles/PMC9300612/).

Đã đối chiếu metadata train của Kaggle mà TorchXRayVision phát hành với split khóa. Khớp ID ở 10.248/10.248 train và 2.196/2.196 validation, gồm đủ 75 phim có cụm ứng viên. Kết quả này chỉ xác minh ID trong bảng. Chưa so bytes, kích thước giải mã hoặc độ khớp BBox trên DICOM Kaggle. Đã chuẩn bị `outputs/frac03/kaggle_probe_paths.txt` có 6 đường dẫn DICOM train để xem trước, SHA-256 `277f93fd77aaac8d4cce8339c8aed706b47e9751a603932cf1db66c988312990`. Sau khi có quyền Kaggle, CLI chính thức hỗ trợ tải từng file bằng `kaggle competitions download vinbigdata-chest-xray-abnormalities-detection -f "$FILE" -p "$NODE_SCRATCH"`. Giữ nhãn gãy từ CSV gốc của bộ đã kiểm kê, so tọa độ trên phiên bản DICOM thực tế và ghi rõ nguồn trong hồ sơ review. [Metadata tham chiếu](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/data/vinbigdata-train.csv.gz) · [Hướng dẫn CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download).

Sau khi người duyệt ghi `review_ref`, trạng thái và BBox cuối cùng vào một bản sao riêng, dùng script sau để tính hash DICOM, xác minh ảnh giải mã, kích thước và chạy loader. Script giữ nguyên quyết định đã ghi, loại các trường ứng viên khỏi JSON đầu ra và in số ảnh, box và SHA-256 release. `DICOM_ROOT` là thư mục ảnh đã giải nén hoặc thư mục tạm trên node. `REVIEW_DECISIONS` là tệp đã điền từ bản nháp. Dùng `REAL_SOURCE=disk` khi ảnh đã được stage từ Kaggle hoặc nguồn đã được chấp thuận; chế độ `physionet` dùng các hash của đúng phiên bản ảnh nó tải.

```bash
"$PYTHON_BIN" scripts/finalize_fracture_release.py \
  --bundle "$BUNDLE" --review "$REVIEW_DECISIONS" \
  --dicom-root "$DICOM_ROOT" --output "$REAL_RELEASE"
```

Script xuất release dữ liệu. Việc dùng release để train vẫn do protocol và `approval.json` quyết định. Đã kiểm tra luồng tạo file với DICOM nhân tạo và các lỗi quyết định chưa được duyệt, kích thước sai và hash thay đổi. Kết quả 21 kiểm thử intake và 359 kiểm thử toàn repo trên checkout sạch. Hai cảnh báo NumPy/NiBabel có sẵn. Chưa có release chạy thật từ bước này.

### Job tải trực tiếp từ Kaggle

Runner cài `kaggle==2.2.5` và `six==1.17.0` cùng các gói còn lại qua `requirements_frac03.txt`. Đăng nhập bằng tài khoản đã chấp nhận [điều khoản cuộc thi](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/rules). Có thể dùng `python -m kaggle auth login --no-launch-browser` hoặc token đặt riêng trong `~/.kaggle/access_token` với quyền 600. [Tài liệu xác thực Kaggle](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication).

Job `MODE=prepare` đọc các quyết định đã hoàn tất từ `REVIEW_DECISIONS`, tải các phim train/val được giữ và xuất JSON ở `REAL_RELEASE`. Job giữ quyết định của người duyệt, giải mã ảnh, đối chiếu kích thước, tính SHA-256 và chạy bộ kiểm tra đầu vào. File nháp chưa có quyết định không qua bước này.

```bash
MODE=prepare REAL_SOURCE=kaggle bash scripts/run_hpc_fracture.sh
```

Sau khi mã băm release được ghi vào phê duyệt, nộp F0 với cùng nguồn ảnh:

```bash
MODE=train REAL_SOURCE=kaggle CONDITION=F0 SEQ=1 bash scripts/run_hpc_fracture.sh
```

Theo bố cục `vixray/ribmap-x-frac`, runner tự tìm `../data/fracture/frac01_v1/{split,labels}.json` và `../data/fracture/releases/real_review_decisions.json`; tự đặt đầu ra ở `../data/fracture/releases/real_reviewed.json`. Các biến môi trường cùng tên phần 4 vẫn có thể ghi đè đường dẫn. Runner kiểm tra file đầu vào trước khi cấp GPU.

Đã xác minh runner với hai trường hợp giả lập Slurm, gồm tái sử dụng môi trường đủ gói và tạo môi trường có `ensurepip` khi Python cũ thiếu gói. Checkout sạch đạt 367 kiểm thử, Ruff và kiểm tra cú pháp Bash. Chưa chạy việc cài lại môi trường trên UIT-HPC.

Cả hai job lấy DICOM theo ID từ release hoặc file quyết định. DICOM, ZIP tải về và file tạm nằm trong scratch của node, bên ngoài `/datastore`. Job dọn thư mục này khi thoát bình thường hoặc xử lý SIGTERM. Chỉ release JSON, log và checkpoint dùng thư mục đầu ra trên datastore. Train so SHA từng ảnh với JSON. F1 thêm `DRR_RELEASE` và giữ `DRR_ROOT` trỏ tới S1 hiện có. Compute node cần mạng Kaggle, đủ scratch và thông tin đăng nhập.

### Quyết định dữ liệu thật đã chuẩn bị

Theo xác nhận duyệt bản nháp của người dùng, tạo `outputs/frac03/real_review_decisions.json` ngoài Git, SHA-256 `c97e21e752d46fbde9b90af6121c0558c13eeee463ed1f3caed62a0ba7924339`. Giữ BBox đại diện từ CSV gốc cho cụm có hỗ trợ đa người đọc, dùng hình bao các BBox thành viên làm vùng ignore đối với cụm chưa đủ đồng thuận trên phim có box dương. Giữ âm tính thuộc nhóm `consensus_no_finding`. Loại các trường hợp còn lại. Bộ quyết định có 24 phim dương và 7.327 phim âm train, 6 phim dương và 1.570 phim âm validation. Có 52 box dương, 28 vùng ignore và 3.517 phim withheld. Kiểm tra roster và quyết định đã qua bằng `reviewed_real_rows`. Chưa có mã băm DICOM. Job `prepare` dùng file quyết định để xác minh ảnh thực tế và xuất `real_reviewed.json`. Chuyển hai file bundle và file quyết định vào vùng hạn chế trên HPC.

### Xử lý lỗi mạng Kaggle ở job 472228

`logs/frac03-472228.err` có SHA-256 `33220c2aa11160ae0511b58fe5e0e31c6c555caf192e951e79d0847fa5bc295f`. Job sử dụng Python đã dựng trong `envs/frac03` và lọc được 8.927 phim. Log báo `ConnectTimeout` trước dòng tiến độ tải ảnh đầu tiên. Bản log cũ thiếu thông tin để xác định hết thời gian ở xác thực hay máy chủ lưu file.

Runner mới ghi riêng bước xác thực và tải DICOM đầu tiên. Sau ảnh đầu, mỗi lượt có tối đa 2 luồng tải. Mỗi thao tác thử tối đa 4 lần khi gặp lỗi mạng tạm thời hoặc HTTP 408, 429, 500, 502, 503, 504, có khoảng chờ tăng dần và tôn trọng `Retry-After` đến 60 giây. Lỗi 401/403 và lỗi TLS kết thúc với chẩn đoán riêng. Log chỉ hiện giai đoạn, số lượt, loại lỗi và hostname, giữ kín ID ảnh và URL có chữ ký. DICOM vẫn dùng scratch node.

Nộp lại bằng `MODE=prepare REAL_SOURCE=kaggle bash scripts/run_hpc_fracture.sh`. Nếu cả bốn lượt báo lỗi mạng cùng hostname, kiểm tra egress từ compute node với quản trị UIT-HPC. Node cần truy cập cả Kaggle API và hostname trả file. Chỉ dùng proxy được trường cấp nếu cần. Nếu cấu hình node không cho kết nối Kaggle, có thể chuyển sang PhysioNet với tài khoản và kết nối phù hợp. Release phải được tạo bằng chính nguồn sẽ dùng lúc train để hash ảnh khớp.

Đã chạy 33 kiểm thử intake và runner trong môi trường có Requests 2.34.2. Các ca giả lập xác nhận timeout phục hồi, 403 dừng ngay, 429 tôn trọng thời gian do máy chủ yêu cầu và 503 dừng đúng số lượt. Các log kiểm thử không chứa đường dẫn ảnh hoặc token. Checkout sạch chạy toàn suite đạt 367 kiểm thử, bỏ qua 4 ca mạng giả lập vì môi trường chung thiếu Requests. Ruff và cú pháp Bash đạt. Chưa chạy lại job với mạng của compute node.

### Tải một ZIP vào scratch để giảm số lần gọi API Kaggle

Log tiếp theo do người vận hành gửi đã qua xác thực và tải được ảnh đầu tiên, sau đó có nhiều `ConnectTimeout` tại `api.kaggle.com`. Scratch lúc ghi log còn 1.254 GiB. Kaggle liệt kê bộ dữ liệu gốc có dung lượng 205,96 GB. Cần chừa chỗ cho cả ZIP và DICOM được giải nén trong lúc chuẩn bị. [Nguồn dữ liệu Kaggle](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data).

`download_kaggle(root, files)` giữ cùng đầu vào và dùng `KAGGLE_TRANSFER=archive` theo mặc định. Job dùng `competition_download_files` của SDK 2.2.5 với `unzip=False`, ghi dung lượng đã nhận mỗi 60 giây, và giữ cùng đường dẫn trong các lần thử lại để SDK có thể tiếp tục file dở khi máy chủ hỗ trợ. Sau khi tải xong, kiểm tra đủ mục ZIP train/val đã duyệt, kích thước ảnh, dung lượng scratch và CRC khi đọc từng mục. ZIP có thể chứa ảnh test và ca withheld dưới dạng nén. Job chỉ mở mục khớp roster và dọn ZIP sau giải nén. `KAGGLE_TRANSFER=files` chọn lại cách tải từng DICOM khi cần giảm dung lượng truyền. [SDK tải dữ liệu cuộc thi](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competitions.md#kaggle-competitions-download).

Lệnh `MODE=prepare REAL_SOURCE=kaggle bash scripts/run_hpc_fracture.sh` tự chọn cách tải ZIP. Đợi job trước kết thúc nếu job đó dùng cùng `REAL_RELEASE`. Khi ZIP tải xong, log báo `Kaggle extracted 8927/8927` nếu vẫn dùng đúng roster hiện tại. Sau đó đợi `prepare` ghi `real_reviewed.json` và mã SHA-256. Mỗi job mới trên scratch mới sẽ tải lại. Nếu tải ZIP vẫn báo `ConnectTimeout` đến hết số lần thử, gửi job ID và hostname trong log cho quản trị UIT-HPC để kiểm tra kết nối HTTPS đi ra từ compute node.

Đã kiểm thử ZIP giả lập gồm ảnh được chọn, ảnh withheld, ảnh test và đường dẫn bất thường. Đã xác minh giữ file dở trong cùng thư mục khi thử lại, chỉ mở mục đã chọn, dọn ZIP và báo lỗi trước giải nén nếu thiếu ảnh. Checkout sạch đạt 373 kiểm thử với hai cảnh báo NumPy/NiBabel, gồm 35 kiểm thử intake và Slurm runner. Ruff và cú pháp Bash đạt. Chưa xác minh tải ZIP thật trên UIT-HPC.

### F1 thử nghiệm với nhãn gãy DRR chiếu tự động

`MODE=prepare-drr` chuẩn bị nhãn từ mask gãy 3D RibFrac trên ảnh PA S1 đã có. Hướng dẫn nguồn CT, thư mục và bước xuất nằm ở [bàn giao Task 2](frac_task2_handoff.md#7-tạo-nhãn-gãy-bằng-phép-chiếu-tự-động-cho-lượt-train-thử). Job tạo `detector_projected.json` và metadata nguồn ngoài Git, sau khi loader xác minh nhãn và tập train/validation. Mã băm của bộ dữ liệu thật sẽ có sau job UIT-HPC đầu tiên.

Sau khi job `prepare` ghi `real_reviewed.json`, cập nhật phê duyệt F0 theo mục 4. Sau khi `prepare-drr` xuất file projected, nộp lượt thử nghiệm:

```bash
MODE=train CONDITION=F1 PROJECTED_DRR=1 REAL_SOURCE=kaggle KAGGLE_TRANSFER=archive \
  bash scripts/run_hpc_fracture.sh
```

CLI trực tiếp dùng `--condition F1 --projected-drr` và `--drr-release` phù hợp. `load_drr(..., gate=None)` chỉ nhận v2 với `provenance.label_source=projection_only` và ngưỡng 0. `run_pipeline(..., projected_drr=True)` dùng gate ảnh thật của F0, lưu mã băm file nhãn cùng nguồn nhãn chiếu và tạo run `DET-F1-PROJECTED-42-NNN`. Seed, cấu hình detector và tập ảnh thật giữ parity. Checkpoint tốt nhất trên DRR là điểm khởi đầu của fine-tune của chính lượt thử. `--resume` ràng buộc provenance, bao gồm mã băm release tương ứng. Gate F1 chính thức vẫn yêu cầu release đã duyệt độc lập. Điểm trên validation DRR chiếu tự động đo mức khớp nhãn hình học. Dùng validation ảnh thật đã duyệt để đánh giá tác dụng của pretrain trên mục tiêu của dự án.

Kiểm thử với dữ liệu tổng hợp xác nhận lệnh Slurm chuẩn bị DRR, xuất khung từ CT, bỏ ca ngoài trường nhìn, loại test khỏi kiểm kê, từ chối nạp nhầm nhãn chiếu trong lượt F1 chính thức, và truyền checkpoint pretrain sang fine-tune ở lượt thử. Toàn suite đạt 380 kiểm thử với hai cảnh báo NumPy/NiBabel. Ruff và cú pháp Bash đều đạt. Chưa tạo bộ nhãn đầy đủ hoặc chạy train biến thể này trên UIT-HPC.
