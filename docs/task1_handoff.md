# Task 1 — Handoff Data Processing

Ngày bàn giao: 2026-11-19. Protocol: v1.0. Phạm vi: triển khai và kiểm tra có giới hạn; chưa huấn luyện S0, chưa đánh giá holdout.

## Kết quả bàn giao

- `src/ribmapx/preprocessing/vindr.py`: đọc directory/ZIP, PNG và single-frame monochrome DICOM, JSON indexed polygons, rasterization, preprocessing, augmentation, manifest, Dataset, collate và overlay.
- `scripts/inspect_vindr.py`: kiểm tra tất cả tham chiếu đường dẫn bằng metadata; mặc định decode 3 ảnh train (tối đa 10), tạo overlay trước/sau augmentation và báo cáo local.
- `tests/test_data.py`: synthetic tests, không cần dataset thật hoặc GPU.
- `docs/task1_plan.md`: kế hoạch và tiêu chí.
- `pyproject.toml`: bổ sung torch, PyYAML, OpenCV headless và pydicom. Cài từ pyproject cho luồng này; `requirements.txt` là danh sách rộng của dự án, chưa phải lockfile thống nhất.

## Dữ liệu và split đã tạo ở máy hiện tại

Nguồn local nằm ngoài Git: `../VinDR-RibCXR/VinDR-RibCXR dataset/{Data.zip,Annotations.zip}`.

- Manifest: `data/splits/vindr_ribcxr_real_v1.json` (Git ignored).
- Số lượng thực tế: **156 train, 40 internal validation, 49 official holdout**.
- Split seed: 42. (Protocol v1.1 khóa 1 training seed 42 duy nhất cho S0 và S1; cùng sử dụng manifest này; v1.0 cũ từng dự kiến 42/123/2026).
- Split SHA-256: `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6`.
- Quy tắc: sắp xếp group ID; shuffle bằng Python Random(42); lấy ceil(20% số group) làm validation. Không phụ thuộc thứ tự JSON.
- Không có patient ID đã xác minh: manifest ghi `image_id_only_patient_identity_unavailable`. Đây không phải bằng chứng không trùng bệnh nhân. Không suy ra patient ID từ tên ảnh.
- Khi có bảng group đã xác minh, `--groups` nhận JSON image-ID → patient/case-ID cho đủ 245 ảnh. Kiểm tra không trùng nhóm với holdout; nhóm không bị tách giữa train/val. Tỷ lệ khi grouping áp dụng trên số group, số ảnh có thể khác 80/20.
- Manifest chứa hash hai annotation và hash nội dung manifest; **không phải checksum pixel của toàn dataset**. Nội dung ảnh thay đổi mà annotation giữ nguyên không được phát hiện bằng hash này. Task 4 cần bổ sung provenance/hash ảnh nếu chạy thí nghiệm chính đòi hỏi dataset content hash.
- Chạy lại cùng nguồn/config sẽ kiểm tra manifest có sẵn. Nguồn/config/group khác sẽ báo lỗi, không ghi đè. Thay split đã khóa phải theo quy trình version/PR của protocol.

## Cài đặt và chạy

Từ root repo, Python 3.11+:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e . pytest ruff
.venv/Scripts/python.exe scripts/inspect_vindr.py --images "../VinDR-RibCXR/VinDR-RibCXR dataset/Data.zip" --annotations "../VinDR-RibCXR/VinDR-RibCXR dataset/Annotations.zip" --samples 3
.venv/Scripts/python.exe -m pytest -q tests
.venv/Scripts/ruff.exe check src scripts tests
.venv/Scripts/ruff.exe format --check src scripts tests
```

`--samples 0` kiểm tra tham chiếu đường dẫn và tạo/kiểm tra manifest mà không decode pixel. CLI không có lựa chọn mở ảnh test. Các root thư mục giải nén cũng được hỗ trợ; `--train-json` và `--holdout-json` là đường dẫn tương đối từ annotation root. Không sửa `s0.yaml` chỉ để khớp ZIP.

Report và overlay: `outputs/task1_inspection/` (Git ignored). Report không in image ID; manifest local giữ ID để tái lập. Một ảnh mẫu được đọc hai lần để tạo trước/sau augmentation. Không giải nén ZIP ra filesystem.

## API cho Task 2 và Task 4

```python
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ribmapx.preprocessing.vindr import (
    Source, load_config, load_annotations, VinDrDataset,
    collate_vindr, seed_worker,
)

config = load_config('configs/segmentation/s0.yaml')
images = Source(image_root_or_zip)
annotations = Source(annotation_root_or_zip)
train, train_hash = load_annotations(
    annotations, 'Annotations/train/Vindr_RibCXR_train_mask.json')
holdout, holdout_hash = load_annotations(
    annotations, 'Annotations/test/Vindr_RibCXR_val_mask.json')
manifest = json.loads(Path(
    config['data']['internal_validation']['frozen_split_manifest']
).read_text(encoding='utf-8'))
hashes = {'train': train_hash, 'holdout': holdout_hash}
train_ds = VinDrDataset(images, train, holdout, manifest, hashes, config, 'train')
val_ds = VinDrDataset(images, train, holdout, manifest, hashes, config, 'val')

seed = 42  # training seed; do not regenerate the split
# Use Task 2 seed_everything(seed) before model/loaders when integrated.
torch.manual_seed(seed)
train_loader = DataLoader(
    train_ds, batch_size=1, shuffle=True, num_workers=0,
    generator=torch.Generator().manual_seed(seed),
    collate_fn=collate_vindr, worker_init_fn=seed_worker,
)
val_loader = DataLoader(
    val_ds, batch_size=1, shuffle=False, num_workers=0,
    generator=torch.Generator().manual_seed(seed),
    collate_fn=collate_vindr,
)
```

Nếu manifest dùng grouping, truyền cùng `groups` map vào Dataset để kiểm tra lại. Mỗi Dataset constructor kiểm tra manifest với nguồn/config. ZIP handle mở theo lần đọc, không giữ handle để chia sẻ giữa workers. `num_workers=0` là lựa chọn bàn giao để khớp yêu cầu resume chính xác của trainer; không dùng persistent workers. Không có RNG riêng ẩn trong Dataset: augmentation dùng torch RNG để trainer lưu/restore được.

| Key batch | Kiểu / ý nghĩa |
|---|---|
| `image` | float32 `[B,3,512,512]`, đã normalize ImageNet |
| `masks` | float32 `[B,20,512,512]`, giá trị 0/1, cho phép overlap |
| `valid_channels` | bool `[B,20]`, true cho polygon hợp lệ có raster dương ở ảnh gốc |
| `split` | list `train`/`val`/`test`; trainer kiểm tra chặn test |
| `metadata` | list dictionary riêng từng ảnh, không dùng default_collate |

Metadata: `image_id`, `split`, `original_shape=(H,W)`, `resized_shape=(H,W)`, `padding=(top,bottom,left,right)`, `label_status`, `issues`, `split_sha256`; train thêm affine matrix, brightness và contrast. Không log metadata có ID lên dịch vụ công khai.

## Quy tắc nhãn và geometry

- Order cố định R1..R10,L1..L10. Không gộp thành class-index map hoặc softmax.
- `null`, chuỗi `None`, list rỗng và polygon lỗi → mask zero, validity false, status `unverified`; không coi là negative.
- Schema hiện tại chỉ xác minh polygon dương; không có mã cho **confirmed absent**, nên bộ đọc không tự tạo trạng thái đó.
- Kiểm tra polygon: đủ điểm phân biệt, finite, không suy biến; tọa độ được truncate về integer như code tác giả. Đây chưa phải kiểm tra toàn diện polygon tự giao hoặc tính đúng giải phẫu.
- Điểm ngoài canvas được ghi `outside_canvas`; giữ tọa độ khi rasterize, để OpenCV cắt miền raster theo khung. Không clamp đỉnh về mép ảnh. Polygon hoàn toàn ngoài ảnh thành empty raster và validity false. Cần review QA trước thí nghiệm chính; đây không phải sửa annotation gốc.
- Clip P1/P99 trên ảnh grayscale gốc, scale [0,1], ảnh hằng → 0; resize bilinear, masks nearest bằng Pillow để khớp hàm restore Task 3; padding zero căn giữa, kích thước resize dùng round().
- Train affine quanh tâm ảnh, thông số uniform trong khoảng YAML, áp dụng cho image/mask cùng matrix; brightness là cộng trên [0,1], contrast là nhân `(1+delta)`, clip [0,1]. Mỗi mẫu train áp dụng các phép này; YAML chưa quy định xác suất riêng. Sau đó lặp 3 kênh và ImageNet normalize. Không flip.
- Validation/test không augmentation. Padding zero là trước ImageNet normalization; giá trị tensor padding tương ứng `-mean/std`, không phải zero.
- DICOM chỉ hỗ trợ single-frame MONOCHROME1/2: modality LUT/rescale, đảo MONOCHROME1, rồi percentile protocol; không thêm VOI/windowing. Multi-frame/enhanced/color bị từ chối. Compressed DICOM có thể cần codec ngoài; chưa thử dữ liệu DICOM thật. RGBA PNG phải opaque; alpha khác 255 bị từ chối, không âm thầm composite.

## Handoff cho Task 3

1. Metrics hiện chưa nhận validity/status đầy đủ: cần bỏ qua `unverified`, không ghi false positive như confirmed absent. Dùng `metadata.label_status` và `valid_channels`; hiện reader không phát sinh confirmed absent.
2. Dùng `original_shape` và geometry không augmentation của val/test. Đã kiểm thử round-trip mask tổng hợp với `restore_mask_to_original` hiện tại. Khi cải tiến evaluator, nên dùng metadata padding/resize chính xác thay vì tự suy lại.
3. Muốn so sánh trực tiếp với GT ảnh gốc, gọi `rasterize()` từ annotation và original shape; đừng coi mask downsample rồi upsample là GT nguyên vẹn.
4. `evaluate_s0.py` trên main vẫn chưa nối inference checkpoint. Task 1 không sửa metrics hay placeholder này.
5. Final test phải tạo Dataset với `split='test', allow_holdout=True` rõ ràng; không có factory train nào tự mở test.

## Kiểm chứng và giới hạn

- Toàn bộ pytest: **27 passed** (gồm 15 trường hợp test_data và 12 test metrics có sẵn).
- Ruff check và format toàn bộ src/scripts/tests đạt; compileall đạt.
- Smoke với trainer trên remote-tracking branch `origin/feat/s0-model-training`, commit `d9dc3775a430f8ef4fbf1a8e60d8ab416b8124b5`: batch validation, masked loss forward/backward, gradient kênh unverified bằng zero, reject holdout đều đạt. Không merge nhánh, không tải ImageNet weights, không chạy full training. Script smoke local ở `.local/task1_trainer_smoke.py`.
- Đối chiếu tham chiếu 196/49 ảnh qua ZIP directory; kiểm tra pixel/overlay **3 ảnh train**. Mỗi ảnh có 20 mask dương, một ảnh có 1 điểm L10 ngoài canvas. Shapes output đúng. Đã xem 6 overlay trước/sau augmentation; không thấy lệch ảnh–mask rõ ràng trong mẫu này.
- Chưa full dataset QA, chưa kiểm tra pixel trùng giữa split, chưa xác minh patient grouping, chưa kiểm tra CRC/hash tất cả ảnh, chưa GPU hoặc full pipeline Task 4. Không tuyên bố sẵn sàng final benchmark chỉ dựa trên sample QA.
- Môi trường kiểm chứng: Python 3.12.15, torch 2.15.0 CPU, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0, pydicom 3.0.2. CI repo đang dùng torch 2.5.1; chưa chạy remote CI. Task 4 cần thống nhất dependency lock trước run chính thức.

## Việc còn lại trước run S0 chính thức

- Task 2/4 tích hợp trên nhánh chung; giữ API batch và reproducibility như trên.
- Task 3 bổ sung validity-aware metric accumulator theo contract của Trainer.
- Review QA nhãn theo protocol và xác nhận giới hạn grouping; full QA là bước riêng chưa chạy vì yêu cầu kiểm tra dữ liệu có giới hạn.
- Lưu resolved paths/config, annotation/split hash và dataset provenance khi chạy; không đưa raw data, manifest có ID, overlay hay checkpoint vào Git.

Tham khảo cách đọc/rasterize: https://github.com/vinbigdata-medical/MIDL2021-VinDr-RibCXR/blob/main/cvcore/data/multi_rib_dataset.py và `visualize.ipynb` cùng repo. Preprocessing/split tuân protocol nhóm, không sao chép augmentation/validation split của tác giả.
