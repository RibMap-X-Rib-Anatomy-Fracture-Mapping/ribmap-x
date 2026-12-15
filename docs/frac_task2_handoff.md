# FRAC-02 — Chiếu từng ổ gãy lên DRR PA

**Thành Nguyên · Trạng thái: có pipeline, chưa nghiệm thu bộ nhãn detector trên dữ liệu thật.** BBox cho biết tia nào đi qua vùng gãy đã chú giải trên CT; nó không chứng minh có dấu gãy nhìn thấy được trên DRR. Không huấn luyện FRAC-03, không liên kết đầu ra mô hình FRAC-04.

## Kết quả và giới hạn

Checkout bàn giao local: `/Users/thanhnguyen/ribmap-x`. Bộ S1 đã giải nén tại `data/frac02-s1/`; dùng `S1=data/frac02-s1/drr_manifest.json` từ thư mục gốc checkout. Không cần tải lại ảnh.

| Hạng mục | Bằng chứng / kết luận |
|---|---|
| Ảnh S1 hiện có | Đã tải `drr_pa_v1.tar.gz` từ [PA_DDR_Dataset](https://drive.google.com/drive/folders/1gonOHUxcxP48G5_oZABSvV9PZW8AhFBm). SHA-256 archive `15efa73f2f08dcba7b1b8a7a580aa3f80d19353c89f025e2a3a56bd36801e685` khớp [báo cáo HPC](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/blob/33d260fb5db202d84bda7fdd9bb35458bdb80591/docs/s1_drr_hpc_run_report.json). Manifest `1e75441f87e42306c282097f026a32c49b79d93af5471554155b8a518f0e6f8b`: 647 ảnh, 646 đạt QA giải phẫu (516 train, 130 val), 1 loại. Không render lại bộ ảnh này. |
| Đầu vào FRAC-01 | [Handoff PR #17 tại `bd30925`](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/blob/bd309258fe25e7f3a3ecb99724945a471f416526/docs/frac_task1_handoff.md): 500 CT khớp **header**, 489 ghép được PA. Đây không phải 489 ca đã kiểm volume hay đã duyệt visibility. Pilot local đã chạy `audit_ct` từ đúng commit đó trên 4 ca train có đủ CT gốc, mask RibFrac và mask RibSeg. |
| Mức kiểm chứng | Test bằng phantom: ba ổ cùng xương, chồng theo độ sâu, tia xiên, sát biên/ngoài detector, ổ dưới ngưỡng, rib ID mơ hồ; round-trip NIfTI → ảnh do renderer S1 xuất → nhãn duyệt. Không dùng phantom làm dữ liệu train. |
| Nhãn cho detector | 4 ca train thật, 29 ổ → 29 BBox ứng viên, 6 ổ có mask giao với ít nhất một ổ khác, **0 BBox được phát hành**. Chưa có người duyệt khả năng quan sát. |

## Pilot đã chạy (chỉ train)

**Gói cần duyệt:** `outputs/frac02-pilot-train-02/`. Gói này bao gồm ca đầu tiên và 3 ca bổ sung, không cộng dồn hai pilot. Cả 4 thuộc official train và S1 train. Đã đối chiếu checksum 4 ảnh gốc, 29 mask, BBox trên raster, kích thước 4 overlay và 29 khóa duyệt. Có 28/29 ổ đủ overlap 3D để gán rib ID tham chiếu; 1 ổ không đủ bằng chứng nên giữ `null`. Ở ngưỡng thử 0,1 mm không mất ổ; tăng lên 0,5 mm làm giảm diện tích mask của 22/29 ổ nhưng không làm mất toàn bộ ổ nào. Chưa khóa ngưỡng chỉ dựa vào pilot này.

Đầu vào audit và danh sách ca đã chọn: `data/frac02-pilot-audit-02/{ct_manifest,projection-inputs}.json`. Người duyệt dùng ảnh PA gốc trước, đối chiếu CT rồi xem overlay, lưu quyết định vào **bản sao** của `outputs/frac02-pilot-train-02/review_template.json`. Dùng đúng `projection-inputs.json` của đợt 02 khi xuất lại với `--reviews`. Không tái sử dụng phiếu của đợt 01.

Artifact local: `outputs/frac02-pilot-train-01/`. Gói này gồm `manifest.json`, hai mask, một overlay, `review_template.json`, `qa.json` và `detector.json` rỗng. Ảnh PA gốc không thay đổi. Hai ID tham chiếu 3D là L3 và L4, **không phải** kết luận lâm sàng. Ở ngưỡng khảo sát 0,1 mm, hai vùng chiếm lần lượt 575 và 503 pixel; chỉ cần tia giao dương là 577 và 503; áp ngưỡng toàn xương 0,5 mm trên cùng các tia là 567 và 503. Không khóa ngưỡng theo kết quả của hai ổ.

Đầu vào nằm trong `data/frac02-pilot-inputs/`: CT lẻ từ [mirror RibFrac](https://huggingface.co/datasets/MedOtter/RibFrac2020), nhãn giải phẫu từ [RibSeg v2](https://github.com/HINTLab/RibSeg/tree/ribsegv2), CSV và instance mask từ [Zenodo train part 1](https://zenodo.org/records/3893508). Byte CT và RibSeg khớp SHA-256 trong bản ghi S1; CSV và ZIP nhãn khớp SHA-256 của PR #17 trước khi trích mask. Giữ các file lâm sàng và ID ca ngoài Git.

Để tái lập: trên checkout FRAC-01 ở commit trên, chạy `inspect_fracture.py --ct-root "$RAW" --allow-missing --output-dir "$AUDIT"` bằng Python; `$RAW` chứa ba NIfTI, CSV chính thức, `ribseg_ct_v1.json` và `drr_manifest.json` như hướng dẫn PR #17. Hoặc gọi trực tiếp `ribmapx.preprocessing.fracture_data.audit_ct(Path(RAW))` rồi lưu kết quả JSON vào `$AUDIT/ct_manifest.json` (cách dùng cho pilot; không cần dữ liệu CXR). Với cây dữ liệu **không thay đổi** từ lần audit, chạy từ repo FRAC-02:

```bash
python scripts/prepare_frac02_inputs.py --audit "$AUDIT/ct_manifest.json" \
  --root "$RAW" --s1-manifest "$S1" --case "$CASE" \
  --verified-by "$SOURCE_VERIFIER" --output "$FRAC01"
```

Lặp `--case` để chọn nhiều ca. `$SOURCE_VERIFIER` ghi người hoặc quy trình đã đối chiếu nguồn, không phải người duyệt visibility. Nếu volume/CSV thay đổi phải đối chiếu checksum nguồn và chạy lại audit; audit PR #17 không tự chứng nhận byte fracture mask. Adapter không nhận báo cáo chỉ có header, ca test, PA không hợp lệ hoặc ca không có trong roster. Pilot chọn ca đồng thời thuộc **official train** và **S1 train**. Detector luôn theo official split RibFrac. Một ảnh official val từng nằm trong S1 train không phải holdout độc lập cho hệ thống tích hợp dùng checkpoint S1.

## Đầu vào FRAC-02

Dùng `drr_manifest.json` gốc nằm cùng cây `images/` sau khi giải nén archive S1. Camera và split đọc trực tiếp từ `configs/drr/pa_calibrated_v1.yaml` và `configs/splits/ribseg_ct_v1.json`. Không tạo split mới. Dùng Python ≥3.11 và dependencies trong `pyproject.toml` (`python -m pip install -e .`; cài `pytest` để chạy test).

`--frac01` là **bản xuất JSON từ kết quả audit được người phụ trách duyệt**, không phải chức năng tự xác minh nhãn y khoa. Chỉ chuyển định dạng từ audit gốc; không tự đặt `verified` dựa trên tên file, checksum mới tính hay split S1. Không có audit thì dừng. Đơn vị bàn giao giữ bản audit gốc để đối chiếu `verification_ref`.

| Trường | Ý nghĩa |
|---|---|
| `verification_ref`, `verified_by` | Chuỗi không rỗng: định danh/đường dẫn đến bản audit FRAC-01 bất biến, người chịu trách nhiệm. |
| `cases` | Mỗi `ct_id` đúng một lần, `status: "verified"`. `split` là phân vùng S1 để kiểm tra ảnh nguồn; `official_split` là phân vùng FRAC-01 (`train`/`val`) để xuất nhãn detector. |
| `ct_path`, `ribseg_path`, `fracture_path` | NIfTI-1 `.nii` hoặc `.nii.gz`; đường dẫn tuyệt đối hoặc tương đối với JSON FRAC-01. RibSeg là ID giải phẫu **gốc** 0–24, không phải 20 kênh S1. |
| `ct_sha256`, `ribseg_sha256`, `fracture_sha256` | Digest của **byte file gốc**, gồm cả gzip wrapper. CT và RibSeg còn phải khớp hai digest nguồn trong chính bản ghi ảnh S1. |
| `instance_ids` | Danh sách đầy đủ ID nguyên dương riêng biệt trong fracture volume, nền = 0. Không dùng mã loại gãy, bản đồ semantic hay component tự tách thay cho ID ổ. Danh sách rỗng không tự tạo ảnh âm cho detector. |

`fracture_inputs.py` kiểm tra ảnh PNG xám 16-bit, SHA và kích thước; đối chiếu shape, affine kể cả origin và sai lệch tích lũy trên toàn lưới sau hoán vị/lật lossless về LPS. Không nội suy nhãn. Từ chối lưới xiên/shear không phù hợp hình học chỉ dùng spacing của S1. `fracture_projection.py` lấy đúng ray qua tâm pixel của renderer: tâm camera theo các xương đích S1, không theo ổ gãy hoặc floating ribs. Đối chiếu pose, detector, spacing, ribcage bbox với `effective_geometry` đã lưu, không so thời gian render/thiết bị.

## Cách chạy và duyệt

Từ repo root, đặt `FRAC01` tới bản xuất đã duyệt, `S1` tới `drr_manifest.json`, và `HIT_MM` tới **ngưỡng dương tính bằng mm** đang khảo sát hoặc đã khóa. Mỗi lần chạy phải dùng thư mục output mới. Không đưa NIfTI, ảnh hay nhãn bệnh nhân lên Git.

```bash
python scripts/generate_fracture_drr.py --frac01 "$FRAC01" --s1-manifest "$S1" \
  --threshold-mm "$HIT_MM" --output outputs/frac02-candidates
cp outputs/frac02-candidates/review_template.json outputs/frac02-reviews.json
# Người duyệt điền decision và reviewer trong bản sao, không sửa các ID/review_key.
python scripts/generate_fracture_drr.py --frac01 "$FRAC01" --s1-manifest "$S1" \
  --threshold-mm "$HIT_MM" --reviews outputs/frac02-reviews.json --output outputs/frac02-reviewed
```

1. **Chọn ngưỡng trên pilot train đã xác minh.** Tính tổng chiều dài vật lý bên trong voxel của *chính ID đó* dọc mỗi ray, kể cả nhiều đoạn rời nhau. `threshold_qa` so số pixel tại mọi hit dương, tại ngưỡng chọn và tại ngưỡng toàn xương của S1 (0,5 mm) trên cùng các chord. Không sao chép ngưỡng S1. Chạy các ngưỡng ứng viên ở thư mục khác nhau; so theo thể tích/voxel_count và các ổ nhỏ, xem BBox tăng vì tia sượt hay mất ổ thật. `no_detector_ray_hit` khác `below_selected_threshold`; hạ ngưỡng không khôi phục ổ nằm giữa các tia. Khóa ngưỡng và lý do trước khi áp dụng cho val. Không có ngưỡng lâm sàng mặc định.
2. **Kiểm tra tọa độ và bằng chứng nhìn thấy.** Đọc ảnh PA nguyên bản trước, sau đó bật overlay và mask của từng ID; đối chiếu CT, xương, bên, mức trên/dưới, clipping. Kiểm tra `overlap_pixels` và `overlapping_instance_ids`: không coi giao BBox hoặc chồng hình là hai ổ phân biệt được. `visible_aligned` chỉ khi người duyệt xác nhận cả tọa độ, kích thước box và dấu gãy định vị riêng được trên ảnh. `not_visible_aligned` khi đúng vị trí nhưng không thấy; `ambiguous` khi không chắc; `misaligned` khi lệch. Giữ `unreviewed` nếu chưa đọc. Ghi tên/ID người duyệt. Khi ảnh, nguồn, mask, ngưỡng hoặc manifest thay đổi, phải dùng template mới và duyệt lại.
3. **Rib ID là tham chiếu độc lập.** Đếm trên voxel 3D của ổ; gán khi chỉ giao một ID trong 24 xương và hơn một nửa số voxel của ổ thuộc xương đó. Giữ `null` kèm số voxel theo từng xương/nền nếu không đủ hoặc giao nhiều xương. Không suy đoán xương từ ảnh PA; `null` không phủ nhận ổ gãy mà người duyệt nhìn thấy.
4. **Xuất cho detector theo ảnh đầy đủ.** Chỉ xuất box `visible_aligned`. Nếu một ổ cùng ảnh bị mất, mơ hồ, lệch hoặc chưa đọc thì giữ lại **toàn ảnh** ở khu QA, tránh biến vùng chưa xác định thành nền. Các ảnh không có box đã duyệt không được xuất thành âm tính. Thiếu digest, sai split, sai geometry, ID thừa/thiếu hoặc review cũ làm lần chạy thất bại; không công bố output dở dang.

## Sản phẩm mỗi lần chạy

| Đường dẫn | Dùng để làm gì |
|---|---|
| `manifest.json` | Provenance FRAC-01/S1/camera/split và ngưỡng. Lần theo `case.ct_id`, `source.fracture_path` + digest + `lesions[].instance_id` về NIfTI gốc; `image_relpath` tính từ thư mục S1. Mỗi ổ có mask, BBox hoặc `null`, rib ID và bằng chứng, QA, quyết định duyệt. |
| `masks/<sample>_<instance>.png`, `overlays/<sample>.png` | Mask nhị phân độc lập cùng lưới `(H,W)` của ảnh gốc; overlay ghi BBox và số instance, chỉ dùng để đọc QA. |
| `review_template.json`, `qa.json` | Phiếu duyệt và thống kê số ca, ổ, box ứng viên, ổ mất/chồng, rib ID được gán, quyết định và số ảnh/box thực xuất. |
| `detector.json` | Danh sách ảnh theo `train`/`val`, trỏ tới PNG S1 gốc trên máy chạy (nếu di chuyển thì đối chiếu lại bằng `image_sha256`), mỗi `boxes[]` có `instance_id`, `rib_id`, `bbox_xyxy=[x0,y0,x1,y1]` **pixel, max loại trừ**, gốc trái trên. Chỉ đây là nhãn dành cho FRAC-03; không lấy BBox thô trong manifest để train. |

## Kiểm tra lại

Các test dùng phantom, tách biệt với pilot thật ở trên. Kiểm registrar S1 bằng lệnh thứ hai trước khi dùng archive khác. Hash byte của manifest pilot là `a9edd6fcdf9e8d485982cec2148727e0f98d922e28038ee5e08064e44feaa69d`, khác với hash JSON canonical lưu trong manifest.

```bash
python -m pytest -q tests/test_frac02_inputs.py tests/test_fracture_projection.py tests/test_fracture_drr_pipeline.py
python scripts/render_drr_dataset.py --verify-manifest "$S1" \
  --split-manifest configs/splits/ribseg_ct_v1.json --verify-checksums
```

Để nghiệm thu: người đọc có chuyên môn duyệt pilot từ ảnh PA gốc, đối chiếu mask/overlay và CT; mở rộng pilot train để khóa ngưỡng rồi áp dụng cho các ca còn lại có volume đã kiểm. Bàn giao quyết định theo từng ổ và `detector.json` đã lọc. Không dùng ứng viên chưa duyệt để train FRAC-03.
