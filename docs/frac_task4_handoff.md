# FRAC-04 · Liên kết ổ gãy với xương sườn và đánh giá tích hợp

- **Mốc bàn giao**: 2026-12-21, Codex, nhánh `main`. Snapshot huấn luyện F0 `83d42c5`, F1 `98d0ed1`, giao thức v1.1 và FRAC-XRAYDAR-v1.
- **Trạng thái**: sẵn sàng nhận bàn giao từ FRAC-03. Phần triển khai association, đánh giá test và nhãn số sườn tham chiếu thuộc bước tiếp theo.
- **Nguồn cần đọc**: [giao thức detector](RibMap-X_experiment_protocol.md#frac-xraydar-v1--det-f0), [kết quả F0/F1](frac_task3_handoff.md#kết-quả-f0-và-f1-trên-uit-hpc), [bộ DRR](frac_task2_handoff.md), [mô hình phân đoạn S1](s1_task3_handoff.md), [quy cách Hugging Face](huggingface.md#bộ-phát-hành-detector-frac-03).

## 1. Phạm vi và đầu vào bàn giao

FRAC-03 cung cấp hai detector một lớp và kết quả validation đối chứng. Ưu tiên F0 theo FROC trung bình, giữ F1-PROJECTED cho đối chứng. FRAC-04 nhận đầu ra detector và segmentation để triển khai liên kết giải phẫu.

| Đầu vào | Nơi lấy và mục đích |
|---|---|
| **F0**, detector ưu tiên theo tiêu chí FROC khóa trước | `ribmap-x-team/rib-frac-det-f0` là tên đích dự kiến. Dùng trọng số `model.safetensors` trong bộ phát hành local cho đến khi có revision Hub. |
| **F1-PROJECTED**, detector so sánh | `ribmap-x-team/rib-frac-det-f1-projected` là tên đích dự kiến. Dùng trọng số **fine-tune** từ bộ phát hành, nguồn khởi tạo pretrain đã được kiểm tra. |
| Mô hình phân đoạn và đánh số | Dùng checkpoint phân đoạn được nhóm chọn và pin riêng `repo_id`, revision đầy đủ và tên file. [Bàn giao S1](s1_task3_handoff.md) và [S0/S1 ablation](eval_ablation_handoff.md). |
| X-Raydar | Manifest tại `/datastore/khanhnd/vixray/data/fracture/releases/xraydar_v1.json`, SHA-256 `7233fa34abf6ae384c9ef2759fb5874318432f8da87e8101207e3bf3665a0635`. Tập validation có 149 ảnh và 23 box, tập test 188 ảnh còn giữ riêng. |
| DRR kiểm tra liên kết | Dùng `/datastore/khanhnd/vixray/data/drr_pa_v1/` và `/datastore/khanhnd/vixray/data/fracture/releases/drr_projected/detector_projected.json`, SHA-256 của JSON `6ce6d042d36deaca06f69baf565ca5a7a13a60944380b485dd294e5bf31f8eb3`. Log F1 xác nhận đã dùng manifest. Bản JSON toàn bộ và `qa.json` cần lấy từ HPC nếu nhóm làm phép phân tích theo ca. |

Checkpoint huấn luyện và provenance đầy đủ được lưu trong hai run `XRAYDAR-DET-F0-42-001` và `XRAYDAR-DET-F1-PROJECTED-42-001`. Bản tải F1 ở local có thể nằm trực tiếp dưới `experiments/runs/`, gồm `pipeline_metadata.json`, `pretrain/` và `finetune/`. Xác định run qua `identity.run_id` và SHA-256. [Đường dẫn và hash checkpoint](frac_task3_handoff.md#kết-quả-f0-và-f1-trên-uit-hpc).

## 2. Hợp đồng tọa độ và nhãn

- Cả hai mô hình nhận **cùng ảnh nguồn và cùng quy ước trái/phải**. Ghi riêng hình học resize/padding của mỗi mô hình. Đưa mask và box về cùng lưới ảnh gốc `H × W` trước khi tính giao nhau hoặc khoảng cách. Không ghép trực tiếp từ lưới 512 của segmentation sang lưới 2048 của detector.
- Detector trả class ID 1, score và box `[x0,y0,x1,y1)` theo pixel ảnh gốc sau `ribmapx.detection.data.restore`. Giữ score thô và threshold đã khóa. Score chưa được hiệu chuẩn xác suất.
- Segmentation trả 20 kênh sigmoid độc lập theo thứ tự `R1..R10, L1..L10`. Giữ chồng lấp giữa các kênh. Cho phép `unassigned` với box sát nhiều sườn, ngoài phạm vi nhãn 20 sườn, lệch hệ tọa độ hoặc thiếu bằng chứng. Ghi `rib_candidates`, điểm của từng ứng viên, quyết định cuối và lý do. Không suy luận số sườn từ class detector.

## 3. Mã nguồn và giao diện

| Thành phần | Hợp đồng dùng lại |
|---|---|
| `src/ribmapx/detection/data.py` | `prepare(image, boxes, ignore, config, train=False)` nhận ảnh xám 2D và trả tensor `float32` dạng `3 × 2048 × 2048`, target và hình học ảnh. `restore(prediction, geometry)` trả `boxes` dạng `N × 4`, `scores` và `labels` dạng `N`. |
| `src/ribmapx/detection/model.py` | `FractureDetector(config, pretrained=False)` nạp state dict từ `model.safetensors` với `strict=True`. Đoạn mã chạy mẫu nằm ở Model Card. |
| `src/ribmapx/evaluation/fracture.py` | `evaluate_detections` nhận box không gian ảnh gốc và target, gồm các vùng ignore. Dùng metric khóa của detector trước khi thêm metric association. |
| `scripts/prepare_hf_fracture_release.py` | Tạo bộ file cho hai Hub Model repositories từ checkpoint đã chọn trên validation. [Lệnh tái lập](huggingface.md#bộ-phát-hành-detector-frac-03). |

## 4. Chuyển giao dữ liệu và trọng số

- **GitHub** giữ mã, cấu hình và tài liệu. **HF** dành cho hai bộ weight-only ở `output/hf_realese_frac/` tại máy phát triển. Ghi full HF revision sau khi nhóm xuất bản. Mỗi thư mục con là một repo, ngoài ra file `paired_validation.json` ở thư mục cha để đối chiếu nội bộ.
- **HPC** là đường chuyển giao chính. Nếu thành viên có quyền đọc HPC, dùng các đường dẫn ở mục 1 và các hash khóa. **Drive hạn chế của nhóm** chỉ cần nếu thành viên không có quyền HPC và việc chuyển được phép. Khi đó dùng thư mục `RibMap-X/FRAC-04/Restricted/`, giữ nguyên tên `xraydar_v1.json`, `detector_projected.json`, `qa.json` và `drr_pa_v1.tar.gz` nếu cần gói DRR. Có thể tham chiếu [gói DRR S1 đã có trên Drive](https://drive.google.com/file/d/1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m/view) thay vì sao chép lại.
- Nguồn PNG và CT được tham chiếu từ các bộ phát hành gốc. Quyền sử dụng học thuật phi thương mại và điều kiện chia sẻ của từng nguồn áp dụng. Các báo cáo lâm sàng gốc, ảnh hay ID theo ca không đi trong gói HF model. [X-Raydar](https://huggingface.co/datasets/dnamodel/xraydar-multimodal) · [RibFrac](https://zenodo.org/records/3893508).

Split X-Raydar đã khóa bằng SHA-256 `e99dc2522bfbbb1ca5db799eec77578d115d61e22bdd142ad3084b9d90193823`. [SHA-256 file model và DRR](HANDOFF_INDEX.md#2-git-tracked-splits--off-git-shared-team-artifacts).

Sau khi lấy các file trên HPC, đối chiếu SHA với mục 1. Với mỗi model folder đã bàn giao, đối chiếu sáu file với danh sách trong Model Card và chạy `sha256sum -c SHA256SUMS` từ thư mục model trên Linux. File kiểm tra bao phủ năm file còn lại.

## 5. Xác minh và giới hạn

- Log và checkpoint của cả hai job UIT-HPC xác nhận huấn luyện đã hoàn tất với seed 42. H200 MIG dùng Torch 2.5.1+cu121 và TorchVision 0.20.1+cu121. Cùng cấu hình và tập thật, hai run ghi snapshot Git khác nhau. Checkpoint F1 fine-tune trỏ đúng best của pretrain. [Telemetries và SHA từng stage](frac_task3_handoff.md#kết-quả-f0-và-f1-trên-uit-hpc).
- Gói weight-only được nạp lại với `strict=True`. Trên cùng ảnh tổng hợp 2048 px, tensor dự đoán trước và sau xuất file giống nhau. Xác minh này kiểm tra việc chuyển định dạng. Kết quả chất lượng detector đến từ validation X-Raydar có 23 box và thiếu box nhỏ hơn 32 px.
- Bản bàn giao đạt 362 kiểm thử với hai cảnh báo NumPy/nibabel trong test DRR. `ruff check src scripts tests` và `ruff format --check src scripts tests` đạt. Kiểm tra SHA của toàn bộ gói model đạt.
- F1 có AP50 cao hơn, F0 có FROC trung bình cao hơn. Tập test 188 ảnh còn giữ riêng và chưa dùng để chọn mô hình. Chưa có ước lượng hiệu quả trên bệnh nhân độc lập.

## 6. Checklist cho người nhận FRAC-04

- [ ] **Xác minh đầu-cuối trước khi mở test.** Nạp đúng hai model release và segmentation, kiểm tra SHA-256, chạy ảnh có tỷ lệ dọc/ngang và kiểm thử box gần padding, L/R, hai sườn chồng lấp, hình thiếu mask và box ngoài phạm vi. Đối chiếu kết quả trên ảnh gốc bằng overlay trong vùng riêng của nhóm.
- [ ] **Khóa cách liên kết trên dữ liệu phát triển.** Thử giao giữa box và mask, khoảng cách đến đường giữa của sườn, độ chênh điểm hai ứng viên và phương án từ chối. Lưu trọng số, ngưỡng, quy tắc hòa, ảnh kiểm thử và SHA cấu hình. F1 ở score 0,5 không phát hiện box nào trên validation. Nếu đánh giá ngưỡng khác, chọn trên validation dưới ngân sách báo nhầm đã định trước rồi khóa ngưỡng trước test.
- [ ] **Định nghĩa ba loại kết quả.** Đo phát hiện box (AP, recall, FROC, FP/ảnh), liên kết trên box thật hoặc box dự đoán đã ghép đúng (laterality, đúng số sườn, coverage và tỷ lệ từ chối), và kết quả đầu-cuối (vừa đúng vị trí vừa đúng sườn). Công bố mẫu số từng chỉ số. Báo cáo DRR và ảnh thật riêng. ID sườn suy ra từ CT/mask DRR dùng cho đánh giá hình học. Cần nhãn chuyên gia riêng nếu báo cáo độ đúng số sườn trên X-Raydar.
- [ ] **Khóa lượt đánh giá cuối.** Dùng một lượt với test X-Raydar đã giữ riêng sau khi chốt checkpoint và ngưỡng. Báo cáo phạm vi ở cấp ảnh do bản nguồn thiếu mã bệnh nhân. Giữ holdout VinDr-RibCXR trong giao thức segmentation. [Hướng dẫn CLAIM](https://github.com/RSNA/CLAIM/blob/main/claim_full.md).
- [ ] **Bàn giao đầu ra.** Lưu cấu hình, phiên bản model/weights, SHA split, metric tổng hợp, mô tả lỗi và ca từ chối. Giữ file theo ca và overlay ở HPC hoặc không gian nhóm được phép. Cập nhật handoff và chạy kiểm thử khi hoàn tất.
