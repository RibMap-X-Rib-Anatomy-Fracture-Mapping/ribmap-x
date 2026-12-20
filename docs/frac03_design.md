# FRAC-03 · Phát hiện vùng gãy xương sườn nhỏ trên X-quang

**Chốt một kiến trúc cho thí nghiệm thăm dò** — Faster R-CNN ResNet-50 FPN v2, khởi tạo COCO, một lớp đích `rib_fracture`, ảnh toàn trường 2048 × 2048. [Cấu hình](../configs/detection/frac03.yaml) áp dụng cho cả F0 và F1. Đây là quyết định thiết kế có thể kiểm chứng. Chưa có bằng chứng mô hình đạt SOTA trên RibMap-X hoặc phát hiện được mọi đường gãy.

**Trạng thái dữ liệu** — [Phụ lục FRAC-01](RibMap-X_experiment_protocol.md#frac-01-v1--phụ-lục-kiểm-kê-và-quyết-định-khả-thi-15122026) vẫn khóa huấn luyện. Tài liệu này đề xuất quy trình để duyệt và không cấp quyền chạy. Không dùng CANDID-PTX. Giữ nguyên nhánh SEG và mọi tập test.

## Căn cứ lựa chọn

| Bằng chứng | Quyết định cho RibMap-X |
|---|---|
| [JMIR Medical Informatics, 2026](https://medinform.jmir.org/2026/1/e77965/) dùng Faster R-CNN ResNet-50. Trong đánh giá hồi cứu, độ nhạy theo tổn thương đạt 0,77 ở 1 FP/ảnh, với IoU ≥ 0,50. Đánh giá tiến cứu dùng đơn vị ca. | Có tiền lệ trực tiếp trên phim ngực. Báo cáo riêng độ nhạy theo ổ gãy và số báo động giả. Không lấy con số công bố làm mục tiêu bảo đảm trên tập của nhóm. |
| [J. Clin. Med., 2024](https://www.mdpi.com/2077-0383/13/13/3850) dùng Faster R-CNN ResNet-101 FPN và loại ca không xác định rõ đường gãy ngay cả khi đối chiếu CT. [BMC Medical Imaging, 2023](https://link.springer.com/article/10.1186/s12880-023-00975-x) thử YOLOv3 với 918 phim gãy trong tập train. | Khác số ca, cách lọc và tiêu chuẩn tham chiếu. Không xếp hạng hai họ detector theo những số đo đó. Giữ một đối chứng vì ưu tiên của nhóm là độ nhạy ở mức FP thấp. |
| [FPN](https://arxiv.org/abs/1612.03144) khai thác đặc trưng nhiều tỷ lệ. [TorchVision v2](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html) công bố box AP 46,7 so với 37,0 cho [bản đầu](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html) trên COCO-val2017. | Ưu tiên v2 có sẵn trọng số cho backbone, FPN, RPN và đầu trích đặc trưng RoI. Chênh lệch COCO chưa chứng minh lợi ích trên X-quang. |
| [ORF-Netv2](https://arxiv.org/abs/2306.13301) khai thác nhiều loại giám sát trên dữ liệu gãy xương. [ReDHF, preprint 2026](https://arxiv.org/abs/2611.07994) giữ đặc trưng độ phân giải cao trong DETR, đánh giá trên AI-TOD-v2, VisDrone và SODA-D. [SAHI](https://arxiv.org/abs/2202.06934) dùng ảnh cắt cho vật thể nhỏ. | Giữ tầng P2 bước 4 px. Chưa có cơ sở thêm cơ chế học nhãn yếu, transformer hay cắt ô vào thí nghiệm chính. Cắt ô có thể làm mất bối cảnh, chia đôi tổn thương và tạo FP trùng. Chỉ xem xét trong thí nghiệm phụ nếu phân tích lỗi trên train cho thấy nhu cầu. |

### Giới hạn quyết định là nhãn tham chiếu

[FRAC-01](frac_task1_handoff.md) ghi nhận 14.640 phim nội bộ, trong đó 88 phim có ứng viên dương. Chỉ 24 phim train, 6 phim validation và 6 phim test nội bộ có ít nhất một cụm được nhiều người đọc ủng hộ. Số cụm được ủng hộ tương ứng là 42, 10 và 11. Trên cả ba tập, 72 phim dương có ít nhất một cụm cần đọc lại. Các con số này lấy từ kiểm kê, chưa phải số mẫu qua duyệt. Nếu validation chỉ còn 10 ổ gãy, một ổ thay đổi recall 10 điểm phần trăm. Không chọn họ kiến trúc qua nhiều lần thử trên 6 phim.

[VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) yêu cầu quyền truy cập. Bản ảnh 384 ép vuông chỉ phục vụ kiểm kê. Dùng DICOM gốc đã xác thực và box do người đọc xác nhận trong hệ pixel ảnh gốc. Không phóng to PNG 384 để thay DICOM. Bề rộng box, độ mảnh đường gãy và khả năng nhìn thấy là ba đại lượng khác nhau.

[FRAC-02](frac_task2_handoff.md) đã chiếu thử 29 ứng viên trên 4 CT train. Số box phát hành từ đợt này bằng 0. Chiếu đúng hình học chưa xác nhận ổ gãy nhìn thấy. DRR 512 đã được tạo sẵn, tăng kích thước lên 2048 chỉ để dùng chung detector. Không tự sinh thêm chi tiết hay tăng độ phân giải vật lý của DRR.

## Thiết kế đã khóa trong mã

- **Độc lập với U-Net++**. Detector nhận ảnh xám lặp 3 kênh. Không lấy mask, số sườn, trọng số hoặc vùng quan tâm do SEG dự đoán. Mask S1 chỉ được đối chiếu SHA-256 khi xác minh nguồn DRR. Không loại sườn 11, 12 khỏi nhiệm vụ phát hiện.
- **Ảnh**. DICOM một frame đơn sắc, modality LUT hoặc rescale rồi đảo MONOCHROME1. Clip P1/P99 từng ảnh, đưa về [0,1], resize song tuyến tính giữ tỷ lệ, đệm 0 ở giữa khung 2048. Chuẩn hóa ImageNet một lần trong TorchVision. Giữ nguyên tọa độ box dạng số thực `[x0,y0,x1,y1)`. Dùng đúng chiều cao và rộng sau làm tròn khi đổi hệ tọa độ.
- **Train**. Lấy mẫu đều góc ±5°, dịch ±3%, tỷ lệ 0,95–1,05, sáng và tương phản ±10%. Biến đổi bốn góc của box dương và box cần bỏ qua bằng cùng ma trận với ảnh. Nếu bất kỳ box nào bị cắt, bỏ phép biến đổi hình học đó. Không lật, không augment validation.
- **Đề xuất**. P2–P6 có bước 4, 8, 16, 32, 64 px. Mỗi tầng có 5 cạnh danh định bằng bước nhân với 1, 2, 3, 4, 8. Tỷ lệ cao/rộng 0,5 / 1 / 2. Giữ cả năm cỡ gốc 32–512. Nhân bản kênh objectness và từng nhóm bốn delta theo đúng thứ tự tỷ lệ rồi kích thước. Các bản sao học độc lập. Trước NMS giữ tối đa 5.000 ứng viên mỗi tầng, sau NMS 0,7 giữ 2.000. Đầu cuối NMS 0,5, giữ tối đa 100 box/ảnh, ngưỡng đầu vào đánh giá 0.
- **Phân lớp**. Thay predictor bằng hai chỉ mục TorchVision, 0 dành cho nền và 1 cho `rib_fracture`. Giữ bốn loss gốc của Faster R-CNN gồm objectness, hồi quy RPN, phân lớp RoI và hồi quy RoI. Cố định thống kê BatchNorm, chỉ mở layer2–4 của ResNet và các tầng FPN/RPN/RoI. Không thay đổi 20 kênh sigmoid hay loss của SEG.
- **Giảm lệch lớp**. Mỗi epoch đi qua mọi phim dương đúng một lần và lấy ngẫu nhiên không hoàn lại tối đa ba phim âm đã xác nhận trên mỗi phim dương. Tập train RibFrac chính thức có thể toàn dương. Validation luôn dùng toàn bộ phim đã duyệt, kể cả âm tính. Cả hai tập validation phải có dương và âm để quan sát FP. Điểm đầu ra chưa được hiệu chuẩn xác suất khi thay đổi tỷ lệ lấy mẫu.
- **Tối ưu**. Seed 42 trước khi tạo model và đặt lại trước mỗi giai đoạn. AdamW, weight decay 1e-4, microbatch 1 × tích lũy 16, cửa sổ cuối chia theo số ảnh thực. CUDA AMP với GradScaler khởi đầu 256, theo dõi bước bỏ qua. Validation FP32. ReduceLROnPlateau tối đa hóa FROC trung bình, hệ số 0,5, patience 5, sàn 1e-6. DRR tối đa 60 epoch, LR 3e-4, dừng sớm sau 12 epoch không cải thiện. Ảnh thật tối đa 100 epoch, LR 1e-4, patience 20.
- **F0**. COCO → train ảnh thật. **F1**. Cùng COCO và khởi tạo head → pretrain DRR → chuyển toàn bộ tham số và buffer từ `pretrain/best.pt` → fine-tune trên cùng tập ảnh thật. Khởi tạo mới optimizer, scheduler, scaler, bộ đếm và trạng thái lấy mẫu. Không có đường dẫn nạp F0, S0 hay S1 làm trọng số F1.

### Kiểm tra anchor trước hồi quy

Chạy `python scripts/audit_fracture_anchors.py`. Dịch tâm box vuông qua toàn bộ 64 × 64 vị trí nguyên trong một chu kỳ của lưới, xa mép ảnh. Ở mỗi mức, tìm IoU lớn nhất với anchor gần tâm nhất. Đây là phép đo hình học hoàn toàn tổng hợp, không dùng annotation bệnh nhân.

| Cạnh box sau resize | TorchVision mặc định, IoU ≥ 0,50 | FRAC-03, IoU ≥ 0,50 | FRAC-03, IoU ≥ 0,70 |
|---|---:|---:|---:|
| 4 px | 0% | 31,25% | 6,25% |
| 6 px | 0% | 68,75% | 0% |
| 8 px | 0% | 93,75% | 31,25% |
| 12 px | 0% | 100% | 68,75% |
| 16 px | 0% | 100% | 68,75% |
| 32 px | 100% | 100% | 100% |

Độ phủ trước hồi quy không phải recall. RPN vẫn có cơ chế gán anchor tốt nhất, kể cả khi IoU thấp. Thêm anchor làm tăng chi phí và có thể gây cạnh tranh giữa nhiều đề xuất. Phải đánh giá trên phim có chú giải thật, đặc biệt theo cỡ box và số FP/ảnh. Không cam kết phát hiện được mọi ổ gãy.

## Tiêu chí so sánh và chọn checkpoint

1. Đưa dự đoán về pixel ảnh gốc, bỏ box hoàn toàn ngoài phim. Duyệt theo điểm giảm dần, một dự đoán chỉ ghép với một GT chưa được dùng có IoU cao nhất đạt ngưỡng. Box trùng một GT đã ghép tính FP.
2. Ưu tiên dương trước khi bỏ qua vùng mơ hồ. Các mẫu nền ở RPN và RoI có tâm trong vùng mơ hồ hoặc bị một vùng mơ hồ phủ ít nhất 50% diện tích sẽ không tham gia loss. Áp dụng cùng quy tắc cho dự đoán không khớp bất kỳ GT nào. Không hạ số FP do dự đoán trùng.
3. Tính AP50, AP75, mAP@[0,50…0,95] bước 0,05 bằng đường bao precision, 101 mốc recall và tối đa 100 dự đoán/ảnh theo [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Quy tắc ignore riêng của dự án khác `iscrowd`. Precision và recall công bố ở score ≥ 0,50 và IoU ≥ 0,50. Precision không xác định khi không có dự đoán hợp lệ. FP/ảnh chia cho mọi ảnh đã đánh giá.
4. FROC dùng IoU ≥ 0,50 và quét mọi điểm, nhóm các điểm bằng nhau. Ở mỗi mức 0,01 / 0,025 / 0,05 / 0,1 / 0,25 / 0,5 / 1 FP/ảnh, lấy độ nhạy lớn nhất thực sự đạt được trong ngân sách, không nội suy. Lưu đường cong rút gọn ở điểm thay đổi độ nhạy và điểm cuối. Đây là tiêu chí nghiên cứu đã định trước, chưa phải ngưỡng triển khai lâm sàng.
5. Chọn epoch có trung bình bảy độ nhạy validation lớn nhất. Nếu bằng nhau, ưu tiên AP50 rồi mAP, vẫn bằng thì giữ epoch sớm nhất. Báo cáo TP, FP, FN, số vùng bỏ qua và recall theo căn diện tích box trên khung detector dưới 16 px, 16 đến dưới 32 px và từ 32 px. Không diễn giải kích thước box thành mm.
6. Đối chiếu F0 và F1 trên cùng phiên bản dữ liệu, cấu hình, seed, môi trường và quy tắc đo. Validation dùng để chọn checkpoint nên không phải bằng chứng tổng quát hóa độc lập. Không động đến test nội bộ, 3.000 phim test chính thức hay 49 phim SEG. Một seed không lượng hóa phương sai tối ưu. Chỉ báo cáo phép so sánh test theo sửa đổi protocol sau khi khóa cả hai model.

### Ghi nhận công cụ

Đã tham khảo các hướng dẫn thao tác của [Kassis, Agarwal, He, Patel và Brueckner, Scientific Agent Skills (2026, v2)](https://arxiv.org/abs/2609.00065) cho kiểm kê, DICOM và quy trình kiểm thử. [Bàn giao FRAC-03](frac_task3_handoff.md) mô tả cách chạy và giới hạn đã xác minh.
