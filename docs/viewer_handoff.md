# APP / PIPELINE — Bàn đọc phim RibMap-X

| Mục | Chi tiết |
| --- | --- |
| Phạm vi | Web desktop cục bộ, segmentation, adapter BBox, Window/Level, hiệu chuẩn, duyệt vùng, đối chiếu, báo cáo nháp và DICOMweb chỉ đọc |
| Ngày và tác giả | 2026-12-19 UTC, Codex |
| Giao thức | [RibMap-X v1.1](RibMap-X_experiment_protocol.md), seed 42 |
| Nền mã | Bản local tại `a68043e30e0e9f02515c727bfb795820508c0254`, hợp nhất với `main` tại `767a56b1decbd7ee21e1b89b5e657fe658b02ab6` |
| Trạng thái | READY_FOR_HANDOFF cho bản nghiên cứu trên một máy |
| Tài liệu đầu vào | AGENTS.md, protocol, HANDOFF_INDEX, filepath, task1_handoff, s1_task1_handoff, s1_task2_handoff, s1_task3_handoff, s1_drr_hpc_run_report.json, RIBMAP_X_ROADMAP và cấu hình S0/S1 |
| Bên tiếp nhận | Thành viên phụ trách detector, liên kết xương, QA giao diện và thử nghiệm với bác sĩ |

## 1. Kết quả và giới hạn

Ứng dụng xử lý từng phim tại `127.0.0.1` và cho xem đồng bộ ảnh gốc, lớp phủ, từng kênh xương và khung cần xem lại. Có [hướng dẫn sử dụng và cấu hình](viewer.md). Hai bản phát hành nội bộ S0/S1 đã có trên máy sau mốc bàn giao S1 Task 3. Dùng S1 làm mặc định cục bộ, S0 là lựa chọn khác khi khởi động. Quyết định này không dựa trên đánh giá holdout.

- Đã chạy inference thật trên một ảnh PA công khai với từng bộ trọng số, kiểm tra DICOM tổng hợp, xác minh đường đi của BBox bằng graph ONNX thử nghiệm và kiểm tra giao diện bằng Chrome. Trình diễn, zoom, so sánh, bật tắt lớp, đánh dấu thủ công và các tệp xuất đều dùng cùng hệ tọa độ.
- Đã bổ sung [công cụ đọc trên desktop](viewer.md#phạm-vi-công-cụ-cho-bác-sĩ). Kéo mép bảng kết quả để đổi chiều rộng, kéo chuột phải chỉnh Window/Level, Shift+A hoặc Shift+X duyệt rồi chuyển vùng. Chỉnh khung thủ công, thước, hiệu chuẩn và duyệt vùng dùng chung lịch sử. Chưa lưu hay khôi phục phiên sau khi đóng trang.
- Hai khung nhìn dùng chung zoom và tâm tương đối nếu bật đồng bộ. Từng phim có mức xám riêng. Chỉ phim hiện tại chạy model. Chưa đối sánh danh tính, kiểm tra thứ tự thời gian, đăng ký ảnh hoặc đồng tỷ lệ vật lý. Bác sĩ đối chiếu người, tư thế, bên và ký hiệu trên phim trước khi sử dụng.
- Viewer hỗ trợ bộ chuyển đổi ONNX và chưa gắn detector. Các kết quả X-Raydar của pipeline nghiên cứu được ghi riêng trong [bàn giao FRAC-04](pipeline_handoff.md). Không có kết quả độ chính xác phát hiện gãy, hiệu chuẩn điểm số, kết luận lâm sàng, thử nghiệm người dùng, xác minh PACS hay kiểm toán triển khai bệnh viện. Chưa có tài khoản, phân quyền hoặc hồ sơ bệnh án. Không triển khai ra Internet.
- Không huấn luyện, thay đổi benchmark, mở holdout, công bố HF hay xác minh lại các số liệu nghiên cứu có sẵn trong metadata.
- Khi hợp nhất, giữ pipeline X-Raydar đang hoạt động và [bàn giao FRAC-04](pipeline_handoff.md). Commit local ở bảng trên lưu nguyên mã nguồn viewer và workflow VinDr/Kaggle trước khi giải quyết xung đột. Có thể mở phiên bản đó riêng bằng `git worktree add --detach ../ribmap-x-vindr-local a68043e30e0e9f02515c727bfb795820508c0254`. Checkpoint và thư mục artifact vẫn lưu cục bộ.

### Cơ sở thiết kế và triển khai

Quy trình bắt đầu từ phim, sau đó kiểm tra từng xương hoặc vùng nghi ngờ, đối chiếu ảnh gốc và xuất dữ liệu. Giao diện đặt công cụ dưới ảnh, giữ một bảng thông tin duy nhất bên phải. Màu cam đi cùng số thứ tự và mô tả bằng chữ. Sơ đồ xương là bộ chọn kênh vẽ bằng mã, độc lập với hình học bệnh nhân.

| Tham khảo | Áp dụng |
| --- | --- |
| [OHIF Toolbar](https://docs.ohif.org/user-guide/viewer/toolbar/) và [Hotkeys](https://docs.ohif.org/user-guide/viewer/hotkeys/) | Tách thao tác ảnh khỏi điều khiển lớp, đặt lại góc nhìn, phím tắt. |
| [OHIF Measurement Panel](https://docs.ohif.org/user-guide/viewer/measurement-panel/) | Di chuyển qua danh sách vùng, chỉnh trên phim và xóa vùng. Chỉ cho sửa hình học nguồn `manual`. Không suy ra đơn vị vật lý từ pixel. |
| [Weasis DICOM 2D Viewer](https://weasis.org/en/tutorials/dicom-2d-viewer/) | Giữ đồng bộ vị trí và mức zoom khi so sánh bằng một phép biến đổi dùng chung. |
| [Harrison CXR](https://www.annalise.ai/cxr/) và [BoneView](https://www.gleamer.ai/copilot/boneview) | Liên kết danh sách vùng với vị trí trên phim để người đọc xem lại. Không dùng tuyên bố hiệu năng của sản phẩm khác cho RibMap-X. |
| [DICOM PS3.15, E.3.1](https://dicom.nema.org/Medical/dicom/current/output/chtml/part15/sect_E.3.html) | Không đưa tên tệp hoặc tag nhận dạng lên giao diện. Luôn kiểm tra chữ in trực tiếp trong pixel. |
| [DICOM PS3.3 C.11.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html) và [10.7](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.7.html) | Áp dụng VOI sau modality, xử lý thứ tự hàng và cột, phân biệt hiệu chuẩn với bước pixel tại đầu thu. |
| DICOM PS3.18 [Search](https://dicom.nema.org/medical/dicom/current/output/chtml/part18/sect_10.6.html) và [Retrieve](https://dicom.nema.org/medical/dicom/current/output/chtml/part18/sect_10.4.html) | QIDO-RS, WADO-RS, truy xuất một instance và đối chiếu UID. |
| [ACR Communication of Diagnostic Imaging Findings, 2025](https://gravitas.acr.org/PPTS/DownloadPreviewDocument?DocId=74&ReleaseId=2) | Khung nhập báo cáo nháp. Phần mềm không tự viết kết luận, ký duyệt hoặc gửi báo cáo. Các trường chưa nhập giữ null trong JSON. |
| [Scientific Agent Skills](https://arxiv.org/abs/2609.00065) của Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel và Aubrey M. Brueckner (2026, v2) | Hướng dẫn pydicom, scientific-visualization và clinical-reports về giải mã, chú thích và cấu trúc nháp cần bác sĩ kiểm tra. |

## 2. Bất biến

1. Giữ nguyên U-Net++ / EfficientNet-B0, loss `0.5 BCEWithLogits + 0.5 SoftDice`, seed 42 và split 156/40/49. Tập holdout dành riêng cho lần đánh giá chính thức. Không có API chọn split hoặc đọc đường dẫn dữ liệu từ trình duyệt.
2. Mỗi lần chỉ nạp một bộ trọng số segmentation. S1 đã qua DRR và fine-tune trên dữ liệu thật. Không nạp checkpoint pretrain, chuyển S0 sang S1 hay chạy đồng thời hai model segmentation. Không gọi API resume hoặc tải ImageNet khi suy luận.
3. Thứ tự `R1..R10,L1..L10` theo người bệnh, 20 sigmoid độc lập, ngưỡng 0,50, không softmax, argmax hoặc flip. Mọi mask có thể giao nhau. Không dùng giá trị âm giả cho kênh trống. Chỉ hiển thị mm khi có nguồn hiệu chuẩn. Thao tác hiển thị không thay đổi tensor.
4. Các khung R6 và L8 được đặt thủ công trên phim CC0 để minh họa. Chỉ route mẫu đã kiểm tra SHA mới chọn chế độ này. Tải lại cùng ảnh qua POST không tạo hai khung đó. Không trộn nguồn minh họa với dự đoán. Detector có trạng thái riêng, suy luận không phụ thuộc kết quả segmentation.
5. Không ghi tệp đầu vào, không lưu tên tệp, không trả DICOM tag tùy ý. Chỉ cache phim mẫu công khai trong RAM. Phản hồi có `Cache-Control: no-store`, giới hạn host và origin, tài nguyên giao diện phục vụ nội bộ. Đây không phải cơ chế khử định danh hay kiểm soát truy cập của bệnh viện.

## 3. File và hợp đồng

| Đường dẫn | Thay đổi |
| --- | --- |
| `src/ribmapx/preprocessing/vindr.py` | Tách hàm `dicom_pixels(ds)`, `prepare_grayscale(image, config)`, `image_tensor(image, config)` để tái dùng chính xác xử lý validation mà không cần cấp 20 mask giả. |
| `src/ribmapx/app/__init__.py`, `imaging.py` | Mới. `decode(raw: bytes) -> Film` trả mức xám float32 [H,W], định dạng và PA/AP nếu metadata có. `sample_bytes(path, fetch=False)` chỉ nhận bản mẫu đúng hash. |
| `src/ribmapx/app/inference.py` | Mới. `Pipeline.local(release=None, detector=None, device="cpu")`, `analyze(film, sample=False)`, `load_release`, `load_detector`, `restore_indices`, `decode_boxes`, `associate`. |
| `src/ribmapx/app/display.py`, `imaging.py` | `dicom_display(ds)`, `spacing(ds)`, `presentation(film)`, `Film.display`. Dữ liệu hiển thị DICOM độc lập với pipeline suy luận. |
| `src/ribmapx/app/pacs.py` | `Archive.configured() -> Optional[Archive]`, `search(query: str) -> list[dict]`, `retrieve(handle: str) -> bytes`. Cấu hình máy chủ từ môi trường. |
| `src/ribmapx/app/server.py`, `scripts/viewer.py` | `create_app(pipeline, sample_path=SAMPLE_PATH, *, archive=None)`, CLI Starlette/Uvicorn, tắt access log. |
| `src/ribmapx/app/static/` | Mới. HTML, CSS, ES modules, logo SVG, Manrope Variable 5.3.2 Latin, Latin Extended và Vietnamese theo SIL OFL. Không cần Node hay CDN để chạy. |
| `src/ribmapx/app/static/annotations.js`, `measurement.js` | `BoxHistory(study)`, `edit(index, rect)`, `measure(index, line)`, `calibrate(value, index)`, `decide(index, answer)`, `step(redo)`, `markSaved()`, `dirty`. Đo, hiệu chuẩn, kéo các đầu mút và góc khung. |
| `src/ribmapx/app/static/windowing.js`, `tone.js`, `comparison.js`, `library.js`, `reports.js`, `workbench.css` | Bảng ánh xạ mức xám, chỉnh W/L, so sánh, chọn nguồn, nhập nháp, in và bố cục desktop. `app.js`, `film.js`, `motion.js`, `index.html`, `desk.css` tích hợp công cụ và xuất ảnh. |
| `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml` | Cập nhật dependency safetensors, extras viewer và detector, package data và môi trường kiểm thử. |
| `tests/test_viewer.py`, `tests/browser/check_viewer.py`, `tests/browser/check_workbench.py` | Kiểm thử offline, Chrome trên ảnh CC0, máy chủ QIDO/WADO mô phỏng và DX tổng hợp. |
| `docs/viewer.md`, `docs/viewer_handoff.md`, `docs/HANDOFF_INDEX.md`, `docs/filepath.md` | Hướng dẫn, bàn giao và đăng ký. |

Ví dụ chạy từ root repo với tệp CC0 đã lưu. Lời gọi này đi qua đường xử lý thông thường, không có khung minh họa.

```python
from ribmapx.app.imaging import decode
from ribmapx.app.inference import DEFAULT_RELEASE, Pipeline
from ribmapx.app.server import SAMPLE_PATH

pipeline = Pipeline.local(DEFAULT_RELEASE)
result = pipeline.analyze(decode(SAMPLE_PATH.read_bytes()))
assert result["segmentation"] == "ok" and len(result["masks"]) == 20
assert not result["sample"] and result["detection"] == "unavailable"
```

- `GET /api/status` trả trạng thái cấu hình. `GET /api/sample` trả phim mẫu hoặc 404. `POST /api/analyze` nhận toàn bộ byte một tệp trong body `application/octet-stream`, tối đa 32 MiB. HTTP 413, 415, 422, 429 lần lượt cho quá lớn, sai kiểu body, không đọc được hoặc máy đang bận.
- Sau xử lý cực tính, P1/P99, bilinear và zero padding, lặp 3 kênh và chuẩn hóa ImageNet. Input segmentation float32 `[1,3,512,512]`, logits `[1,20,512,512]`. Bỏ padding, sigmoid và threshold, mã hóa 20 PNG đơn sắc 0/255 dạng base64 theo `labels`. `geometry` lưu kích thước gốc, kích thước sau resize và padding trên, dưới, trái, phải. `restore.x` và `restore.y` dùng Pillow NEAREST để tái lập chính xác quy tắc biên của evaluator.
- ONNX Runtime CPU nhận float32 `[1,1|3,512,512]` xám 0–1, không ImageNet normalization. Graph tự lọc điểm và NMS. Một output `[N,5|6]` hoặc `[1,N,5|6]` chứa `x1,y1,x2,y2,score[,class_id=0]` trên lưới 512. Xem [hợp đồng đầy đủ](viewer.md#phát-hiện-gãy). Không tự chuyển output YOLO thô. Tọa độ xuất là pixel ảnh gốc. Chỉ gợi ý nhãn khi tâm thuộc đúng một kênh dương, còn lại là `null`. Đây là quy tắc định vị để kiểm tra, chưa đánh giá độ chính xác.
- JSON trả `sample, width, height, format, view, image, display, geometry, restore, mask_encoding, segmentation, detection, segmenter, detector_sha256, labels, threshold, masks, boxes`. Mỗi box có `xyxy, source, rib` và có `score` khi do detector tạo. Bản xuất bỏ `image, display`, thêm `usage, box_format, association, reviews, draft, calibration, measurements, window`. Kết quả model vẫn nguyên vẹn. Trạng thái `pending/accepted/rejected` và ghi chú nằm trong `reviews`, trường `box_index` từ 0. PNG chú thích bỏ vùng bác bỏ. Không dùng PNG tổng hợp để tính metrics.
- `POST /api/reference` cùng định dạng upload, chỉ trả `width, height, format, view, image, display`. Với DICOM, `display.indices` là base64 uint16 little-endian [H,W] trừ mức lưu nhỏ nhất, tra `display.values` float64 little-endian (tối đa 65536 giá trị sau modality). `presets` tối đa 32 cửa sổ và 16 bảng VOI. Áp dụng cực tính sau VOI. PNG/JPEG có `display=null`. Ảnh, mức xám và nội dung nháp chỉ trong RAM cho tới khi người dùng xuất.
- Đo từ tâm pixel, tọa độ liên tục trên ảnh gốc. `calibration.pitch` là [hàng, cột], dùng để tính `hypot(Δx * cột, Δy * hàng)`. Không đủ thông tin thì `mm=null`. Nguồn FIDUCIAL, GEOMETRY, CORRECTED hoặc MANUAL. Hiệu chuẩn thủ công lưu cả điểm chuẩn và chiều dài tham chiếu, chỉ áp dụng cùng mặt phẳng.
- Mỗi lần đổi phim chính thành công tạo lịch sử mới, tối đa 100 bước. Khung thủ công dùng `xyxy` nguyên trên ảnh gốc, cạnh tối thiểu 2 pixel. `step(false)` hoàn tác, `step(true)` làm lại, trả `{kind,index}` hoặc `undefined` khi hết bước. Chỉ số null sau khi gỡ vùng. Theo dõi cả nội dung nháp với mốc JSON gần nhất. Không lưu lịch sử vào JSON hay bộ nhớ lâu dài.
- Cấu hình [PACS phía máy chủ](viewer.md#kết-nối-pacs-qua-dicomweb) là tùy chọn. `POST /api/pacs/search` nhận JSON `{query}`. Tìm chính xác một study theo accession hoặc Study Instance UID, giới hạn 32 series, 100 instance. `POST /api/pacs/analyze` và `POST /api/pacs/reference` nhận `{handle}` từ lần tìm gần nhất, hạn 300 giây. Server so khớp bộ ba UID của ảnh tải về. Không đưa URL, thông tin xác thực hay UID vào tệp xuất. Dùng một người, một phiên tìm kiếm tại một thời điểm. Chưa thử PACS bệnh viện.

## 4. Tệp ngoài Git và nguồn gốc

| Tệp cục bộ | Byte | SHA-256 |
| --- | ---: | --- |
| [Ảnh CC0](https://upload.wikimedia.org/wikipedia/commons/c/c8/Chest_Xray_PA_3-8-2010.png) → `data/viewer/chest-pa.png` | 4198015 | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` |
| `outputs/hf_release/rib-seg-drr-ft/model.safetensors` | 26519296 | `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660` |
| `outputs/hf_release/rib-seg-no-drr/model.safetensors` | 26519296 | `5f05087eb3d3a17b8ff9cc0deef1973ef2f2b678cd5ef7a79a9c4d3a7acf2cf9` |
| `outputs/viewer/RibMap-X.mp4` | 8600287 | `1529d8d49a3816576c2cb43712f6637eae7775220b89b62dcc4e5a1fe9c39694` |
| `outputs/viewer/RibMap-X-khoanh-vung.mp4` | 1302973 | `4de5dcb957e8f1598d28345a80f88debfcca24689539bfda228fb65fd9da9c29` |
| `outputs/viewer/RibMap-X.png` | 745252 | `2a97f6951efb7d02e3891e47faefc8e49adcce7039697461bd431b7ce6705fba` |

Hai thư mục release có `config.json` cùng SHA-256 `bf651a04f5dacdb500001e51f79a8608c97ead09859f967bd524dc670002aee8`. SHA-256 của `experiment.json` S1 là `3838ca42a6d4b6bb1223ed389e75c3571e98b52775d13c490178b7f2ebb37a88`, S0 là `a76b6ddff6c715b3db08ffc5aeb3122328954a0ae34990601e6144018493ec51`. Cả hai ghi split `e3d5ce8c2648b4a9966244b11bd09aea9b130aa6fec2321eb957ea1162610bb6`. Không có split mới, ca bị loại, Drive FILE_ID, HF commit đã xác minh hoặc detector sản xuất được tạo ở bước này.

Trọng số safetensors là state dict thuần. Đã đối chiếu hash checkpoint nguồn trên máy với metadata. S1 `models/checkpoints/SEG-S1-42-001_finetune_best.pt` có SHA-256 `14c1bbe553091b0199f046e359e28425a0b84e3d9eedcb88c901bb9f396a6af8`. S0 `experiments/runs/SEG-S0-42-001/best.pt` có SHA-256 `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6`. App không mở hai tệp pickle này. Không có mã commit Stage B được xác minh trong metadata S1. Người vận hành phải xác minh nguồn độc lập với checksum đi kèm.

Cài đặt và lấy riêng mẫu bằng lệnh dưới đây. Đặt bộ ba release tin cậy vào thư mục tương ứng trước khi chạy để bật segmentation.

```sh
uv run --locked --extra viewer python scripts/viewer.py --fetch-sample
```

## 5. Kiểm chứng và giới hạn

Kết quả quan sát trên Windows, Python 3.12.15, Torch 2.15.0 CPU, SMP 0.6.0, pydicom 3.0.2, Pillow 13.0.0, Starlette 1.11.1, ONNX Runtime 1.32.0. Không có CUDA trong môi trường thử. Không đo GPU, không tạo run huấn luyện.

- `PYTHONUTF8=1`, `OMP_NUM_THREADS=1`, `python -m pytest -q tests` đạt **205 passed in 101.16s**. Khi chạy lần đầu không bật UTF-8, 18 ca S1 cũ đọc YAML bằng CP1252 trên Windows nên lỗi. Không thay đổi tiêu chí kiểm thử.
- Kiểm thử Chrome desktop với PACS loopback mô phỏng đã qua tìm ca, tải đúng DX, kiểm tra MONOCHROME1, chọn cửa sổ, kéo chuột phải, đo khoảng cách hàng và cột khác nhau, hiệu chuẩn, duyệt nhanh, đối chiếu mức xám độc lập và xuất nháp JSON/PDF. Đã kiểm tra 8 kích thước desktop từ 1120×700 đến 2560×1440 với ba độ rộng bảng, không tràn ngang. Kiểm tra axe-core trên phim, duyệt, hiệu chuẩn, hai phim và nháp không thấy lỗi tự động. Không dùng ca bệnh thật và chưa thử thiết bị chẩn đoán.
- Bản hợp nhất đạt `ruff check src scripts tests`, `ruff format --check src scripts tests`, `uv lock --check` và kiểm thử desktop tổng hợp `tests/browser/check_workbench.py`. Đã định dạng `scripts/prepare_hf_release.py` khi tích hợp.
- Trên bản hợp nhất, `PYTHONUTF8=1` và `OMP_NUM_THREADS=1` với `python -m pytest -q tests` đạt **426 passed** trong 135,26 giây. Hai cảnh báo NumPy xuất hiện ở các ca kiểm thử DRR. Không chạy GPU.
- S1 và S0 đều nạp strict thành công, trả 20 kênh với ảnh CC0 2412×1956, sau resize 512×415, padding trên 48 và dưới 49. Mở qua POST không có detector trả 0 box và `unavailable`. Graph ONNX hằng tổng hợp chỉ kiểm tra adapter. Không sử dụng ảnh VinDr, không kiểm thử bằng DICOM bệnh nhân.
- Chrome và Playwright kiểm tra đường mở mẫu, phóng to, kéo so sánh, tua, hover, tự khoanh bằng chuột và bàn phím, xóa/hoàn tác, từ chối tệp lỗi, giữ phim cũ, xuất PNG/JSON. Kiểm tra riêng cả 20 PNG nhị phân bằng so sánh từng pixel với Pillow NEAREST đều đạt sau khi sửa trường hợp tọa độ đúng nửa pixel. Khảo sát 10 kích thước 320×568 đến 1920×1080 không tràn ngang. Không có vi phạm tự động trong lần chạy axe-core cho màn hình mẫu ở bộ quy tắc WCAG 2 A/AA, 2.1 AA và 2.2 AA. Chưa kiểm thử thiết bị cảm ứng thật hay xác nhận tuân thủ toàn diện.
- Bản kiểm thử Chrome mở rộng xác nhận tọa độ JSON lúc di chuyển, chỉnh góc, dịch từng pixel, hủy thao tác dở, hoàn tác nhiều bước, làm lại, thay nhánh lịch sử, phím Delete và Backspace, khôi phục sau lỗi, xóa lịch sử khi đổi phim và điều khiển toàn khung. Đã thử chạm mô phỏng ở 390×844 khi giảm chuyển động. Kiểm tra thủ công bằng Playwright trên module với khung detector tổng hợp xác nhận chặn sửa nguồn này, giới hạn 100 bước, khôi phục đúng chỉ số, 45 trường hợp dịch khung và chỉnh góc trong biên. Kiểm tra thêm thanh thao tác khi có lịch sử trên 30 độ rộng từ 320 đến 1920 px.
- Hai video cục bộ dùng Playwright điều khiển thời gian trên phim CC0, 1600×900, 30 fps. Đã kiểm tra đọc đủ 600 khung video tổng quan và 420 khung video khoanh vùng. Video thứ hai có chú thích phím và con trỏ để hướng dẫn. Các tệp chỉ minh họa giao diện. Chưa chạy GitHub Actions từ xa.

## 6. Checklist tiếp nhận

- [ ] Đọc registry và [hướng dẫn](viewer.md), xác nhận quyền dùng dữ liệu và đối chiếu cả ba tệp release với nguồn nhóm đã kiểm tra.
- [ ] Chạy local bằng lệnh ở mục 4. Kiểm tra `/api/status` và thử bằng tệp CC0. Có thể chạy kiểm thử Chrome từ terminal riêng với `uv run --locked --extra viewer --with playwright python tests/browser/check_viewer.py` khi có Chrome, S1 và mẫu, không bật detector.
- [ ] Chạy `uv run --locked --extra viewer --with playwright python tests/browser/check_workbench.py` trên desktop có Chrome. Hai máy chủ tạm dùng loopback, DX tổng hợp và detector giả lập. Không cần mẫu CC0 hoặc trọng số. Không cấp thông tin xác thực thật cho phép thử này.
- [ ] Thử cùng bác sĩ trên máy đích bằng dữ liệu nghiên cứu được phép. Kiểm tra khung chồng nhau, thao tác khi zoom, đối chiếu VOI và số đo với thiết bị tham chiếu, ghép đúng người và đúng hướng. Xác minh PACS tại cơ sở, quyền truy cập và chính sách quản lý bản nháp trước khi mở rộng.
- [ ] Chạy kiểm thử offline với `uv run --locked --extra viewer --extra detector --with pytest --with onnx --with httpx python -X utf8 -m pytest -q tests`. Dùng `$env:PYTHONUTF8="1"` trên Windows để truyền chế độ UTF-8 cho cả subprocess.
- [ ] Sau khi nhóm cập nhật protocol và kiểm tra nhãn, xác minh detector độc lập, layout ONNX, đơn vị tọa độ, NMS, điểm số và các trường hợp mơ hồ. Thay graph fixture bằng model có nguồn gốc rõ ràng trong phiên kiểm chứng riêng.
- [ ] Trước khi triển khai lâm sàng, đánh giá hiển thị DICOM, khả năng sử dụng với bác sĩ, sai số nhận diện, quy trình bảo mật, lưu trữ, quản lý phiên và yêu cầu pháp lý tại cơ sở. Không coi lần kiểm tra này là nghiệm thu lâm sàng.
- [ ] Ghi bàn giao và cập nhật registry khi có thay đổi, giữ toàn bộ ảnh, checkpoint, video và dữ liệu xuất ngoài Git.
