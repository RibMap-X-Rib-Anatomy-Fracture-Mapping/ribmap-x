# RibMap-X · Bàn đọc phim X-quang ngực

Dùng trên một máy nghiên cứu. Mở một phim thẳng, xem phân đoạn từng xương sườn, đối chiếu với ảnh gốc rồi xuất các vùng cần xem lại. **Chưa thẩm định cho chẩn đoán lâm sàng.** Không dùng việc thiếu khung để loại trừ gãy xương.

## Chạy trên máy này

Từ gói phát hành, ưu tiên launcher. Gói đầy đủ chọn model trong manifest đã kiểm tra. Khi cài lần đầu không có mạng, cần Python, thư mục wheel tương thích và các trọng số đi kèm. Xem [hướng dẫn triển khai](DEPLOYMENT_GUIDE.md).

Từ thư mục gốc của repo, chạy trong PowerShell.

```powershell
.\.venv\Scripts\python.exe scripts/viewer.py
```

Hoặc dùng **bộ khởi chạy tự động v1.0.0** (tự tạo venv tối giản, chọn CUDA/CPU, tải và xác minh SHA-256 checkpoint từ Hugging Face):

```powershell
.\scripts\run_app.ps1 -Device auto -OpenBrowser
```

Xem thêm: [Hướng dẫn triển khai & benchmark CPU/GPU](DEPLOYMENT_GUIDE.md) · [Kịch bản trình diễn cho giảng viên](DEMO_RUNBOOK.md) · [Ghi chú phát hành v1.0.0](RELEASE_NOTES.md). Endpoint kiểm tra trạng thái: `GET /api/health`.

Mở [RibMap-X trên máy](http://127.0.0.1:8765/). Nếu máy chủ đã chạy, chỉ cần mở liên kết. Dừng máy chủ do bạn khởi chạy bằng Ctrl+C. Dùng `--port 8766` để mở một phiên riêng.

**Máy mới có uv** có thể cài phụ thuộc và lấy một phim mẫu công khai bằng một lệnh.

```sh
uv run --locked --extra viewer python scripts/viewer.py --fetch-sample
```

Tùy chọn `--fetch-sample` tải một lần [ảnh PA của Stillwaterising, CC0](https://commons.wikimedia.org/wiki/File:Chest_Xray_PA_3-8-2010.png) vào `data/viewer/chest-pa.png`. Ứng dụng kiểm tra SHA-256 trước khi sử dụng. Bỏ tùy chọn này nếu chỉ muốn dùng tệp cục bộ. Mặc định máy chủ tải các checkpoint đã ghim từ Hugging Face (xác minh SHA-256 một lần lúc khởi động); dùng `--offline` hoặc `--release`/`--detector` cục bộ để không tải qua mạng. Ảnh và trọng số luôn nằm ngoài Git.

## Đọc phim và làm việc theo tập

1. **Màn hình khởi động sạch.** Khi mở ứng dụng chưa có ảnh, giao diện hiển thị trạng thái kết nối máy chủ (`v1.0.0`, model phân đoạn, detector, CPU/GPU, xử lý RAM cục bộ) và vùng kéo thả trung tâm — không tự nạp phim mẫu hay khung minh họa.
2. **Mở một phim, nhiều phim hoặc cả thư mục.** Bấm **Mở phim (`O`)**, **Thư mục**, hoặc kéo thả tệp/thư mục trực tiếp vào cửa sổ. Tệp không hợp lệ trong thư mục sẽ tự động được bỏ qua và báo số lượng.
3. **Danh sách tập phim linh hoạt.** Khi mở từ 2 phim trở lên, bảng **Tập phim** tự mở (`Q` để ẩn/hiện). Chuyển ảnh tức thì (đọc từ cache RAM, không chạy lại AI) bằng click thẻ, nút `‹ / ›`, `PageUp / PageDown`, `, / .`, hoặc `Alt+← / Alt+→`. Có thể:
   - Chạy **Phân tích tất cả** (tuần tự từng phim, hỗ trợ **Dừng** và ưu tiên phim vừa click).
   - Chuyển bố cục **dọc bên trái / ngang bên dưới** (lưu tùy chọn trình duyệt).
   - **Lọc** (`Tất cả`, `Nghi gãy`, `Chờ`, `Lỗi`) và **tìm** theo mã phim, định dạng, tư thế hoặc số sườn.
   - **Ẩn/hiện tên tệp cục bộ** (tên tệp không bao giờ gửi lên máy chủ hoặc ghi vào file xuất).
   - Dùng một phim bất kỳ trong tập làm **So sánh trước** (chỉ xem ảnh tham chiếu, không chạy AI).
   - Gỡ từng phim hoặc đóng toàn bộ tập (tự hỏi xác nhận nếu còn thay đổi chưa xuất JSON).
4. **Ảnh gốc** (`1`) hiển thị ảnh xem trước không có lớp phủ. **Lớp phủ** (`2`) bật riêng mask và khung. **So sánh** (`3`) kéo vạch đối chiếu hoặc xem hai phim cạnh nhau. Giữ `Space` khi focus vào phim để xem tạm ảnh gốc.
5. **Bản đồ xương sườn** có 10 cặp (`R1–R10` bên phải người bệnh, `L1–L10` bên trái). Rê chuột lên số, sơ đồ hoặc vùng phim có một mask để làm nổi xương tương ứng. Chọn để giữ, nhấn `Esc` để bỏ chọn.
6. **Vùng nghi gãy** đưa khung đã chọn vào giữa vùng xem. Tiền tố `AI` là đề xuất của mô hình, `T` là vùng tự khoanh. **Phát hiện** là điểm của detector, **Liên kết** là điểm của xương được gán, không phải xác suất chẩn đoán.
7. **Khoanh vùng & Điều chỉnh.** Kéo hoặc chọn hai góc (`B`). Độ sáng, tương phản, đảo màu và Window/Level chỉ tác động lên lớp hiển thị 8 bit, không thay đổi dữ liệu đầu vào mô hình.
8. **Xuất kết quả đơn lẻ & cả tập.** Chọn phim để xuất PNG/JSON/mask từng xương. Khi có từ 2 phim trở lên, hộp thoại **Xuất kết quả** có thêm **Tổng hợp cả tập phim (JSON)** và **Bảng tóm tắt tập phim (CSV)** đã khử tên tệp cục bộ, định danh theo `film-01`, `film-02`, ….

**Thông tin nhanh.** Góc trái phim ghi model đã chạy thành công, thiết bị và thời gian suy luận, ví dụ `S1 · F1 · GPU · 483 ms`. Khung AI màu cam, tự khoanh màu xanh ngọc. Bộ đếm cạnh **Vùng nghi gãy** tính cả xác nhận và bác bỏ, không tính khung tự khoanh.

Khung **Chưa xác định** không có điểm liên kết. Điểm trên màn hình và bản nháp dùng hai chữ số thập phân; JSON giữ độ chính xác gốc. Khi một mô hình không chạy được, vẫn có thể xem kết quả hợp lệ của mô hình còn lại. Khi tệp hoặc dữ liệu lớp phủ không hợp lệ, ứng dụng giữ phim trước và báo lỗi.

### Chọn lớp xương

Mở **Chọn lớp xương** để bật/tắt từng số, bấm R hoặc L để đổi cả bên, **Tất cả** để đổi cả hai. Viền đứt là đang bật một phần; nút mờ là kênh trống. Công tắc cạnh tiêu đề tạm ẩn cả lớp mà vẫn nhớ bộ lọc. Chọn số trên sơ đồ để hiện lại xương đó. Phim mới bắt đầu với tất cả kênh có dữ liệu. Việc ẩn một xương không đổi liên kết hoặc quyết định duyệt.

**Hai cách xuất mask.** Mask nhị phân theo kênh lấy ngưỡng trên lưới đã cắt đệm rồi dùng `restore.x/y` để chọn điểm gần nhất. Với sườn trong danh sách ứng viên, chọn đúng sườn rồi xuất **Mask dùng để liên kết**. Dữ liệu `association_masks_native` trong JSON chứa PNG 0/255 theo số sườn, nội suy song tuyến tính xác suất trước khi lấy ngưỡng ở kích thước gốc. Dùng mask này để kiểm tra `intersection_pixels`. Hai cách có thể khác nhau ở rìa.

**Khi có lỗi.** Nếu một nhánh thành công, xem cảnh báo của nhánh còn lại trước khi in. Nếu mọi nhánh đã bật đều hỏng, máy chủ trả 500 hoặc 503 và màn hình giữ phim trước. Kiểm tra lại tên phiên và trạng thái trước khi xuất. Tránh ghi định danh vào ghi chú. Ảnh có thể có chữ nhận diện đã in sẵn trên pixel.

Ảnh chú thích chỉ vẽ các lớp đã bật và bỏ khung bị bác bỏ. Ảnh phân đoạn riêng và `masks` trong JSON vẫn giữ toàn bộ kênh. `visible_ribs` ghi bộ lọc dùng cho ảnh chú thích. Nếu API gửi `associations` của FRAC-04, JSON giữ nguyên cả mảng này, tách biệt với `reviews` và các khung `manual`.

### Chỉnh vùng tự khoanh

- Trong **Lớp phủ**, chọn khung trên phim để chỉnh tại chỗ. Chọn dòng ở bảng kết quả để phóng đến vùng cần xem. Kéo bên trong để di chuyển, kéo một trong bốn góc để đổi kích thước. Khi thả tay, phần mềm gợi ý lại số xương theo tâm mới. Bấm **Xong** để bỏ chọn.
- Bấm **Xóa** trên phim hoặc **×** ở đúng dòng cần xóa. Phím Delete chỉ tác động lên khung tự khoanh hoặc phép đo đang chọn trong chế độ Lớp phủ. Rê chuột không thay đổi lựa chọn. Các khung minh họa và dự đoán gốc được giữ nguyên.
- Nút **Hoàn tác** cạnh thông báo xóa hiện trong 9 giây. Sau đó vẫn dùng được hai mũi tên dưới phim và phím tắt. Lịch sử giữ tối đa 100 bước gần nhất, mỗi lần kéo tính một bước. Chỉnh tiếp sau khi hoàn tác sẽ bỏ nhánh làm lại. Chưa thả tay hoặc mới chọn góc đầu tiên thì Ctrl+Z hủy thao tác đang làm.
- Lịch sử nằm trong bộ nhớ của tab. Đóng, tải lại hoặc đổi phim thành công sẽ mất lịch sử. Nếu mở tệp lỗi, phim và lịch sử cũ vẫn còn. Mốc so sánh thay đổi gồm các vùng, phép đo, hiệu chuẩn, quyết định duyệt và nội dung nháp khi mở phim hoặc lần xuất JSON gần nhất. Hãy kiểm tra tệp tải xuống trước khi rời phiên. JSON chứa kết quả hiện tại, chưa hỗ trợ nạp lại phiên hoặc lịch sử.

| Phím | Thao tác |
| --- | --- |
| O | Mở một hoặc nhiều phim |
| Q | Ẩn/hiện danh sách tập phim |
| PageUp / PageDown · , / . · Alt+←/→ | Chuyển phim trước hoặc tiếp theo trong tập |
| 1, 2, 3 | Ảnh gốc, lớp phủ, so sánh |
| +, −, 0 | Phóng to, thu nhỏ, đặt lại góc nhìn |
| Mũi tên trên phim | Di chuyển phim đã phóng to nếu không chọn khung tự khoanh |
| B, mũi tên, Enter | Khoanh vùng bằng hai góc. Giữ Shift để tinh chỉnh |
| Mũi tên khi chọn khung trên phim | Dịch khung 1 pixel ảnh gốc. Giữ Shift để chỉnh góc dưới bên phải |
| W hoặc kéo bằng chuột phải | Chỉnh Window/Level trên phim DICOM |
| M | Đo khoảng cách bằng kéo, chạm hai điểm hoặc mũi tên và Enter |
| A, X | Xác nhận, bác bỏ gợi ý. Nhấn lại để trả về Chưa duyệt |
| Shift+A, Shift+X | Xác nhận hoặc bác bỏ rồi chuyển đến gợi ý tiếp theo chưa duyệt |
| P | Mở phim trước hoặc chuyển giữa hai phim và lớp phủ |
| R | Mở, đóng báo cáo nháp. Esc để quay lại từ ô nhập |
| Delete hoặc Backspace | Xóa vùng tự khoanh hoặc phép đo đang chọn |
| Ctrl+Z | Hoàn tác chỉnh khung, đo, hiệu chuẩn hoặc duyệt vùng. Trong ô nhập, hoàn tác văn bản |
| Ctrl+Shift+Z hoặc Ctrl+Y | Làm lại |
| [ và ] | Chuyển đến vùng trước hoặc tiếp theo |
| F, Esc | Xem toàn khung, thoát hoặc bỏ chọn |

Trên Mac dùng ⌘ thay cho Ctrl. Phím tắt áp dụng ngoài hộp thoại, trường nhập và thanh trượt. Cuộn để phóng to tại con trỏ. Trên cửa sổ desktop từ 1120 px, kéo mép trái bảng kết quả để đổi chiều rộng. Nhấp đúp để về mặc định. Có thể dùng Tab để chọn đường phân cách, mũi tên trái hoặc phải để điều chỉnh và Enter để đặt lại. Dùng F khi muốn dành toàn bộ chiều ngang cho hai phim.

## Phạm vi công cụ cho bác sĩ

**Window/Level.** Với DICOM, vào **Điều chỉnh** để chọn cửa sổ từ tệp, VOI LUT nếu có, hoặc toàn dải. Có thể nhập Width, Level hoặc nhấn W và kéo ngang để thay đổi độ rộng, dọc để đổi tâm. Kéo khi đang chọn bảng LUT sẽ chuyển sang cửa sổ LINEAR_EXACT. Mặc định dùng cặp W/L đầu tiên, tiếp đến VOI LUT đầu tiên, cuối cùng là toàn dải. Tính trên mức xám sau Modality LUT hoặc rescale, rồi áp dụng cực tính và hiển thị 8 bit. Các thay đổi không chạy lại model. PNG và JPEG có độ sáng, tương phản. Xem [DICOM PS3.3 C.11.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.11.2.html).

**Thước đo.** Nhấn M hoặc mũi tên cạnh **Khoanh vùng** rồi chọn **Đo khoảng cách**. Kéo hai đầu mút để chỉnh. Mở lại menu để tìm phép đo đã tạo. Đo từ tâm pixel, tính riêng khoảng cách hàng và cột. Khi bản DICOM có Pixel Spacing hợp lệ kèm GEOMETRY, FIDUCIAL hoặc giá trị đã điều chỉnh so với khoảng cách đầu thu, ứng dụng hiển thị mm. Chỉ có khoảng cách đầu thu hoặc thiếu căn cứ hiệu chuẩn thì hiển thị px. Xem [DICOM PS3.3 mục 10.7](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_10.7.html).

**Hiệu chuẩn thủ công.** Chọn đoạn đo trên vật chuẩn có kích thước đã biết, bấm **Hiệu chuẩn** và nhập chiều dài thật bằng mm. Tất cả số đo trên phim hiện tại sẽ cập nhật theo cùng tỷ lệ. Nếu không có thông tin tỷ lệ hai chiều thì giả định pixel vuông. Có thể bỏ hiệu chuẩn thủ công để về thông số ban đầu. Xóa hoặc chỉnh đoạn sau khi hiệu chuẩn không tự đổi tỷ lệ đã lưu. Độ phóng đại trong ảnh chiếu có thể khác nhau theo độ sâu. Chỉ dùng mm khi xác minh được nguồn hiệu chuẩn, vị trí và mặt phẳng đo.

**Duyệt gợi ý.** Chọn khung trong danh sách hoặc bằng [ và ]. Xác nhận hoặc bác bỏ từng vùng. Bác bỏ sẽ ẩn khung khỏi ảnh chú thích. Chọn lại dòng đó để xem khung nét đứt. Tệp JSON giữ nguyên dự đoán, lưu quyết định riêng theo chỉ số. Trên phim mẫu chỉ đang thử thao tác với khung minh họa. Thao tác này không xác lập chẩn đoán.

**Phim trước.** Chọn **So sánh → Mở phim trước**. Bác sĩ tự kiểm tra cùng người, đúng thứ tự thời gian, chiều và tư thế. Không có đối sánh danh tính tự động. Hai ảnh đồng bộ zoom tương đối và tâm khung nhìn khi đủ biên. Chọn **Đồng bộ** để chuyển sang điều khiển độc lập. Có thể chọn phim trong **Điều chỉnh** để đặt mức xám riêng. Không có đăng ký giải phẫu, đồng tỷ lệ mm hay suy luận model trên phim trước. Dùng × để giải phóng phim trước. Tệp xuất chỉ chứa dữ liệu phim hiện tại và nội dung người dùng nhập.

**Báo cáo.** Nhấn R, nhập chỉ định, kỹ thuật và hạn chế, đối chiếu, mô tả, kết luận hoặc ghi chú theo từng vùng. Các trường ban đầu trống. **In / PDF** mở hộp thoại in của trình duyệt. Chọn lưu PDF nếu cần giữ bản nháp. JSON lưu cả ghi chú, quyết định và số đo. Chỉ nhập dữ liệu tổng hợp hoặc đã khử định danh được phép sử dụng. Tránh tên, mã bệnh nhân và thông tin nhận dạng. Cấu trúc tham khảo [ACR 2025, Communication of Diagnostic Imaging Findings](https://gravitas.acr.org/PPTS/DownloadPreviewDocument?DocId=74&ReleaseId=2). Bác sĩ đọc phim chịu trách nhiệm nội dung và kiểm tra lại tại hệ thống có thẩm quyền. Ứng dụng không ký hoặc gửi báo cáo.

## Định dạng và giới hạn

- Tối đa 32 MiB mỗi phim, từ 32 đến 8.192 pixel mỗi cạnh, tối đa 16.777.216 pixel. PNG hoặc JPEG không trong suốt, một khung, không cần xoay bằng EXIF. Ảnh màu được chuyển sang mức xám.
- DICOM Part 10 đơn sắc, một khung, không nén, 8 hoặc 16 bit, MONOCHROME1 hoặc MONOCHROME2. Hỗ trợ LINEAR, LINEAR_EXACT, SIGMOID và bảng VOI LUT với đầu vào nguyên. Từ chối ảnh đa khung, nén, enhanced functional groups, tư thế ghi rõ khác PA/AP, Presentation LUT Sequence hoặc Presentation LUT Shape mâu thuẫn với cực tính. Chưa có Presentation State ngoài, hiệu chuẩn màn hình hoặc xác minh tương đương PACS.
- Ảnh chú thích PNG dùng cả khung hình ở kích thước gốc, các lớp được bật và điều chỉnh mức xám. Ảnh phân đoạn PNG tổng hợp các kênh để xem. Hai loại PNG này có dòng ghi mục đích sử dụng. Mask nhị phân PNG của xương được chọn chỉ có các mức 0 và 255, không có chữ.
- JSON chứa nhãn, mask từng kênh, thông tin model, tọa độ khung trong ảnh gốc và nguồn `manual`, `detector` hoặc `illustration`. Trường `reviews` liên kết với `boxes` theo `box_index` từ 0. Các trường `draft`, `calibration`, `measurements` và `window` lưu trạng thái công cụ. Ảnh `image` và dữ liệu mức xám `display` chỉ có trong phản hồi API. Mask là PNG base64 đã bỏ padding. Khôi phục bằng các chỉ số `restore`. Ví dụ đọc kênh R6 từ tệp đã xuất.

```python
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

result = json.loads(Path("RibMap-X-phim-01-report.json").read_text(encoding="utf-8"))
assert result["segmentation"] == "ok"
encoded = result["masks"][result["labels"].index("R6")]
small = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))))
lookup = result["restore"]
r6 = small[np.ix_(lookup["y"], lookup["x"])]
assert r6.shape == (result["height"], result["width"])
```

## Gắn model cục bộ

### Phân đoạn

Thư mục mặc định là `outputs/hf_release/rib-seg-drr-ft/`. Bản phát hành nội bộ phải có đủ `config.json`, `experiment.json` và `model.safetensors`. Máy chủ kiểm tra thứ tự kênh, cấu hình, seed, split và checksum rồi nạp nghiêm ngặt toàn bộ trọng số. Chỉ dùng bộ tệp đã xác minh từ nhóm. Không nhận checkpoint pickle qua giao diện. Nếu thiếu model cục bộ, mặc định ứng dụng tìm trọng số trên Hub hoặc trong cache. Để chỉ xem phim và khoanh vùng, dùng `--no-seg --no-det`. Một bản phát hành hỏng sẽ chặn khởi động để người vận hành biết lỗi.

```sh
uv run --locked --extra viewer python scripts/viewer.py --release outputs/hf_release/rib-seg-drr-ft
uv run --locked --extra viewer python scripts/viewer.py --release outputs/hf_release/rib-seg-no-drr
uv run --locked --extra viewer python scripts/viewer.py --no-seg
```

**Kiểm tra thông tin model.** Mặc định `--device auto` (tự dùng CUDA nếu máy có GPU hỗ trợ, ngược lại chạy CPU) và áp dụng cho cả segmentation lẫn fracture detection; có thể chọn thiết bị riêng cho detector qua `--det-device`. Để xem model đang chạy, bấm nút trạng thái (`Sẵn sàng` / `Phim 01`) cạnh logo.

### Phát hiện gãy (FRAC-03 / FRAC-04)

Ứng dụng dùng trực tiếp pipeline `FRAC-04` (`RibMapXPipeline`) kết hợp detector `F1-PROJECTED` (mặc định) hoặc `F0` (Faster R-CNN ResNet-50 FPN v2 ở độ phân giải `2048×2048`), tự động khôi phục tọa độ về ảnh gốc và chạy thuật toán anatomical association + abstention (`undetermined`). Adapter ONNX thử nghiệm cũ (`--extra detector`, `--detector *.onnx`) đã bị gỡ bỏ.

```sh
# Khởi động đầy đủ với SEG-S1 + F1-PROJECTED từ Hugging Face (cần HF_TOKEN cho SEG-S1 private)
uv run --locked --extra viewer python scripts/viewer.py --fetch-sample --device auto

# Dùng ngưỡng vận hành khóa trên validation (val_fp_0.5: F1=0.20162, F0=0.40163)
uv run --locked --extra viewer python scripts/viewer.py --seg-model SEG-S1 --det-model F1-PROJECTED --score-mode val_fp_0.5

# Nạp bản phát hành cục bộ (kiểm tra config.json, experiment.json và SHA-256 của trọng số)
uv run --locked --extra viewer python scripts/viewer.py --release outputs/hf_release/rib-seg-drr-ft --detector outputs/hf_release_frac/rib-frac-det-f1-projected

# Tắt nhánh detector nếu chỉ muốn xem phân đoạn
uv run --locked --extra viewer python scripts/viewer.py --no-det
```

Thư mục nghiên cứu truyền tay có thể chỉ khớp metadata đi kèm (`local_metadata`). Chỉ `registry` xác nhận SHA khớp danh mục. Nếu truyền riêng `--release <thư-mục>` thì chỉ chạy phân đoạn. Muốn chạy cả hai, truyền thêm `--detector` hoặc chọn `--det-model`.

Mọi tệp checkpoint rời (`.pt`/`.safetensors`) truyền qua `--seg-checkpoint` hoặc `--detector` đều **bắt buộc** đi kèm `--seg-model` / `--det-model` và phải khớp SHA-256 đã ghim trong `configs/association/frac04.yaml`. Mọi phim mở qua giao diện đều đi qua `POST /api/analyze` và pipeline suy luận chính thức (chế độ phim mẫu / `/api/sample` đã bị gỡ bỏ ở bản release).

## Kết nối PACS qua DICOMweb

Mặc định tắt. Chỉ bật với máy chủ nghiên cứu được phép truy cập, dùng tài khoản giới hạn quyền đọc. Máy chủ RibMap-X nhận cấu hình khi khởi động. Ví dụ cho Orthanc trên cùng máy có [plugin DICOMweb](https://orthanc.uclouvain.be/book/plugins/dicomweb.html).

```powershell
$env:RIBMAPX_DICOMWEB_URL = "http://127.0.0.1:8042/dicom-web"
.\.venv\Scripts\python.exe scripts/viewer.py
```

Với máy chủ khác, dùng HTTPS và chứng chỉ tin cậy. Cấp `RIBMAPX_DICOMWEB_TOKEN` cho Bearer hoặc cặp `RIBMAPX_DICOMWEB_USER` và `RIBMAPX_DICOMWEB_PASSWORD` cho Basic từ hệ thống quản lý bí mật. Không chép khóa vào mã nguồn hoặc trình duyệt. Không dùng chung hai cách. Tắt bằng cách bỏ các biến này rồi khởi động lại.

Trong **Mở phim** hoặc **Mở phim trước**, nhập Accession Number đầy đủ (1–16 ký tự chữ Latin, số, dấu chấm, gạch dưới hoặc gạch nối) hoặc Study Instance UID. Với UID ngắn hoặc mã ca trùng nhau, dùng tiền tố `uid:` trước UID. Phải có đúng một study khớp. Chọn đúng series và ảnh DX hoặc CR cần xem. Tìm lại nếu lựa chọn hết hạn sau 5 phút. Chưa hỗ trợ danh sách toàn viện, DIMSE, STOW-RS hay lưu ngược vào PACS.

Tìm kiếm sử dụng [QIDO-RS](https://dicom.nema.org/medical/dicom/current/output/chtml/part18/sect_10.6.html) và tải một instance bằng [WADO-RS](https://dicom.nema.org/medical/dicom/current/output/chtml/part18/sect_10.4.html). Chỉ máy chủ đã cấu hình nhận mã truy vấn và UID. Trình duyệt nhận danh sách rút gọn và mã lựa chọn tạm. Không tự động dò máy chủ. Kết nối đã thử với PACS mô phỏng cục bộ.

## Dữ liệu và phạm vi triển khai

Máy chủ chỉ lắng nghe trên loopback, xử lý một phim tại một thời điểm, không lưu tệp tải lên và không gửi ảnh sang dịch vụ ngoài. JSON, mask và ảnh tải xuống vẫn cần được bảo vệ. Ký tự nhận dạng có thể nằm trực tiếp trong pixel như mô tả ở [DICOM PS3.15, mục E.3.1](https://dicom.nema.org/Medical/dicom/current/output/chtml/part15/sect_E.3.html). Không dùng ứng dụng để khử định danh. Không chia sẻ cổng bằng tunnel hoặc reverse proxy.

Bản này dành cho một người trên máy cục bộ. Chưa có xác thực người dùng của viewer, phân quyền, lưu bệnh án, nhật ký kiểm toán hay thẩm định lâm sàng. Không mở 49 ảnh holdout trong ứng dụng. Xem [bàn giao kỹ thuật](viewer_handoff.md) để tái lập kiểm thử.
