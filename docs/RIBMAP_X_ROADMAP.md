# RibMap-X — Roadmap tổng thể

> **Đồ án:** Xử lý ảnh y khoa · **Nhóm:** 4 thành viên  
> **Phạm vi tài liệu:** Kế hoạch chung theo từng mốc, không phân công cá nhân và không ấn định ngày tháng.  
> **Định hướng nghiên cứu:** Kiểm chứng liệu **pre-training trên ảnh X-quang mô phỏng từ CT (DRR)** có cải thiện hiệu quả trên **X-quang thật** so với cách huấn luyện trực tiếp trên ảnh thật, theo yêu cầu của giảng viên. **Không sử dụng CANDID-PTX.**

## Lộ trình triển khai

Nhánh phát hiện gãy đã có hai detector F0 và F1-PROJECTED được đối chiếu trên validation X-Raydar. F0 có FROC trung bình cao hơn và được ưu tiên khi bắt đầu tích hợp. F1-PROJECTED được giữ để so sánh. Bước tiếp theo là liên kết box với sườn trên ảnh gốc, bổ sung nhãn tham chiếu nếu đo độ đúng số sườn trên ảnh thật và khóa cấu hình trước đánh giá test. [Kết quả FRAC-03](frac_task3_handoff.md) · [Bàn giao FRAC-04](frac_task4_handoff.md).

### Mốc 1 — Thống nhất bài toán và kết quả cần xây dựng

Cả nhóm làm rõ RibMap-X sẽ nhận ảnh X-quang ngực và tạo ra những kết quả nào: bản đồ các xương sườn, vị trí nghi gãy và thông tin xương tương ứng nếu xác định được. Nhóm thống nhất cách quy ước bên trái/phải, đánh số xương, định dạng đầu ra và trường hợp hệ thống phải báo **“chưa xác định”** thay vì cố đưa ra một kết luận. Cũng cần phân biệt chức năng có thể đánh giá bằng dữ liệu hiện có với chức năng mới ở mức thử nghiệm. Từ đầu, nhóm xác định rõ câu hỏi nghiên cứu chính: **học trước bằng DRR có giúp mô hình hoạt động tốt hơn trên X-quang thật hay không?** Mốc này hoàn thành khi cả nhóm có cùng một phạm vi công việc và biết cần dùng kết quả nào để chứng minh hiệu quả của đồ án.

### Mốc 2 — Kiểm tra dữ liệu và xác nhận tính khả thi

Nhóm kiểm tra quyền truy cập, giấy phép sử dụng, nội dung nhãn và số lượng mẫu thực tế của từng nguồn trước khi bắt đầu huấn luyện. **RibSeg v2** cung cấp CT và nhãn xương để xây dựng bản đồ xương trên ảnh mô phỏng; **RibFrac** cung cấp thông tin gãy trên CT, nhưng chỉ được ghép với RibSeg v2 nếu đối chiếu chính xác mã ca và hệ tọa độ. **VinDr-RibCXR** là nguồn X-quang thật để huấn luyện và kiểm tra bản đồ/đánh số xương, với phạm vi nhãn R1–R10 và L1–L10. **X-Raydar Multimodal** cung cấp ảnh thật và khung gãy cho nhánh phát hiện gãy. Đồng thời, nhóm kiểm tra dung lượng lưu trữ, GPU và khả năng tạo DRR. Kết thúc mốc này phải biết chắc dữ liệu nào dùng được, dữ liệu nào chưa đủ và các thí nghiệm thực sự khả thi.

### Mốc 3 — Chuẩn bị môi trường và quy trình làm việc

Sau khi xác nhận dữ liệu, nhóm tổ chức repository, cài đặt môi trường và xây dựng quy trình chạy chung để các thành viên có thể thực hiện và kiểm tra kết quả theo cùng một cách. Mã nguồn, cấu hình, tài liệu và kiểm thử được quản lý bằng Git; dữ liệu y khoa lớn và checkpoint được lưu ở nơi phù hợp, tách khỏi repository và tuân thủ điều kiện sử dụng. Nhóm cũng thống nhất cách đặt tên thí nghiệm, ghi nhận phiên bản dữ liệu, tham số, kết quả và mô hình đã lưu để tránh thất lạc hoặc không thể tái hiện kết quả. Trước khi đi tiếp, cần chạy thử thành công một luồng xử lý nhỏ từ đọc ảnh, đọc nhãn đến lưu đầu ra, bảo đảm nền tảng kỹ thuật hoạt động ổn định.

### Mốc 4 — Chuẩn hóa dữ liệu và chuẩn bị tập huấn luyện

Nhóm xây dựng quy trình đọc, kiểm tra và chuẩn hóa ảnh cùng nhãn của từng bộ dữ liệu. Những việc quan trọng gồm kiểm tra hướng ảnh, kích thước, định dạng nhãn, nhãn xương theo bên/số và độ khớp giữa chú giải với ảnh; các trường hợp lỗi hoặc không rõ phải được ghi nhận thay vì tự sửa theo suy đoán. Dữ liệu được tách thành tập huấn luyện, validation và kiểm thử theo bệnh nhân hoặc ca gốc khi có định danh phù hợp, đồng thời kiểm tra nguy cơ ảnh trùng giữa các nguồn. **Mọi DRR sinh từ cùng một CT phải nằm trong cùng một tập**, và tập kiểm thử X-quang thật phải được giữ riêng đến giai đoạn đánh giá cuối. Mốc này hoàn tất khi dữ liệu đã được kiểm tra, cách chia tập được cố định và mọi thí nghiệm sau đó có thể sử dụng thống nhất.

### Mốc 5 — Xây dựng mô hình đối chứng trên X-quang thật

Nhóm bắt đầu bằng hướng đơn giản nhất: huấn luyện hoặc fine-tune một mô hình 2D trực tiếp trên X-quang thật **mà không pre-train bằng DRR**. Trọng tâm trước tiên là bản đồ và đánh số xương với VinDr-RibCXR, vì đây là nhiệm vụ có nhãn phù hợp để đo kết quả. Với phát hiện gãy, F0 học trên tập train X-Raydar, dùng cùng phân vùng ảnh thật với bước fine-tune F1. Ghi rõ giới hạn đánh giá ở cấp ảnh. Trong quá trình chạy, nhóm lưu cấu hình, checkpoint, kết quả trên validation và các lỗi thường gặp. Đây là **baseline A** để so sánh với hướng học trước bằng DRR ở các mốc sau, vì vậy cần có kết quả ổn định và cách đánh giá rõ ràng trước khi chuyển tiếp.

### Mốc 6 — Tạo và kiểm tra ảnh X-quang mô phỏng từ CT

Từ các CT và nhãn hợp lệ, nhóm thiết lập quy trình tạo **DRR**, tức ảnh X-quang 2D mô phỏng từ dữ liệu CT 3D. Nhãn xương được chiếu sang cùng mặt phẳng ảnh để tạo dữ liệu học có chú giải giải phẫu; nhãn gãy chỉ được đưa vào khi dữ liệu CT, tọa độ và khả năng quan sát trên ảnh chiếu đã được kiểm tra. Nhóm thử trên một số ca trước, xem trực quan ảnh DRR và mặt nạ, rồi mới mở rộng số lượng ảnh. Điểm cần chú ý là **một ổ gãy có nhãn trên CT không nhất thiết nhìn thấy được trên ảnh X-quang mô phỏng**, vì vậy không thể tự xem mọi vùng gãy được chiếu là nhãn gãy rõ ràng. Mốc này hoàn thành khi có tập DRR đạt kiểm tra chất lượng, truy nguyên được CT gốc và đủ phù hợp để thử pre-training.

### Mốc 7 — Pre-train trên DRR và fine-tune trên X-quang thật

Nhóm sử dụng ảnh DRR để **pre-train mô hình 2D**, trước hết cho nhiệm vụ bản đồ/đánh số xương, sau đó tiếp tục fine-tune trên **cùng tập X-quang thật** đã dùng ở mốc 5. Như vậy, hai hướng chỉ khác nhau ở việc mô hình có được học trước từ DRR hay không, còn mục tiêu cuối cùng vẫn là làm tốt trên ảnh thật. Nếu nhánh phát hiện gãy có dữ liệu thật đủ phù hợp và nhãn DRR đáng tin cậy, nhóm có thể áp dụng tương tự; nếu không thì không đưa ra kết luận về khả năng cải thiện phát hiện gãy trên ảnh thật. Trong toàn bộ quá trình, checkpoint và kết quả ở từng giai đoạn được lưu riêng. Mốc này hoàn thành khi có **baseline B** — mô hình đã pre-train bằng DRR rồi fine-tune trên ảnh thật — sẵn sàng để đánh giá đối chứng.

### Mốc 8 — Thực hiện ablation study theo yêu cầu giảng viên

Đây là thí nghiệm trọng tâm của đồ án: so sánh **A — huấn luyện/fine-tune trực tiếp trên X-quang thật** với **B — pre-train trên DRR rồi fine-tune trên chính dữ liệu X-quang thật đó**. Để phép so sánh công bằng, hai hướng phải dùng cùng kiến trúc, cùng kiểu khởi tạo ban đầu, cùng tập dữ liệu thật, cách xử lý, thước đo và quy tắc chọn mô hình; khác biệt có chủ đích là giai đoạn học trên DRR. Nhóm đánh giá trên **cùng tập kiểm thử X-quang thật chưa dùng để chọn mô hình**, ưu tiên Dice/IoU và độ đúng đánh số xương cho nhánh bản đồ xương; chỉ bổ sung chỉ số phát hiện gãy nếu có nhãn thật hợp lệ. Kết quả cần trình bày cả trường hợp cải thiện, không cải thiện hoặc chưa đủ bằng chứng, thay vì mặc định DRR sẽ có lợi. Mốc này hoàn thành khi có bảng kết quả A/B, cấu hình tái lập và kết luận phù hợp với dữ liệu.

### Mốc 9 — Kết nối các thành phần thành hệ thống RibMap-X

Khi các nhánh đã được kiểm tra riêng, nhóm kết hợp đầu ra bản đồ xương với các vùng nghi gãy để tạo kết quả trên một ảnh X-quang. Bước liên kết ban đầu nên dùng quy tắc hình học dễ kiểm tra, chẳng hạn vùng giao nhau, khoảng cách đến xương và tính nhất quán về bên/số xương. Với vùng gãy gần nhiều xương, xương chồng lấp hoặc dự đoán không đủ rõ, hệ thống phải cho phép trả về **“chưa xác định”**. Nhóm kiểm tra toàn bộ luồng từ nhập ảnh đến ảnh chú thích và báo cáo, đồng thời phân biệt rõ phần nào đã được kiểm chứng định lượng và phần nào mới là minh họa chức năng. **Độ chính xác của việc gắn ổ gãy với đúng số xương chỉ được công bố khi có nhãn tham chiếu tương ứng**; không lấy kết quả trên DRR thay cho bằng chứng trên X-quang thật. Mốc này hoàn thành khi pipeline đầu-cuối chạy nhất quán và xử lý hợp lý các trường hợp mơ hồ.

### Mốc 10 — Đánh giá cuối và hoàn thiện sản phẩm đồ án

Nhóm tổng hợp kết quả của từng nhánh và toàn hệ thống, kiểm tra các tình huống dễ sai như xương chồng lấp, gãy khó nhìn thấy, ảnh chất lượng thấp hoặc dự đoán nhầm bên/số xương. Báo cáo cần thể hiện rõ kết quả trên **ảnh thật** so với **DRR**, sự khác biệt giữa baseline A/B, những ví dụ đúng và sai, chi phí thực nghiệm cùng các giới hạn về dữ liệu. Sau khi khóa kết quả đánh giá, nhóm hoàn thiện giao diện demo, hướng dẫn chạy, cấu hình tái lập, tài liệu nghiên cứu, báo cáo và phần trình bày bảo vệ. Chỉ sử dụng ảnh đã được phép cho mục đích minh họa và không mô tả hệ thống như công cụ chẩn đoán lâm sàng. Mốc cuối hoàn thành khi nhóm có sản phẩm chạy được, thí nghiệm đối chứng rõ ràng và kết luận được chứng minh bằng các kết quả thực tế.

## Cách đối chứng bắt buộc

| Hướng thử nghiệm | Quy trình | Ý nghĩa |
| --- | --- | --- |
| **A — Không dùng DRR pre-training** | Khởi tạo mô hình → huấn luyện/fine-tune trực tiếp trên X-quang thật → đánh giá trên ảnh thật. | Mức kết quả nền để đối chiếu. |
| **B — Có DRR pre-training** | Khởi tạo tương đương → pre-train trên DRR → fine-tune trên **cùng tập X-quang thật** → đánh giá trên **cùng tập ảnh thật**. | Kiểm tra giá trị bổ sung của việc học trước từ DRR. |

Ở đây, **“không pre-training” nghĩa là không pre-train bằng DRR**, không nhất thiết là huấn luyện từ đầu với trọng số ngẫu nhiên. Nếu sử dụng trọng số nền có sẵn, cả hai hướng phải được khởi tạo tương đương. Việc so sánh được ưu tiên và bắt buộc thực hiện ở **nhánh bản đồ xương** với VinDr-RibCXR; nhánh phát hiện gãy chỉ kết luận định lượng trên X-quang thật nếu nhãn gãy thực tế đủ hỗ trợ thiết kế thí nghiệm. CANDID-PTX không nằm trong kế hoạch.

## Nguyên tắc xuyên suốt

Mọi giai đoạn phải sử dụng đúng nhãn cho đúng nhiệm vụ, không tự coi dữ liệu thiếu nhãn là dữ liệu âm tính và không để cùng một bệnh nhân hoặc CT gốc xuất hiện ở cả tập huấn luyện và kiểm thử. Kết quả của hai hướng A/B phải được lưu và so sánh minh bạch, kể cả khi pre-training bằng DRR không mang lại cải thiện. Khi dữ liệu không đủ để kiểm chứng phát hiện gãy hoặc gắn đúng số xương trên X-quang thật, nhóm cần công bố đó là giới hạn thay vì suy diễn từ ảnh mô phỏng. RibMap-X là **nguyên mẫu nghiên cứu hỗ trợ đọc ảnh**, không phải công cụ chẩn đoán; việc không phát hiện vùng nghi gãy không được hiểu là đã loại trừ gãy xương.
