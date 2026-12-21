# RibMap-X — Hướng dẫn sử dụng Hugging Face Hub

> **Phạm vi:** Hướng dẫn vận hành **sau khi** nhóm đã có Hugging Face Organization và hai Model Repositories. Dành cho cả 4 thành viên và coding agents. **Không** bao gồm tạo tài khoản, tạo organization, cài đặt hoặc đăng nhập CLI lần đầu.
>
> **Nguồn chuẩn:** GitHub quản lý code và cấu hình; Hugging Face (HF) quản lý **model artifacts được chọn**; local/lab quản lý dữ liệu y khoa, DRR, checkpoints trung gian và training logs lớn.
>
> **Cập nhật:** 31/10/2026. Đường dẫn/tên nút trên giao diện HF có thể thay đổi.

## 1. Hiểu đúng hai repository đang có

| Repository (theo tên đã thống nhất) | Vai trò | Khi nào có weights? |
|---|---|---|
| [`ribmap-x-team/rib-seg-no-drr`](https://huggingface.co/ribmap-x-team/rib-seg-no-drr) | **S0 — Baseline:** cùng kiến trúc, huấn luyện/fine-tune trực tiếp trên **X-quang thật**, **không** pretrain bằng DRR. | Sau khi chạy baseline và chọn checkpoint bằng validation. |
| [`ribmap-x-team/rib-seg-drr-ft`](https://huggingface.co/ribmap-x-team/rib-seg-drr-ft) | **S1 — Thử nghiệm:** pretrain bằng DRR từ CT, sau đó fine-tune trên **cùng dữ liệu X-quang thật** như S0. | Sau khi hoàn thành cả hai giai đoạn và chọn checkpoint bằng validation. |

*Đây là hai **phiên bản thí nghiệm của cùng nhiệm vụ rib segmentation**, không phải hai model chạy song song trong app.* Tên trên là tên dự kiến từ kế hoạch nhóm; nếu repo thực tế có tên khác, thay `repo_id` trong các ví dụ. Hai repo có thể để **Private** trong thời gian thực hiện đồ án.

Nhánh phát hiện gãy đã chuẩn bị hai model release local riêng. [Bộ phát hành detector FRAC-03](#bộ-phát-hành-detector-frac-03). Ứng dụng RibMap-X chọn một checkpoint segmentation và một checkpoint detection, sau đó liên kết kết quả từ code GitHub.

## 2. Dùng các mục trên trang Hugging Face

Mở model repo → những nơi cần sử dụng:

- **Model card / README:** mô tả model, dữ liệu, thí nghiệm, metric, giới hạn và nguồn GitHub. Mở **Edit model card** để sửa mô tả, ưu tiên mở PR khi sửa nội dung quan trọng.
- **Files and versions:** xem `README.md`, weights, config và lịch sử commit; so sánh những thay đổi đã tải lên. Không chỉnh/xóa weights tùy tiện.
- **Community:** mở Discussion/Pull Request để người khác review artifact hoặc thay đổi Model Card trước khi hợp nhất.
- **Settings:** xem/chỉnh visibility và các cấu hình repo; chỉ người phụ trách được thay đổi, **không** tự đổi sang Public/xóa/đổi tên.
- **Revision / tags:** dùng tag cho bản phát hành dễ đọc, dùng **full commit SHA** khi khóa kết quả và cấu hình inference.

> **Lưu ý:** HF model repo là kho artifacts có quản lý phiên bản, **không** thay GitHub code repo hoặc experiment tracker chi tiết.

## 3. File nào nên có trong mỗi Model Repository?

Cấu trúc **gợi ý cho một model release** (không cần tạo file trống trước khi có checkpoint):

```text
rib-seg-drr-ft/                 # S0 có cấu trúc tương tự
├── README.md                  # HF Model Card
├── model.safetensors          # Weights đã chọn; tên/định dạng tùy framework
├── config.json                # Kiến trúc + các tham số cần để nạp model
└── experiment.json            # Provenance và thông tin thí nghiệm
```

`model.safetensors` chỉ là **ví dụ**. Nếu dùng checkpoint `.pt`/`.pth`, kiểm tra định dạng, cách load và độ an toàn; ưu tiên weights-only/Safetensors nếu khả thi. **Không** upload nguyên thư mục training với hàng trăm epochs, cache, optimizer states không cần thiết, dữ liệu đầu vào hoặc ảnh bệnh nhân.

**Thông tin tối thiểu phải truy vết được** trong Model Card/`experiment.json`:

| Trường | Nội dung |
|---|---|
| `experiment_id` | `S0` hoặc `S1` (về sau `F0`, `F1` nếu hợp lệ) |
| `task` | Phân đoạn/đánh số xương; không nhầm với fracture detection |
| `architecture`, `initialization` | Tên kiến trúc và nguồn khởi tạo trước mọi giai đoạn |
| `training_stages` | Với S1: DRR pretrain → real-CXR fine-tune; S0: real-CXR only |
| `dataset_sources`, `split_version` | Tên nguồn và ID phiên bản split/manifest **không nhạy cảm** |
| `github_commit` | Full GitHub commit SHA của code chạy thực nghiệm |
| `seed`, `train_config` | Seed và mã/đường dẫn config tương ứng trong GitHub |
| `selection_metric` | Metric chọn checkpoint trên **validation**, không dùng test |
| `evaluation` | Metric trên validation/test, tập nào, điều kiện đo và giới hạn |
| `hf_revision` | Full HF commit SHA của bản phát hành, ghi vào báo cáo/GitHub sau khi upload |

Ví dụ `experiment.json` **minh họa, không phải kết quả thật**:

```json
{
  "experiment_id": "S1",
  "task": "rib_segmentation",
  "training_stages": ["drr_pretraining", "real_cxr_finetuning"],
  "github_commit": "REPLACE_WITH_FULL_GITHUB_SHA",
  "split_version": "REPLACE_WITH_APPROVED_SPLIT_ID",
  "seed": 42,
  "selection_metric": "validation_dice",
  "evaluation_status": "pending"
}
```

**Không** tự ghi kết quả giả, tỷ lệ cải thiện, độ tin cậy đã hiệu chuẩn hoặc tuyên bố hiệu quả lâm sàng khi chưa có chứng cứ.

## 4. Quy trình chuẩn mỗi khi có checkpoint mới

**Bước A — Trước upload:** người chạy train kiểm tra: nguồn dữ liệu và quyền sử dụng; đúng split; checkpoint được **chọn bằng validation**; code/config/seed được ghi lại; load và inference thử thành công trên một mẫu tổng hợp/được phép sử dụng.

**Bước B — Chuẩn bị release folder cục bộ riêng:** chỉ đặt `README.md`, weights, config và metadata **đã được rà soát**. Không upload trực tiếp toàn bộ `models/`, `data/`, `outputs/` hoặc `experiments/` từ máy train.

**Bước C — Review:** người khác trong nhóm đối chiếu Model Card và config với lần train; kiểm tra artifacts không chứa dữ liệu nhạy cảm. Ưu tiên HF Pull Request nếu có thay đổi quan trọng.

**Bước D — Upload lên repo đúng điều kiện:** S0 chỉ vào `rib-seg-no-drr`, S1 chỉ vào `rib-seg-drr-ft`; không ghi đè nhầm repo của nhau.

**Bước E — Khóa phiên bản:** kiểm tra lại các tệp trên web, tải thử và chạy inference; lưu **full HF commit SHA**, rồi đặt tag release sau khi mọi file đã ổn. Không coi `main` hoặc `latest` là phiên bản cố định cho báo cáo.

**Bước F — Cập nhật liên kết ở GitHub:** config inference/report dẫn đến đúng `repo_id@full_commit_sha`; không commit weights vào GitHub.

### Upload từ giao diện web

Ở **Files and versions → Add file → Upload files**, chọn các file đã kiểm tra, viết commit message rõ (`release(S1): validated checkpoint`). Với sửa đổi đáng kể, chọn **Open as a pull request** (nếu giao diện hỗ trợ) thay vì đưa thẳng vào `main`.

### Upload qua CLI (đã thiết lập đăng nhập từ trước)

```bash
# Chỉ upload thư mục release đã chọn lọc, KHÔNG phải thư mục dữ liệu/train.
hf upload ribmap-x-team/rib-seg-drr-ft ./release-S1 . --commit-message "release(S1): validated model artifacts"

# Nếu muốn tạo PR cho người khác review thay vì đẩy thẳng main:
hf upload ribmap-x-team/rib-seg-drr-ft ./release-S1 . --create-pr --commit-message "review(S1): candidate release"
```

Để tránh upload nhầm, luôn đối chiếu tên `repo_id`, thư mục nguồn và danh sách file trước khi chạy. Nếu `--create-pr` trả URL PR, mở tab **Community** để người khác kiểm tra rồi merge.

## 5. Quản lý phiên bản: main, commit, tag và PR

- **`main`:** trạng thái mới nhất được nhóm chấp nhận; có thể thay đổi theo thời gian, **không** dùng một mình để ghi kết quả paper.
- **Commit SHA (40 ký tự):** tham chiếu chính xác để tái lập bản model; ưu tiên ghim trong app và báo cáo.
- **Tag (`v1.0`, `v1.1`):** nhãn dễ nhớ đánh dấu một bản phát hành; không di chuyển/xóa tag đã được trích dẫn.
- **Pull Request:** nơi review thay đổi. Hạn chế PR chứa checkpoints thử nghiệm lớn vì lịch sử/PR refs có thể chiếm storage.

Ví dụ tạo tag **sau khi đã kiểm tra** bản đang ở `main`:

```bash
hf repos tag create ribmap-x-team/rib-seg-drr-ft v1.0
hf repos tag list ribmap-x-team/rib-seg-drr-ft
```

Nếu cần gắn tag vào một revision cụ thể, dùng `--revision FULL_HF_COMMIT_SHA`. **Không dùng `git push --force`, xóa history, di chuyển tags hay xóa repo** để “dọn dẹp” mà chưa được cả nhóm đồng ý và backup.

## 6. Tải đúng checkpoint để đánh giá / tích hợp app

```python
from huggingface_hub import hf_hub_download

SEG_REPO = "ribmap-x-team/rib-seg-drr-ft"
SEG_SHA = "REPLACE_WITH_FULL_HF_COMMIT_SHA"

weights_path = hf_hub_download(
    repo_id=SEG_REPO,
    filename="model.safetensors",  # thay đúng tên file thực tế
    revision=SEG_SHA,
    token=True,                    # cần quyền đọc khi repo Private
)
print(weights_path)
```

`hf_hub_download` **chỉ tải file**, không tự biết kiến trúc/custom model của RibMap-X. Code GitHub phải khởi tạo đúng kiến trúc, nạp weights, chuẩn hóa đầu vào giống khi train và xuất dự đoán theo interface đã thống nhất. Không sửa file nằm trong HF cache.

Lúc làm app cuối kỳ, cấu hình riêng cho **hai nhiệm vụ** (segmentation + fracture detection, nếu detector hợp lệ) và ghim riêng `repo_id`, `revision`, `filename` cho từng nhánh. **S0 và S1 là hai điều kiện so sánh; app mặc định chọn một trong hai**, không chạy cả hai trừ khi có tính năng so sánh thí nghiệm.

## 7. Bảo vệ thiết kế ablation của thầy

| Tiêu chí phải giữ thống nhất | S0: không DRR | S1: có DRR |
|---|---|---|
| Kiến trúc, loại khởi tạo, preprocessing ảnh thật | Giống nhau | Giống nhau |
| Real train/validation/test split | Giống nhau | Giống nhau |
| Giai đoạn DRR pretrain | Không | Có |
| Quy tắc fine-tune, chọn checkpoint và metric | Thống nhất | Thống nhất |
| Đánh giá cuối | Cùng test thật, **không dùng để chọn model** | Cùng test thật |

**“Without pretrain” ở đây nghĩa là không pretrain bằng DRR**, không bắt buộc khởi tạo random. Nếu cả hai dùng pretrained backbone có sẵn thì cần cùng nguồn khởi tạo. Chỉ khác biệt có chủ đích là bước DRR; nên nêu thêm chi phí train tăng lên và chạy nhiều seeds khi có điều kiện.

**Ràng buộc dữ liệu:** không trộn ảnh DRR từ cùng CT/bệnh nhân sang nhiều split; không ghép sai RibSeg v2 và RibFrac; không kết luận detector được cải thiện trên X-quang thật nếu chưa có nhãn kiểm chứng đủ tin cậy. Không coi nhãn chưa gán là âm tính. CANDID-PTX hiện **không nằm trong quy trình bắt buộc**.

## 8. Quyền, dữ liệu y khoa, storage Free

1. **Private không đồng nghĩa được phép upload.** Trước khi chia sẻ trọng số/dữ liệu, kiểm tra giấy phép và DUA của VinDr, RibFrac, RibSeg v2 và khả năng model/metadata tiết lộ thông tin nhạy cảm. DRR dẫn xuất từ CT cũng phải xét quyền đối với dữ liệu nguồn.
2. **Không upload raw CT/DICOM/NIfTI, VinDr được cấp theo thỏa thuận, nhãn bệnh nhân, patient identifiers, ảnh thực nghiệm nhạy cảm, token hoặc secrets** lên các model repos. Không đưa bệnh nhân vào tên file, commit message, Model Card hay PR.
3. **Quyền truy cập tối thiểu:** mỗi người dùng tài khoản cá nhân; token của script/agent chỉ cần **read** nếu chỉ tải model, token **write** chỉ dành cho người thật sự phát hành artifact. Không đưa token vào code/log/issue.
4. **Dung lượng:** Free organization hiện có **100 GB private storage tổng**, không phải 100 GB/người. Ưu tiên **best checkpoint/release**, tránh lưu mọi epoch, logs, checkpoints trung gian. Để dành chỗ cho nhánh detection sau này.
5. **Quản lý history:** xóa file khỏi `main` có thể **không** giải phóng ngay dung lượng do Git history/PR refs. Không tự dùng các thao tác xóa history/super-squash phá hủy các commit đã trích dẫn; nếu cần phải review, backup và cập nhật toàn bộ tham chiếu.
6. **Public release:** chỉ thực hiện sau khi kiểm tra quyền tái phân phối weights/metadata/ảnh minh họa và được nhóm chấp thuận; không tự đổi repo từ Private sang Public.

HF là nơi lưu **artifacts**, không phải mặc định có GPU miễn phí. GPU/DRR training thực hiện ở local/lab; HF chỉ dùng model hosting và versioning ở giai đoạn hiện tại.

## 9. Phân công thao tác và tình huống thường gặp

| Tình huống | Cách xử lý chuẩn |
|---|---|
| Thành viên hoàn tất một run nhưng chưa tốt | Giữ checkpoint/log **local/lab**, ghi kết quả trong tracking của nhóm; chưa upload HF. |
| S0 hoặc S1 có checkpoint tốt hơn | Review config/metric/quyền dữ liệu → upload release → kiểm tra download/inference → ghim full SHA. |
| Hai người cùng chỉnh một repo | Trao đổi trước, sửa bằng PR; tránh hai người đồng thời upload vào `main`. |
| App vô tình tải phiên bản mới | Thay `revision="main"` bằng **full HF commit SHA** đã khóa. |
| Repo bị đầy | Kiểm kê releases và refs; đừng xóa tùy tiện checkpoint đã được dùng trong báo cáo. |
| Có thêm nhánh fracture | Tạo repo theo **điều kiện thí nghiệm** phù hợp, chỉ khi dữ liệu và bằng chứng cho phép. |
| Chuẩn bị kết quả báo cáo/paper | Khóa GitHub commit, data split ID, S0/S1 full HF SHA, metric protocol và giới hạn. |

### Checklist trước khi đánh dấu một release là “đã duyệt”

- [ ] Đúng repository và đúng điều kiện thí nghiệm S0/S1.
- [ ] Có checkpoints nạp được, config inference hợp lệ, kiểm thử cơ bản đã chạy.
- [ ] Có provenance: GitHub SHA, split/version, seed, cách khởi tạo và chọn checkpoint.
- [ ] Model Card ghi rõ dữ liệu, metric, điều kiện đo, giới hạn, **không bịa số liệu**.
- [ ] Không có dữ liệu y khoa nhạy cảm, dữ liệu bị cấm tái phân phối hoặc secrets.
- [ ] Ít nhất một thành viên khác đã review.
- [ ] Đã thử tải bằng revision cố định, ghi **full HF SHA** ở tài liệu thí nghiệm/app.

## 10. Tài liệu chính thức để kiểm tra khi HF thay đổi

- [Hub repositories — Git, Xet và mô hình làm việc](https://huggingface.co/docs/hub/repositories)
- [Files & repository usage (UI / CLI)](https://huggingface.co/docs/hub/repositories-getting-started)
- [Upload files](https://huggingface.co/docs/huggingface_hub/guides/upload)
- [Download files và `revision`](https://huggingface.co/docs/huggingface_hub/guides/download)
- [Branches, tags, repo settings](https://huggingface.co/docs/huggingface_hub/guides/repository)
- [Pull Requests và Community](https://huggingface.co/docs/hub/repositories-pull-requests-discussions)
- [Model Cards](https://huggingface.co/docs/hub/model-cards)
- [Storage limits](https://huggingface.co/docs/hub/storage-limits)
- [Access tokens và scope](https://huggingface.co/docs/hub/security-tokens)

**Nguyên tắc ngắn gọn:** `GitHub = code + cấu hình`, `Local/Lab = dữ liệu + training`, `Hugging Face = checkpoint được duyệt + phiên bản cố định + Model Card`; **S0 vs S1 là phép so sánh nghiên cứu, không phải hai model của app cuối**.

## Bộ phát hành detector FRAC-03

Hai bộ file đã được chuẩn bị tại `output/hf_realese_frac/`. Tên đích dưới đây dành cho kho model riêng của nhóm. `hf_revision` đang để `null` vì đây là các bản local.

| Thư mục con cần chọn | Model repository đích | Nguồn trọng số |
|---|---|---|
| `rib-frac-det-f0/` | `ribmap-x-team/rib-frac-det-f0` | `XRAYDAR-DET-F0-42-001/finetune/best.pt` |
| `rib-frac-det-f1-projected/` | `ribmap-x-team/rib-frac-det-f1-projected` | `XRAYDAR-DET-F1-PROJECTED-42-001/finetune/best.pt` |

Ở tab **Files and versions → Add file → Upload files** của từng Model repository, đưa **sáu file của đúng thư mục con** lên thư mục gốc của repo. Gói gồm `README.md` cho model card, `model.safetensors` cho weights-only, `config.json` để khởi tạo detector, `experiment.json` cho provenance, `metrics.json` cho validation và `SHA256SUMS` để kiểm tra. Khi đã xuất bản, ghi `repo_id`, full commit SHA của Hub và SHA trọng số vào hồ sơ bàn giao. [Hướng dẫn tải lên](https://huggingface.co/docs/huggingface_hub/guides/upload).

`paired_validation.json` ở thư mục cha dành cho nhóm. Các checkpoint pretrain, last, log và dataset giữ ở HPC hoặc kho hạn chế được mô tả trong [bàn giao FRAC-04](frac_task4_handoff.md). Khi cần chạy lại F1, dùng checkpoint liên quan trong run HPC. Cả hai bộ model hiện dùng cho đánh giá nghiên cứu. Kiểm tra quyền chia sẻ và quyền truy cập nhóm trước khi xuất bản. [Điều kiện nguồn X-Raydar](https://huggingface.co/datasets/dnamodel/xraydar-multimodal) · [RibFrac](https://zenodo.org/records/3893508).

### Tạo lại bản local

Trong môi trường FRAC-03, cài thêm `safetensors` để đóng gói. Lệnh dưới đây chạy từ gốc repo sau khi đặt hai run theo cấu trúc HPC. Nếu bản tải F1 có `pipeline_metadata.json`, `pretrain/` và `finetune/` đặt trực tiếp trong `experiments/runs/`, dùng `--f1 experiments/runs`. Đường dẫn `--out` cần chưa tồn tại.

```bash
python -m pip install safetensors
python scripts/prepare_hf_fracture_release.py \
  --f0 experiments/runs/XRAYDAR-DET-F0-42-001 \
  --f1 experiments/runs/XRAYDAR-DET-F1-PROJECTED-42-001 \
  --out output/hf_realese_frac
```

Script đối chiếu best checkpoint và config với run metadata. Nó kiểm tra nạp trọng số nghiêm ngặt và so sánh box, score, label trên cùng ảnh tổng hợp 2048 px trước và sau lưu. Khi chỉ sử dụng gói local, dùng đoạn mã nạp model trong `README.md` của từng model.
