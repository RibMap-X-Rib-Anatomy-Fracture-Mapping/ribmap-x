# FRAC-01 — Kiểm kê CT và đầu vào tạo DRR cho nhánh gãy

- **Phạm vi**: CT RibFrac, mask gãy 3D, RibSeg v2 và liên kết với ảnh PA của S1. Tình trạng và cách chạy với ảnh thật X-Raydar nằm ở [bàn giao FRAC-03](frac_task3_handoff.md).
- **Giao thức**: [v1.1 và phụ lục detector](RibMap-X_experiment_protocol.md#frac-xraydar-v1--det-f0). CT dùng tập train/validation chính thức của RibFrac. Các ca test RibFrac dành riêng.
- **Bên tiếp nhận**: [FRAC-02](frac_task2_handoff.md) để tạo nhãn gãy 2D, FRAC-03 để train detector, FRAC-04 để nghiên cứu liên kết số sườn.

## 1. Kiểm kê CT đã xác minh

- RibFrac phát hành nhãn cho 500 CT. Train có 420 ca dương. Validation có 60 ca dương và 20 ca nền. Có 4.422 ổ gãy, trong đó 2.575 ổ có mã loại `-1` và vẫn là nhãn dương.
- Đối chiếu được mask, CSV và header NIfTI 352 byte cho 500 ca. Sau kiểm tra từ S1, 489 ca có ảnh PA dùng được để sản xuất nhãn chiếu, gồm 420 train và 69 validation theo RibFrac. Đây là ghép ảnh nguồn, kết quả train còn phụ thuộc CT đầy đủ, kết quả chiếu và chất lượng nhãn cuối.
- `ct_geometry.json` ngoài Git có SHA-256 `7682f328185c5283f149c99d4cae48e3c5161d9c34692efdef9ed3c08df04fd9`. CT đầy đủ cần đối chiếu SHA-256 với S1 trước khi chiếu. Các kiểm tra header không xác nhận nội dung voxel của CT gốc.

## 2. API và cách chuyển giao

`ribmapx.preprocessing.fracture_data.audit_ct(root)` kiểm kê CT, mask gãy, mask giải phẫu và danh sách chính thức. `scripts/prepare_frac02_inputs.py` xác nhận đúng hash CT và mask giải phẫu theo nguồn render S1. Runner `MODE=prepare-drr` dùng hai bước đó trước khi chiếu các khung gãy tự động. [Lệnh trên HPC](frac_task2_handoff.md#7-tạo-nhãn-gãy-bằng-phép-chiếu-tự-động-cho-lượt-train-thử).

## 3. Nguồn ảnh và mask ngoài Git

Download the CSV and label ZIP files from [train 1](https://zenodo.org/records/3893508),
[train 2](https://zenodo.org/records/3893498) and [validation](https://zenodo.org/records/3893496).
Keep under data/frac01. Extract ZIP members with their original names.
Place RibFracN-image.nii.gz, RibFracN-label.nii.gz and RibFracN-rib-seg.nii.gz
anywhere below this root. Copy configs/splits/ribseg_ct_v1.json and the
[PA archive](https://drive.google.com/file/d/1LTO4ELAECco3quqZMWm8-qeJ-uCM2B9m/view)
drr_manifest.json to its top level. Keep all data and reports off Git.

```text
a9edd6fcdf9e8d485982cec2148727e0f98d922e28038ee5e08064e44feaa69d  drr_manifest.json
64dffc0a666b31750cc61ce4ee4f66c5b39e58487b69125076037452fd656f55  ribfrac-train-info-1.csv
5dc4031bf8c5ae074b6b78fcdfe39421106fcafda2268e5a60c02b39caf895a7  ribfrac-train-info-2.csv
0350a55f51a908ec71ade64d2fdb7aba490903acbc0907e10697f0b61412ebb1  ribfrac-train-labels-1.zip
c9b1715eb3095964e42f2bdeeb155055fac54757ad35a3cd4b8beb02367e90db  ribfrac-train-labels-2.zip
3c0bce408aa491b7a42c23cc1dec1c73b67a86fdd5b3aabaaade8d1064f2e1de  ribfrac-val-info.csv
f620d5bad3e6e4337dcca0c314e8ca980e8a889dde5b582dd16cad6f07950bf4  ribfrac-val-labels.zip
38eb81cfaebc7e42d0f9f14b0451dc7972bc49b16dec0db4761386c5f67e5725  ribseg_ct_v1.json
```

## 4. Việc tiếp theo

- Xác định vị trí lưu các CT đầy đủ trên HPC. Các gói header và mask 3D có thể dùng lại từ Task 1. Đối chiếu hash CT với ảnh PA S1 trước khi xuất bộ nhãn mới.
- Chạy `MODE=prepare-drr` và kiểm tra `qa.json`, số khung xuất và SHA-256 manifest. Ảnh, mask, báo cáo theo ca và checkpoint ở ngoài Git.
- Hồ sơ kiểm kê ảnh thật đời trước được giữ trong [lịch sử bàn giao](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/blob/ee924b54248661e39c1222388fc042c6f3a869bd/docs/frac_task1_handoff.md).
