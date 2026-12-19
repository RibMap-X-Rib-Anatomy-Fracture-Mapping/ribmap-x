# FRAC-01 — Fracture Data Preparation & Feasibility (AI & Contributor Handoff)

* **Task ID / Scope:** `FRAC-01 — Fracture Dataset Audit (RibFrac + VinDr-CXR), S0/S1 Leakage Check & v1 Cohort Freeze`
* **Date (UTC / Local):** `2026-12-16`
* **Author / AI Agent:** `FRAC-01 Contributor + Antigravity`
* **Protocol Version:** `docs/RibMap-X_experiment_protocol.md` **v1.1** *(+ FRAC-01 v1 Appendix; SEG-S0/S1 locked unchanged)*
* **Git Branch & Commit SHA:** `feat/frac-01-data` *(PR #17 QC remediation)*
* **Status:** `READY_FOR_REVIEW` *(v1 bundle frozen & validated; `DET-F0/F1` training remains `BLOCKED`)*
* **Upstream Handoffs Read:** `docs/task1_handoff.md`, `docs/s1_task1_handoff.md`, `docs/s1_task2_handoff.md`, `docs/s1_task3_handoff.md`, `docs/eval_ablation_handoff.md`, `docs/s1_drr_hpc_run_report.json`
* **Downstream Consumer(s):** `FRAC-02` (CT→DRR fracture projection), `FRAC-03` (`DET-F0/F1`, blocked pending protocol approval), `FRAC-04` (rib–fracture association & uncertainty)

---

## 0. Locked v1 Summary & Direct Answers to the 5 Mandatory FRAC-01 Questions

> **Authoritative Reference:** Use the locked v1 figures and hashes in this section and Section 6. Earlier CSV-only (`2bfe9a5c...`) and pre-stratification (`e6d1be0c...`) simulations in Section 5 are **historical audit records only**.

| # | Mandatory FRAC-01 Question | Verified Locked v1 Answer |
|---|---|---|
| **1** | **How many RibFrac CTs have valid fracture annotations?** | **500** released CTs (`420` train: `420` positive, `0` negative; `80` val: `60` positive, `20` background-only negative) with **4,422** fracture instances. `label_code` distribution: **`-1` (unknown, kept positive): `2,575`**, **`1` (buckle): `687`**, **`2` (nondisplaced): `630`**, **`3` (displaced): `321`**, **`4` (segmental): `209`**. `500/500` match CSV-vs-mask instance IDs and 352-byte NIfTI-1 LPS headers (`0.0 mm` max affine delta). `160` official test CTs have no public labels (`unlabeled`). Full CT voxel payloads & renderer source hashes remain unverified (`ct_split.json` has `0` cases until full CTs are staged). |
| **2** | **How many CTs join with `RibSeg v2` rib masks and existing PA DRRs?** | **3-stage funnel `500 → 490 → 489`:** `500/500` physically match `RibSeg v2` grid; **`10`** RibFrac val cases (`RibFrac446, 448, 452, 461, 462, 471, 474, 485, 487, 490`) were excluded at S1 CT QA (`author_missing_labeling`, `author_label_wrong`, `author_missing_majority_ribs`, marked `ribseg_qa_status="excluded"`, `s1_ribseg_excluded`) → **`490`** RibSeg QA-valid; **`1`** more (`RibFrac439`) was excluded at S1 DRR QA (`dropped_3d_ribs_in_projection`) → **`489`** PA DRR QA-valid (`420` RibFrac-train + `69` RibFrac-val; covers all **`480/480`** positives + `9/20` background-only). **S1 split breakdown of the 489 PA-valid CTs:** **`395` S1 train** (`337` RibFrac-train + `58` RibFrac-val) and **`94` S1 val** (`83` RibFrac-train + `11` RibFrac-val) — **0 independent holdout CTs** for any pipeline using `SEG-S1-42-001`. |
| **3** | **How many VinDr-CXR fracture images, independent BBoxes, and credible negatives?** | Raw official CSVs: `15,000` train (`90` positive, `300` raw boxes, `199` IoU≥0.5 distinct-reader components; `49/22/19` with 1/2/3 readers) and `3,000` official test (`11` positive, `17` consensus boxes). **Frozen v1 internal cohort (`14,640` = `10,248 / 2,196 / 2,196`, `partitions_sha256 = a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8`):** **`88`** positive images (`62 / 13 / 13`), **`187`** independent BBox components at IoU≥0.5 (`134 / 23 / 30`), of which **`63`** are protocol-supported consensus components (`42 / 10 / 11`) across **`36`** `positive_consensus` images (`24 / 6 / 6`), `1` `positive_needs_review` image (`train`), `51` `positive_single_reader_only` (`37 / 7 / 7`), and **`72/88`** positive images contain ≥1 component needing review. Credible internal negatives: **`10,467`** unanimous `No finding` + **`4,085`** `hard_negative_other_findings` (candidates only, review required). Official test stays separate (`4` possible S0 overlap IDs flagged including ambiguous rank-2 match when `gap < 0.02`, `1` duplicate PNG copy). Open risk: `29/245` S0 queries remain `weak_ranked_candidate` and `6/49` S0 holdout queries were not confirmed by the `0.80` high-pass screen. |
| **4** | **Is there enough real X-ray data to train a fracture detector?** | **NO for clinical benchmarking — `DET-F0/F1` remains `BLOCKED`.** Only `88` internal positives (`36` with clean multi-reader consensus; only `6` in val and `6` in internal test) and `11` official test positives (1 image shifts sensitivity ~9 percentage points). Additionally, the Kaggle `384×384` mirror square-warps aspect ratio and downsamples ~6–8× vs original DICOMs (~2,000–3,000 px), risking loss of subtle rib fracture signal. Data supports **exploratory experiments only** after group protocol approval, PhysioNet original DICOM / licensing verification, S0 overlap clearance, and review of the 72 flagged positives. |
| **5** | **Do VinDr-CXR fracture BBoxes have anatomical rib IDs? Is expert verification feasible?** | **`anatomical_rib_ids_present = False` (`rib_ids_present = False`)** — VinDr-CXR provides 2D `Rib fracture` BBoxes only, with no left/right side or rib number (`R1–R10, L1–L10`). **Expert verification is highly feasible:** the official VinDr-CXR test set has only **11 positive images / 17 BBoxes** (or **24 images** if combined with the 13 internal test positives), making radiologist side + rib-number labeling practical as a quantitative benchmark for `FRAC-04`. (3D `RibFrac + RibSeg v2` can generate simulated rib–fracture pairs on DRR for algorithm prototyping, but never substitutes for real-CXR evaluation.) |

### Locked v1 Bundle Artifacts (`outputs/frac01_v1/`, off-Git)

| File | Bytes | SHA-256 | Notes |
|---|---:|---|---|
| `split.json` | 742,996 | `6b71ccf634e51fcf49a891cbac0dcfabd675575390e3295f1542adbe9f5d6947` | `partitions_sha256 = a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8`, canonical `sha256 = 69040b6bd67be25ac70b3c14a10eb3904a7d22d4adfaf0ec90b594a6165c1f4a` |
| `labels.json` | 43,277,278 | `2ddbe80684328fdb7d6e8fc56795281109f217ee0f2a3b0547eb7776e6086a33` | Unified distinct-reader `iou_components`, strict `is_protocol_supported` & `malformed_excluded` precedence |
| `ct_geometry.json` | 545,413 | `7682f328185c5283f149c99d4cae48e3c5161d9c34692efdef9ed3c08df04fd9` | 500 released CTs, `s1_split` + `ribseg_qa_status` + `summary` (`500 → 490 → 489`, `395` S1 train / `94` S1 val) |
| `validation.json` | 23,794 | `2648dcb55eafea3813ceb308e3cf417e161203f8336a10be766be4a3de7ad8e2` | Gatekeeper verification & 72-image positive review queue |

---

## 1. Scope

Training is blocked. The CT inventory and the real X-ray label audit are independent.
FRAC-02 may inspect projection geometry after CT QA. FRAC-03 needs an approved
protocol amendment for either F0 or F1. FRAC-04 needs independent expert rib IDs
for quantitative association evaluation.

## 2. Protocol v1.1

Use official RibFrac train and validation for independent fracture experiments.
Test is inference only. Preserve frozen S1 partitions separately. Of 69 validation
cases with QA-valid DRRs, 58 were S1 training cases and 11 were S1 validation
cases. None is an independent holdout for a pipeline using that S1 checkpoint.
Keep positive instance IDs with unknown type (-1). Missing annotations never
establish a negative. A projected box cannot establish lesion visibility.

## 3. Interfaces

Run from the repository root after staging the files below.

```sh
python scripts/inspect_fracture.py --ct-root data/frac01 --allow-missing --output-dir outputs/frac01_review
```

`ribmapx.preprocessing.fracture_data.audit_ct(root)` produces ct_manifest.json
through the CLI. Cases include physical geometry in LPS millimetres, instance
IDs scoped to public_id, QA reasons, official partition, optional S1 partition
and view references. ct_split.json contains only cases passing CT QA.
An empty split with missing_image means that the original CTs are unavailable.

`ribmapx.detection.audit.run_cxr_audit` supplies feasibility_report.json and
feasibility_summary.md. The verdict applies to CXR data readiness only.
Use --annotations-train, --image-labels-train, --annotations-test and
--image-labels-test for the four CSVs. Omit --allow-missing for mandatory inputs.
Use --images-dir and --vindr-ribcxr-images for image comparison. Review suspected
matches manually. Perceptual matching cannot prove patient independence.
Candidate split membership and IoU clusters are provisional. Keep seed 42 and
use identical real splits for both experiments after approval.

## 4. Local staging and provenance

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

## 5. Historical Audit Milestones & Limits

> **Historical Log Note:** The milestones below document the incremental audit trail (`187 → 199 → 216 → 223` tests; provisional simulation digests `2bfe9a5c...` and `e6d1be0c...`). For active downstream work, always use the locked v1 bundle (`a823cbf0...`) in Section 0 and Section 6.

Official CSVs cover 420 training and 80 validation cases. There are 480 positives,
20 background-only cases and 4,422 instances including 2,575 of unknown type.
The QA-valid PA join covers all 480 positives and 9 background-only cases.
The remaining 11 background-only cases have no QA-valid PA view.
DRR linkage uses manifest metadata. Check original volume hashes before projection.

The local run under `outputs/frac01_review` inventoried 660 cases. All 500 released
fracture masks matched the per-case CSV instance IDs and the corresponding
RibSeg shape and effective affine after LPS normalization (1e-3 mm tolerance).
The 160 test cases lack public fracture labels. All 660 cases lack the original
CT image here, so the exported CT split has zero eligible cases. CXR readiness
is BLOCKED. The initial CT run did not include CXR files.

On Windows with PYTHONUTF8=1 and OMP_NUM_THREADS=2, `python -m pytest -q tests`
passed all 187 tests including 23 FRAC-01 cases. Without UTF-8 mode, 18 existing
S1 tests failed reading YAML with the Windows default encoding. Both
`ruff check src scripts tests` and `ruff format --check src scripts tests` passed.

### VinDr-CXR CSV review

Source [Kaggle annotation mirror](https://www.kaggle.com/datasets/tuktuai/vindr-physionet-annotations).
ZIP SHA-256 `14e2a74bd9de4b7b9eb026d30d9d7ac13432348bca94f7f8a5c0f7a5f16572c0`.
The local audit report records individual file hashes. Comparison with the
credentialed PhysioNet release remains open. Keep raw files and IDs off Git.

```sh
d=data/vindr-cxr/annotations
python scripts/inspect_fracture.py --annotations-train "$d/annotations_train.csv" --image-labels-train "$d/image_labels_train.csv" --annotations-test "$d/annotations_test.csv" --image-labels-test "$d/image_labels_test.csv" --quarantine-invalid-boxes --output-dir outputs/vindr_review
```

| Official partition | Images | Images with a rib fracture box | Raw boxes | Unanimous or consensus No finding |
|---|---:|---:|---:|---:|
| Train | 15,000 | 90 | 300 | 10,478 |
| Test | 3,000 | 11 | 17 | 2,051 |

All 150 positive training image-reader pairs agree between the two files. Among
90 positive images, 49 have one positive reader, 22 have two and 19 have three.
One positive image also has a No finding vote. Keep this case flagged for review.
Twenty-four boxes in other classes have negative coordinates on 17 training
images. Quarantine those images without editing source coordinates.

| Train IoU | Candidate clusters | Supported by multiple readers | Images with such support | Clusters linked only transitively |
|---|---:|---:|---:|---:|
| 0.3 | 191 | 77 | 39 | 1 |
| 0.5 | 199 | 71 | 38 | 6 |

Connected components can link boxes through an intermediate reader even when
the two outer boxes fall below the threshold. Review these chains before using
the counts as lesion targets. Neither threshold establishes clinical ground truth.
With only 11 positive official test images, a single case changes image-level
sensitivity by about 9 percentage points. Treat performance estimates as exploratory.

After excluding 127 ambiguous negative candidates and the 17 images above, the
official training pool contains 90 positive candidates, 10,478 unanimous No finding
images and 4,288 images with other findings. The last group needs review before
use as hard negatives. The seed-42 simulation assigns 10,399 / 2,229 / 2,228
images to internal train / validation / test, with 63 / 14 / 13 positive images.
Only 31 / 8 / 2 of those positives have at least two positive votes. This imbalance
supports stratifying by agreement before freezing a research split.
The official 3,000-image test set stays separate. There were zero shared image IDs
between internal partitions or with official test. Patient and S0 overlap remain open.

An independent implementation reproduced the candidate membership digest
`2bfe9a5cc1009232f74d58230561a2c012805ee956466ff590ec77fd42b6caea` after
applying the same exclusions. Local review artifacts in `outputs/vindr_review/`
include `candidate_splits.json` and `reader_review.json` with CSV row references.
The earlier CSV audit passed 26 tests across both fracture test modules.
For an authoritative crosswalk, map each CXR ID to a known S0 ID or list of
known IDs. Use an empty list only for a verified non-match. Null, blank or
unknown targets do not establish coverage. Consensus boxes without reader IDs
stay separate. A fracture vote without a box cannot qualify as a negative.

### Kaggle archive review

All three archive directories contain 15,000 train and 3,000 test PNG names
matching the four CSVs exactly, without duplicates within the image folders.
The initial comparison used ZIP directories and CSVs. The 384 archive with
annotations was subsequently downloaded and decoded as described below.

- [vindr-cxr-physionet](https://www.kaggle.com/datasets/tuktuai/vindr-cxr-physionet)
  declares **224 × 224** in both resize factor tables. Restrict indexing to
  `train_data/train/` and `test_data/test/` because the archive includes unrelated files.
- [vindr-physionet-384](https://www.kaggle.com/datasets/tuktuai/vindr-physionet-384)
  includes the original-coordinate CSVs. All four CRC32 values match the local
  CSVs, as do the corresponding entries in the 224 archive. All 317 raw fracture
  boxes exceed a 384-pixel canvas on at least one axis.
- [vindr-physionet-384-with-annotations](https://www.kaggle.com/datasets/tuktuai/vindr-physionet-384-with-annotations)
  supplies resized CSVs. For all 300 training and 17 test fracture boxes,
  scaling each axis by 384 divided by its original dimension reproduced the
  supplied coordinates to within 1e-9 pixels. All fracture boxes were in bounds.

Kaggle metadata alone does not establish redistribution rights. Check the
[source agreement](https://physionet.org/content/vindr-cxr/view-license/1.0.0/)
before use. Keep restricted data off shared storage.

### Pixel review of the Kaggle 384 archive with annotations

Local ZIP SHA-256 `c2b6dc619588d67efef106ba96532b8e74e51a8b73e2d32060138f9b359dca3e`.
All 18,002 entries passed CRC checks. The 18,000 PNGs matched the CSV roster
and decoded at 384 × 384. Keep original CSVs in `data/vindr-cxr/annotations/`.
Stage the two archive bbox CSVs as `outputs/vindr_review/{train,test}_384.csv`
and the two original-dimension tables as `{train,test}_factors.csv` there.
Run the CSV audit above first, then run from the repository root.

```sh
python scripts/frac01/qa_k384.py --images-zip data/vindr-cxr/k384.zip --all-positives
python scripts/frac01/overlap_qa.py --source data/vindr-cxr/k384.zip
python scripts/frac01/reconcile.py
```

Use `outputs/k384_review/review_split.json` as the input to the v1 freezer instead of the earlier
CSV-only simulation. Both are provisional. The image check normalizes square
and portrait inputs, compares luminance and detail in both polarities and
keeps ranked candidates for review. Of 245 S0 queries, 191 had high similarity,
25 were possible matches and 29 were weak. A separate central high-pass
correlation screen at 0.80 supported 214 of the 216 flagged pairs, including
43 S0 holdout queries. Two positive training images matched S0 train or validation.
Flagged matches are evidence of possible image reuse, not patient identity.

The conservative exclusion list covers 213 official train images and flags
4 official test images for review (3 rank-1 matches plus 1 ambiguous rank-2
match where `possible_overlap_review` had `best_minus_runner_up = 0.004904 < 0.02`).
Leave the official test intact. Withhold claims of independence for end-to-end
evaluation until resolved. SHA-256 also confirmed one train/test duplicate pair
and one within-train pair. Quarantine the three training copies, the original 17
images with coordinate errors and one image with a collapsed Other lesion box
after resizing. Exclusions overlap. Note that `29/245` S0 queries remained
`weak_ranked_candidate` and `6/49` S0 holdout queries were not confirmed by the
`0.80` central high-pass screen; absence of a strong candidate does not prove
non-overlap.

| Internal partition | Total | Positive candidates | Unanimous No finding | Other findings |
|---|---:|---:|---:|---:|
| Train | 10,248 | 62 | 7,327 | 2,859 |
| Validation | 2,196 | 13 | 1,570 | 613 |
| Internal test | 2,196 | 13 | 1,570 | 613 |

Seed 42 membership digest `e6d1be0c3e187e425e1a6b3ee8f4de03e3fff6d94a7bfc47cdd085c083aff9f5`.
The image QA milestone passed 199 tests with UTF-8 mode and OMP_NUM_THREADS=2.

## 6. FRAC-01 v1 Technical Handoff — 2026-12-16 (QC Remediated)

**Use `outputs/frac01_v1/split.json` for the frozen image roster.** The two
earlier simulations in Section 5 are historical. The v1 freeze retained every
eligible ID and the negative memberships, then stratified positives by reader
count. Membership `partitions_sha256` is
`a823cbf0ab8969947957e88a22b9dae1a977018fd32b81318e27c096badc7af8`. Intermediate
JSON inputs (`review_split.json`, `reader_review.json`) are pinned by canonical
JSON SHA-256 for Windows/Linux/HPC parity, while raw source CSVs remain pinned
by exact raw-byte SHA-256. The immutable writer verifies existing bytes and
refuses replacement on drift.

| Partition | Images | Positive | One / two / three readers | Total IoU≥0.5 components | `positive_consensus` images | Supported consensus components | `positive_needs_review` | `positive_single_reader_only` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 10,248 | 62 | 35 / 14 / 13 | 134 | 24 | 42 | 1 | 37 |
| Validation | 2,196 | 13 | 7 / 3 / 3 | 23 | 6 | 10 | 0 | 7 |
| Internal test | 2,196 | 13 | 7 / 3 / 3 | 30 | 6 | 11 | 0 | 7 |
| **Total** | **14,640** | **88** | **49 / 20 / 19** | **187** | **36** | **63** | **1** | **51** |

`labels.json` covers all 18,000 images, including exclusions, using the shared
distinct-reader clustering function `connected_components_distinct_readers` in
`src/ribmapx/detection/audit.py` (stored under `iou_components`). Join on image
ID using `split.json` as the inclusion list. Every component exposes
`is_protocol_supported`, and `support_type == "consensus"` /
`label_group == "positive_consensus"` strictly enforce all four protocol rules
(`distinct_reader_count >= 2`, `not is_transitive`, `not has_repeated_reader`,
`not no_finding_disagreement`). Images with malformed rows always receive
`label_group == "malformed_excluded"` regardless of valid boxes. In
`validation.json`, 72 positive images have at least one component needing review
(including images with a mixture of supported and uncertain boxes). Keep
uncertain regions out of negative supervision. The 3,000 official test images
stay separate. Patient independence remains unverified.

The original CT ZIPs support HTTP Range. The committed cross-platform helper
`scripts/frac01/fetch_ct_headers.py` reads ZIP central-directory tails and
member prefixes from the official Zenodo URLs (`RIBFRAC_ZENODO_RECORDS`) and
decompresses only the first 352 NIfTI-1 bytes to
`outputs/ct_headers/RibFracN-image.nii.gz.header`. The header comparison
(`scripts/frac01/verify_ct_headers.py`) covers 500/500 released CTs: LPS
dimensions matched both masks with maximum affine difference `0.0 mm`. Across
the 500 released CTs, `490` pass S1 RibSeg QA (`10` RibFrac val cases are
marked `s1_split="excluded"` / `ribseg_qa_status="excluded"`), and `489` have a
QA-valid PA view (`395` S1 train / `94` S1 val; `58` S1 train / `11` S1 val
within RibFrac val; `RibFrac439` excluded at DRR QA). The 160 unreleased test
labels remain unavailable. These checks cover geometry only, without full CT
voxel or render-source hash validation. The earlier empty local-volume split
remains correct for machines without full CT payloads, while `annotation_status`
now accurately distinguishes valid `positive` (480) / `negative` (20) masks from
missing CT images.

After the prior staging and QA commands, run from the repository root:

```sh
python scripts/inspect_fracture.py --ct-root data/frac01 --quarantine-invalid-boxes --allow-missing --output-dir outputs/frac01_review
python scripts/frac01/reader_review.py
python scripts/frac01/reconcile.py
python scripts/frac01/freeze_split.py
python scripts/frac01/prepare_labels.py
python scripts/frac01/fetch_ct_headers.py
python scripts/frac01/verify_ct_headers.py
python scripts/frac01/validate_bundle.py
```

The final full suite passed **223 tests** (`python -m pytest -q tests` with
`PYTHONUTF8=1` and `OMP_NUM_THREADS=2`), alongside `ruff check --isolated` and
`ruff format --isolated --check`. The bundle validator checks the pinned
membership, reader strata, label policy consistency (`is_protocol_supported`,
`support_type`, `label_group`), official test separation, and CT/S1 totals. It
writes a local review queue and file hashes. This is a technical handoff for
group review. See the [protocol appendix](RibMap-X_experiment_protocol.md) for
F0/F1 decisions. No training, clinical adjudication or team sign-off is implied.

### Before releasing experiments

- Stage original CTs, repeat the audit and inspect aligned positive and negative overlays.
- Verify mirror provenance and permitted use against the authorized
  [VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) release. Confirm
  flagged matches and investigate unresolved S0 cases using original images or a crosswalk.
- Review reader disagreements, unique positives and negatives, candidate overlap
  and statistical feasibility before freezing splits. Seek expert verification
  for uncertain BBoxes and rib numbering. Keep F0 and F1 blocked until review.
