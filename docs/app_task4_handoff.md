# APP Task 4 · System testing, deployment and release handoff

| Field | Value |
|---|---|
| Task and status | APP-04 · READY_FOR_HANDOFF · [PR #23](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/pull/23) |
| Date and author | 2026-12-26 UTC+7 · RibMap-X APP team with Codex |
| Protocol | [v1.1](RibMap-X_experiment_protocol.md) and FRAC-XRAYDAR-v1 |
| Branch and tested runtime | `feat/app-04-deployment-release` · `9332497a6b0cfa783e1a5de103bbaeffee981b1a` · initial PR commit `034309b6223052177116637e8eb0f425c4b9afc1` |
| Upstream | [Registry](HANDOFF_INDEX.md), [file map](filepath.md), [real CXR](task1_handoff.md), [CT](s1_task1_handoff.md), [DRR](s1_task2_handoff.md), [S1](s1_task3_handoff.md), [evaluation](eval_ablation_handoff.md), [FRAC-01](frac_task1_handoff.md), [02](frac_task2_handoff.md), [03](frac_task3_handoff.md), [04](frac_task4_handoff.md), [pipeline](pipeline_handoff.md), [viewer](viewer_handoff.md), [APP-01](app_task1_handoff.md), [APP-02](app_task2_handoff.md) |
| Consumers | PR reviewer, release operator, APP-03 evaluation and SE374 demo team |

## 1. Scope and outcome

The candidate can run from a verified bundle with a prepared runtime and no Hub credentials. It supports the default and alternate model pairs. A failed all-branch analysis cannot become a successful empty result or enter a timing sample. [System tests](APP04_SYSTEM_TEST_REPORT.md) cover all eleven deployment tasks.

- **P0** · Build in a sibling stage. Check the old deployment before replacing it. Reject unsafe paths, foreign files and archive collisions. Restore the previous bundle on publication failure.
- **P1** · Verify exact payload membership, per-file size and SHA-256, source model identity and the CC0 sample. Share setup and viewer selection. Probe CPU/CUDA and NMS. Separate partial, disabled, empty and failed inference. Keep failed responses out of the sample cache and benchmarks.
- **P2 and evidence** · Align DICOM view checks. Export candidate evidence on the native grid. Test geometry, print status and cross-film isolation. Add launcher and container CI jobs, a verified ZIP, demonstration instructions and corrected model-card sources.

No new training, test-set runs, clinical claims, Hub writes, repository visibility changes, public release or tag. APP-03 scientific validation and any review of historical scoring code remain separate.

## 2. Locked decisions

- Seed 42, fixed image splits, no reuse of the 49 VinDr or 188 X-Raydar test images. S0 and S1 have independent starts. S1 fine-tunes from Stage A. The loss remains `0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss`.
- U-Net++ EfficientNet-B0, 20 independent sigmoid channels in order R1–R10 then L1–L10, mask threshold 0.50. Detector input 2048². Preserve overlapping ribs and abstention. No threshold or matching changes.
- The app defaults to S1 and F1-PROJECTED at 0.50 when no model is bundled or selected. `val_fp_0.5` means a validation FP/image budget. Its locked detector thresholds are about 0.40163 for F0 and 0.20162 for F1. [Locked config](../configs/association/xraydar_val_locked_v1.json) SHA-256 `8d7694adbcf66ec1b39b618370320ecbc110669af6b8aaed0f639812d070f433`.
- No image, weight, archive, cache, export or secret belongs in Git. Do not share a draft containing notes, identifying pixels or case metadata.

## 3. Files and contracts

| Component | Contract |
|---|---|
| [Bundle](../src/ribmapx/app/bundle.py) and [builder](../scripts/build_release_bundle.py) | `build_release_bundle(output_dir, *, include_seg_dir, include_det_dir, include_sample, archive, overwrite, ...)` returns count, payload bytes, verification and optional archive SHA. `verify_bundle_cleanliness(path, allow_models=False, allow_sample=False)` checks a closed inventory. `deployment_manifest(home)` checks a release on startup. |
| [Launchers](../scripts/runtime_env.py), [pins](../runtime_versions.json), [setup](../src/ribmapx/app/deploy.py), [viewer](../src/ribmapx/app/cli.py) | `inspect_environment(expected_backend=None)`, `prepare_artifacts(...)`, `startup_models(...)`. The setup report records `verification` as `registry` or `local_metadata`. Explicit research directories allow local verification. Automatic official bundles require registered digests. |
| [Pipeline](../src/ribmapx/pipeline/inference.py), [adapter](../src/ribmapx/app/inference.py), [server](../src/ribmapx/app/server.py) | `RibMapXPipeline.run_inference(image_hw, image_id=..., return_association_probs=True)` accepts float32 grayscale [H,W]. The segmentation input is [1,3,512,512]. If available, `rib_probs` exposes the native [20,H,W] probabilities used for matching. The adapter requests these only for candidate evidence. |
| [Image reader](../src/ribmapx/app/imaging.py) and [workstation](../src/ribmapx/app/static/) | `POST /api/analyze` accepts an octet stream. JSON carries `masks` as 20 unpadded binary PNGs with `restore.x/y`, `association_masks_native` as rib → base64 native PNG, native xyxy boxes, scores, thresholds, branch state and filtered error codes. A successful branch remains usable on HTTP 200. Total failure returns 500 or 503. |
| [Timing](../scripts/benchmark_runtime.py) and [CI](../.github/workflows/ci.yml) | Direct and ASGI samples must satisfy the profile. Invalid cases abort. CI delivers only a code ZIP and checksum after the required jobs. |

```python
from pathlib import Path
from ribmapx.app.bundle import verify_bundle_cleanliness
from ribmapx.app.deploy import prepare_artifacts

assert verify_bundle_cleanliness(Path("ribmapx"))["clean"]  # code-only extraction
report = prepare_artifacts(device="cpu", offline=True, no_seg=True, no_det=True)
assert report["locked_val_selected_on"] == "xraydar_val_only"
```

## 4. Off-Git artifacts and staging

| Model ID | Hugging Face Repo & Revision | File | SHA-256 | Visibility |
|---|---|---|---|---|
| `SEG-S1` *(default)* | `ribmap-x-team/rib-seg-drr-ft @ 28a3dd4c6cb47fb5022f6031c2227f8e145c3029` | `model.safetensors` | `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660` | Private |
| `SEG-S0` | `ribmap-x-team/rib-seg-no-drr @ 7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` | `best.pt` | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Private |
| `F1-PROJECTED` *(app default)* | `ribmap-x-team/rib-frac-det-f1-projected @ 7e85030abf6555418ede050cd6d0e0616dfa74f2` | `model.safetensors` | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | Public *(review)* |
| `F0` | `ribmap-x-team/rib-frac-det-f0 @ 46e75daf519bb6fa961cedcd99d2c1aac9d176a9` | `model.safetensors` | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | Public *(review)* |
| `SEG-S0` local export | Separate weight-only conversion | `model.safetensors` | `5f05087eb3d3a17b8ff9cc0deef1973ef2f2b678cd5ef7a79a9c4d3a7acf2cf9` | Restricted |
| CC0 Sample CXR | `data/viewer/chest-pa.png` | `chest-pa.png` | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` | CC0 |

Hub URLs use `https://huggingface.co/<repo>` with the revisions above. The local S0 export is listed separately in [the registry](HANDOFF_INDEX.md). No new Drive ID or shared weight package was created. Use a team-approved read token for private downloads. The sample source and conditions are in [the viewer guide](viewer.md).

```powershell
.\scripts\run_app.ps1 -Device cpu -PrepareOnly -SegModel SEG-S1 -DetModel F1-PROJECTED
.\scripts\run_app.ps1 -Device cpu -Offline -OpenBrowser
```

For a disconnected first install, bring the complete private bundle plus an OS-matched wheelhouse and follow [deployment instructions](DEPLOYMENT_GUIDE.md). Keep the extraction pristine and build wheels from a copy. Only an explicitly selected directory containing `config.json`, `experiment.json` and `model.safetensors` can supply a bundled model. Keep the caller's environment, reports and generated files outside the release.

## 5. Verification and limits

- The local full suite passed **473 tests in 196.41 s** with two NumPy array-copy deprecation warnings in DRR test fixtures. Ruff lint and format passed (119 files), as did compileall, uv offline lock check (66 packages), PowerShell parsing, Bash syntax, four local model cards and the tracked-file audit. Commands and the acceptance matrix are in the [system report](APP04_SYSTEM_TEST_REPORT.md).
- Three synthetic browser scripts passed. Three live configurations passed on Windows with CUDA and a blank Hub cache. CPU wheel setup worked from a different directory with no models, S1/F1 and S0/F0. Linux Docker ran as UID 10001 with networking disabled, using the read-only S1/F1 directory. See [timings and memory](app04_release_checks.json) and [historical benchmark](APP04_BENCHMARK_REPORT.md).
- One temporary ZIP from `9332497` had 62 payload files, 518,209 uncompressed payload bytes and 213,625 ZIP bytes. SHA-256 `8d175476d9284aacdda1ac0410e31474f66ad36969d9d595deb77b773714372e`. Verified after extraction. This local measurement is specific to that build. Use the CI checksum for the CI artifact.
- S1/F1 at 0.50 missed all 23 historical X-Raydar test boxes. The single F1 match at the validation threshold was unassigned. Real-image rib-ID accuracy remains unknown. The CC0 L5 example is an unconfirmed prediction. Historical HD95/ASSD units need original evaluation artifacts. Single-seed bootstrap results describe sampling variation only.
- No hospital PACS, external reader usability, alternate CUDA series or clinical validation. A manifest protects integrity relative to the supplied list. Establish the publisher and checksum externally before executing a downloaded package.

## 6. Next checks

- [ ] Match the PR head to the [Actions run](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/pull/23/checks), verify its ZIP checksum and rehearse [the demo](DEMO_RUNBOOK.md) on the target machine with networking disabled.
- [ ] Confirm model redistribution rights and review the [local SEG card corrections](HF_GOVERNANCE_AND_MODEL_CARDS.md) separately before any publication.
- [ ] For APP-03 recover the archived evaluation JSON by its recorded digest. Resolve units, missing-label denominators and paired-input validation on development fixtures. Keep both test sets closed.
- [ ] Record usability observations on approved inputs and retain the limitations in the final SE374 presentation. Update this registry on the next release.

## 7. Release UX update (demo removal & multi-image batch queue)

- Removed all demo/sample UI and routes from the release workstation: deleted `src/ribmapx/app/static/motion.js`, removed `/api/sample` & `_ILLUSTRATION_BOXES` from `server.py` / `inference.py` (`sample=True` now raises `ValueError`; `/api/status` always returns `"sample": False`), removed automatic `--fetch-sample` in `scripts/runtime_env.py`, and replaced `"motion.js"` with `"queue.js"` in `bundle.py`.
- Added clean release empty state (hiding study rails/toolbar until a radiograph is opened, showing live runtime readiness chips for version, segmentation, detector, device, and local-RAM processing).
- Added `src/ribmapx/app/static/queue.js` and full multi-image batch UX in `app.js`/`index.html`/`workbench.css`/`library.js`/`layers.js`: multi-file & folder (`webkitdirectory`) upload, recursive folder drag-drop, flexible left/bottom dock (`Dọc`/`Ngang`), sequential batch analysis with stop & priority jump, LRU cache (`12` decoded studies, never evicting active/dirty), per-film edits/draft/layer/view persistence, filter & search, client-side filename privacy toggle, one-click prior comparison from batch cards, and de-identified batch JSON/CSV export (`film-01`, `film-02`, ... with zero local filenames).
- Updated unit and browser E2E tests (`test_viewer.py`, `test_app04_system_resilience.py`, `check_associations.py`, `check_viewer.py`, `check_release_e2e.py`) and docs (`docs/viewer.md`, `docs/DEMO_RUNBOOK.md`).
