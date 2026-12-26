# RibMap-X v1.0.0 · release candidate

APP-04 packages a single-user research viewer for Windows and Linux. No tag, public release, training data or model weights are delivered by this PR. For installation see [the deployment guide](DEPLOYMENT_GUIDE.md). For the local walkthrough see [the demo runbook](DEMO_RUNBOOK.md).

## Changes since the first PR revision

- The builder stages and validates a new tree before swapping a verified previous deployment. It rejects unsafe output paths, unrecognized contents, links, stale archives and files outside the manifest. New archives preserve the entire destination name.
- Setup and the viewer use the same profile selection. The release can carry a verified S1/F1 or S0/F0 pair and the pinned CC0 sample. An offline first install takes a local wheelhouse. Launchers separate CPU and CUDA environments, pin Torch and TorchVision and probe the requested backend on every run.
- The image reader rejects unsupported DICOM views on both analysis paths. A working branch remains available if its partner fails. Complete failures return HTTP 500 or 503. The viewer keeps the preceding study and shows an error. Deliberately disabled models still allow viewing.
- Exported JSON preserves model provenance, inference state, thresholds, source and review decisions. A selected candidate rib also offers the native binary mask used for association. Display masks retain their original interpolation convention. Review text and burned-in image labels before sharing.
- Benchmark runs stop on missing branches or malformed measurements. The system tests cover exported pixels, box coordinates, print content, environment switches, failed staging and recovery. CI tests launchers on Windows and Ubuntu, the wheel in an isolated environment, the browser and the non-root container. Its last job delivers an extracted-and-verified code-only ZIP and SHA-256 to the workflow run for seven days. Public release remains a separate decision.

## Pinned Model Artifacts (SHA-256 Verified)

| Model ID | Hugging Face Repo & Revision | File | SHA-256 | Visibility |
|---|---|---|---|---|
| `SEG-S1` *(default)* | `ribmap-x-team/rib-seg-drr-ft @ 28a3dd4c6cb47fb5022f6031c2227f8e145c3029` | `model.safetensors` | `40a204175555ebb1f0cedbf47722c936c63d43b63f83c13c816c910a96ba3660` | Private |
| `SEG-S0` | `ribmap-x-team/rib-seg-no-drr @ 7f1ae11a2f54e14c52eb5da8765a95bc916a16e6` | `best.pt` | `5194474bae21cb75775ad7980c8291fe11edbf6f9c6f86328063410527712eb6` | Private |
| `F1-PROJECTED` *(app default)* | `ribmap-x-team/rib-frac-det-f1-projected @ 7e85030abf6555418ede050cd6d0e0616dfa74f2` | `model.safetensors` | `ded4bf9d446efca0fe33c680a5d81d0f1e32bb2e4271f51fcf938e70ab728f52` | Public *(review)* |
| `F0` | `ribmap-x-team/rib-frac-det-f0 @ 46e75daf519bb6fa961cedcd99d2c1aac9d176a9` | `model.safetensors` | `2986375d9424b4d662a2eed8dc66e3c32bdbb6c9b92c7dee1b3627d1d40328ca` | Public *(review)* |
| `SEG-S0` local export | Separate weight-only conversion | `model.safetensors` | `5f05087eb3d3a17b8ff9cc0deef1973ef2f2b678cd5ef7a79a9c4d3a7acf2cf9` | Restricted |
| CC0 Sample CXR | `data/viewer/chest-pa.png` | `chest-pa.png` | `a43431b089a6dfab031c10eceef6c821e4f326913bf9015f73f4a1f0446d2be1` | CC0 |

---

## Known Limitations & Pending Human Decisions

- **Research-only scope:** Single-user local workstation (no auth/RBAC/audit trail/PACS write-back). Not clinically validated.
- **Fracture detector accuracy:** Very low exploratory AP/FROC on X-Raydar test (`n = 23` boxes, Job `482608`); never interpret zero detections as fracture exclusion.
- **Single locked seed (`42`):** Protocol v1.1 ablation does not measure multi-seed training variance.
- **`SEG-S0` format:** Still stored on HF as training checkpoint `best.pt` (`weights_only=False` after mandatory SHA-256 + metadata verification).
- The four earlier Hub card PRs were merged. Git contains further SEG provenance corrections for review. No Hub settings or files were changed in this revision. Confirm permissions before distributing any weights, including publicly visible ones.
- At 0.50 both detectors missed 23/23 X-Raydar test boxes. At its validation-locked threshold F1 matched one box but abstained on the rib ID. The CC0 L5 example is a prediction without reference confirmation.
- Historical HD95 and ASSD units remain unresolved. Report paired ΔDice with its confidence interval. The observed bootstrap tail count alone cannot substantiate a calibrated significance claim.
