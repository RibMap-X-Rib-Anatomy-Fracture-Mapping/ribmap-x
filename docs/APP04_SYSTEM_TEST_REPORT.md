# APP-04 system test report · PR #23

**26 December 2026 · Release candidate for a local research workstation.** These checks cover software behavior. No training, fine-tuning, holdout inference, operating-point selection or clinical assessment took place. Inputs were generated fixtures and the pinned public CC0 chest image. Historical study results stay in the [ablation](eval_ablation_handoff.md) and [pipeline](pipeline_handoff.md) handoffs.

## Acceptance matrix

| ID | Input and expected behavior | Observation and evidence |
|---|---|---|
| 01 · Dependencies | Changing backend must select compatible Torch and TorchVision and execute NMS. | Passed on Windows CPU and RTX 5060 cu128. [Tests](../tests/test_app04_deployment.py) simulate a CPU → cu128 → CPU switch, repeated probes, failed setup, and incompatible NumPy. |
| 02 · Startup | Use the selected package without a token or a populated Hub cache. | Passed for both full bundles on Windows, from a different working directory. Preparation and the live viewer reported the intended profiles. Without a wheelhouse, an unprepared offline environment failed before installation. |
| 03 · Installation | A new environment should need no training modules. | Installed CPU dependencies offline from a matching Windows wheelhouse with uv cache disabled. Installed the package from a copy of the extracted ZIP into that environment. Ran setup against the untouched extraction and both model bundles. The upstream wheel download was online. A fresh Windows venv shares its host OS. |
| 04 · End to end | Upload should use real inference. Sample tour boxes must remain illustrative. Printing and exports must reflect the current film. | [Release browser check](../tests/browser/check_release_e2e.py) passed for S1/F1 default and S0/F0 locked. [Viewer](../tests/browser/check_viewer.py) passed for S1 alone including touch. [Workbench](../tests/browser/check_workbench.py) exercised synthetic DICOMweb, review and PDF. |
| 05 · Recovery | Distinguish disabled, failed, partial, valid empty and illustrative results. | [Fault injection](../tests/test_app04_system_resilience.py) and [browser checks](../tests/browser/check_associations.py) passed for invalid input, resource exhaustion, failed branches, a subsequent request and sample retry. An entirely failed analysis returns 500 or 503. The UI retains the previous film. |
| 06 · Geometry | Preserve native coordinates, per-rib pixels and overlaps after viewing changes. | Synthetic 360 × 240 with asymmetric corner markers and overlapping R6/R7 passed at browser pixel ratios 1 and 2. R6 PNG matched pixel for pixel. Manual rectangle endpoints were within 1 image pixel. L5 native PNG matched the JSON bytes and matcher intersection count. |
| 07 · Performance | Account only for successful calls and measure a case with and without proposals. | [Compact measurements](app04_release_checks.json) below include 56 successful direct/API pairs. An invalid required branch aborts a benchmark, including warmup and parity snapshots. |
| 08 · CI delivery | Check the actual code ZIP after all dependent jobs succeed. | Local ZIP extraction and non-root Docker succeeded. The [workflow](../.github/workflows/ci.yml) additionally tests Windows and Linux launchers, the wheel and browser. Inspect the [current checks](https://github.com/RibMap-X-Rib-Anatomy-Fracture-Mapping/ribmap-x/pull/23/checks) for remote results and artifact availability. Public tagging remains manual. |
| 09 · Model cards | Verify registry provenance and limit claims to supported evidence. | Four local cards passed validation. The local S0 export has a separate digest from the Hub checkpoint. See [governance](HF_GOVERNANCE_AND_MODEL_CARDS.md) for permissions and the pending Hub text review. |
| 10 · Privacy and packaging | Unexpected entries, unsafe replacement and changed bytes must block publication. | [Deployment tests](../tests/test_app04_deployment.py) include a foreign directory, Windows junction or Unix symlink, archive conflict, injected failure and rollback, static file, invalid inventory and digest. Browser tests check cross-film draft isolation. Operators still need to inspect notes and text in pixels. |
| 11 · Handoff | Another team member should be able to reproduce the checks and explain the limits. | [Setup](DEPLOYMENT_GUIDE.md), [demo](DEMO_RUNBOOK.md), [release notes](RELEASE_NOTES.md) and [handoff](app_task4_handoff.md) include commands, inputs and remaining decisions. The demonstration computer still needs its own rehearsal. |

## What the live checks establish

- S1 + F1-PROJECTED at 0.50 returned 20 masks and zero detections on the uploaded CC0 image. S0 + F0 with `val_fp_0.5` used the F0 validation threshold 0.4016313553 and returned one prediction associated with L5, score about 0.5665. The test allows 0.005 score tolerance and one pixel for the bounding box. There is no reference label confirming this prediction.
- The selected-rib binary export restores thresholded pixels with nearest-neighbor indices. The association export thresholds bilinearly restored probabilities on the native grid. Comparing the former with a matcher's intersection at an edge can yield a different count. The second export exposes the mask actually used for scoring.
- In a Linux container with networking disabled, UID 10001 loaded the full read-only S1/F1 bundle outside the installed package from `/tmp`. Both readiness flags were true. A loopback CC0 upload returned 200, both branch states `ok`, 20 masks, zero detections and registered digests. A separate no-model setup passed.
- One local code-only ZIP had 62 payload files plus a manifest. Both full bundles had 69 plus a manifest. A newly generated ZIP includes a fresh timestamp. Verify the actual download against its accompanying checksum.

## Measured latency

Windows, Python 3.12.0, four Torch threads. CPU used Torch 2.16.0+cpu and TorchVision 0.29.2+cpu. RTX 5060 used Torch 2.11.0+cu128 and TorchVision 0.26.0+cu128. Values are milliseconds, median / nearest-rank p95, after warm-up. Each row uses one input repeated n times. RSS and allocated VRAM are process peaks in MiB.

| Models and device | Input | n | Direct | ASGI TestClient | Peak RSS | VRAM |
|---|---|---:|---:|---:|---:|---:|
| S1/F1 CPU | Synthetic 512² | 3 | 12959 / 13266 | 12898 / 13006 | 2624 | — |
| S1/F1 CPU | CC0 1956 × 2412 | 3 | 12971 / 13479 | 13170 / 13303 | 2687 | — |
| S1/F1 CUDA | Synthetic 512² | 20 | 380 / 411 | 471 / 509 | 1752 | 2154 |
| S1/F1 CUDA | CC0 | 20 | 464 / 526 | 791 / 895 | 1829 | 2154 |
| S0/F0 CUDA | Synthetic 512² | 5 | 386 / 409 | 480 / 488 | 1711 | 2154 |
| S0/F0 CUDA | CC0 | 5 | 2102 / 2459 | 2765 / 3393 | 2460 | 2154 |

The S1 runs preceded the native candidate-mask export. Neither S1 input produced any candidates. S0 includes the new export. Mean active-rib CPU/GPU Dice for S1 on the CC0 sample was 0.99936. This is numerical agreement between environments. It does not measure segmentation accuracy. ASGI timing excludes a network socket and rendering. Separate live GPU checks recorded **2.15 s** for S1/F1 and **4.60 s** for S0/F0 from file selection to a visible canvas plus two animation frames. Each was one automated observation, including browser overhead on a shared desktop. The small samples, particularly n = 3 and 5 where p95 is the maximum, do not support a latency guarantee or a pure hardware comparison.

## Reproduce

Use [deployment steps](DEPLOYMENT_GUIDE.md) for the CPU and GPU environments. From the checkout set `PYTHONPATH=src` and use the project test environment with Playwright and Chrome or Chromium installed. Use the matching prepared model pair on port 8765, one live server at a time. The final three lines target S1/F1 default, S0/F0 locked and S1 alone respectively.

```bash
python -m pytest -q tests
python tests/browser/check_associations.py
python tests/browser/check_workbench.py
python tests/browser/check_release_e2e.py
python tests/browser/check_release_e2e.py --live --timeout 120000
python tests/browser/check_release_e2e.py --live --expect-ai --timeout 120000
python tests/browser/check_viewer.py --timeout 50000
```

For timings use separate runtime interpreters with the necessary pinned Hub cache and CC0 sample staged. Keep the JSON and especially the intermediate masks outside Git. Change the example output paths to a private, writable location.

```bash
"$CPU_PY" scripts/benchmark_runtime.py --profile s1_f1_default --device cpu --runs 3 --offline --cases compact --output ../cpu.json --save-masks-npz ../cpu-masks
"$GPU_PY" scripts/benchmark_runtime.py --profile s1_f1_default --device cuda --runs 20 --offline --cases compact --output ../gpu.json --save-masks-npz ../gpu-masks --compare-json ../cpu.json --compare-masks-dir ../cpu-masks
"$GPU_PY" scripts/benchmark_runtime.py --profile s0_f0_val_fp05 --device cuda --runs 5 --offline --cases compact --output ../s0.json
```

See also the [earlier isolated benchmark](APP04_BENCHMARK_REPORT.md) for the resolution sweep. No external hospital PACS, clinical workflow, independent readers, alternate CUDA versions, macOS or full hardware matrix were tested here.
