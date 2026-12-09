# Final cumulative two-watermark revision

Base: `signal-proessing-watermarking--main(10).zip`, archive comment `7c30130cd21a04587de051404c77555426d884cda5f9f1ffb98b7da5229b92eb`. SHA-256: `fd154932b8df1407eed05cc20600607479379704e245b9dc63db264b906c6765`. This archive is byte-for-byte identical to the previous `(1)(1).zip` and contains none of the cumulative patch changes. Extract this ZIP into the repository root, replacing existing files. This code-only package includes all cumulative source changes, tests, documentation and the required pilot profile. Historical raw validation outputs are omitted; they remain in the earlier `PSSP_final_two_watermark_code_patch.zip`. Use a fresh output directory. No previous patch is required. The underlying proposal and baseline source code are unchanged from that prior patch.

## Run

```bash
python -m pip install -e .
python -m playwright install chromium
PSSP_GATE_POLICY=strict python scripts/run_experiments.py --config configs/benchmark.json \
  --data-dir benchmark_data_final --output benchmark_results_final --export-zip
python scripts/audit_common_inputs.py benchmark_results_final/all_cases.csv --expected-pairs 64
```

The full pipeline downloads the official datasets automatically. The 11-hour cap is unchanged; full completion within it has not been demonstrated. Resume with the same code, data, output and configuration. Do not change the strict gates to obtain a completion badge. The separate historical regression script reconstructs the old payload assignment for historical purposes only; the final default protocol never uses random payloads.

## One proposal, two exact watermarks

The primary `proposal` is Mode-Homogeneous Channel-Consensus PSSP, using the orthogonal 16×16 local Fourier chart, same-frequency normalization, conditional conic projection, exact integer RGB synthesis and encoder-only channel consensus. The decoder is fixed and public. The original global profile, no-consensus, and ordered-channel candidate are research controls, not primary methods. Development calibration measures both original logos, and the ordered channel bank may be selected only if both BERs decrease, both NCs increase, mean PSNR/SSIM do not decline, and every development embedding passes the clean and distortion constraints. The main test data are never used to select the channel bank. The two-host pilot did not justify replacing the existing six-view bank with the eight-view bank. The original six-view bank is the default.

`data/watermark/Cc.logo.circle.png` and `data/watermark/wm.png` are the two existing repository watermark assets. The manuscript specifies two 64×64 binary patterns, but does not identify the filenames in its text. These are the only two assets in the supplied source repository; we treat them as the intended manuscript patterns. The same decoded 4096-bit arrays are used for every host/method and in calibration, ablation, security, detection and source-parameter studies. `payload_manifest` records original file and bit-packed SHA-256 hashes. Requesting four patterns is rejected. The revised pilot used exactly these two files.

Main plan: 32 hosts × 2 logos × 8 methods × (1 clean + 60 single + 24 operational) = 43,520 evaluations. Main robustness metrics are single/operational NC and BER. NCC, clean PSNR/SSIM, recovery and timing are also retained. Order-effect analysis is separate and does not add headline Diagnostic BER/NC. Source-parameter study uses 3 stratified test hosts in fast mode, 4,080 planned cases (3×2×8×85), separate from the calibrated primary ranking. All methods see identical inputs. Baseline validation has a separate non-ranked full-spectrum Hamidi check. Distortion-matched, ablation, unmarked and incorrect-message detection, empirical 1%/0.1% FPR, paired host bootstrap, mathematical validation and sequential runtime are retained.

## Verified pilot evidence

Historical evidence is in `validation/final_revision_evidence/` in the previous full patch, not included in this code-only archive. Two repository hosts (Airplane and Pepper), two logos, three research configurations, 60+24 attacks: 1,008 complete cases; 12/12 certified clean embeddings. Historical global control vs default unified consensus:

| Metric | Global control | Unified consensus |
|---|---:|---:|
| Single NC | 0.740213 | 0.761717 |
| Operational NC | 0.734598 | 0.746126 |
| Single BER | 0.283590 | 0.265564 |
| Operational BER | 0.290766 | 0.280451 |
| PSNR dB | 50.351418 | 50.374124 |
| SSIM | 0.996820 | 0.996163 |
| Clean BER | 0 | 0 |

The extra ordered views yielded single NC 0.761813, operational NC 0.745368, single BER 0.265500 and operational BER 0.281026. They do not dominate the default consensus. The consensus operational NC regresses on Airplane while improving on Pepper. These small, previously used hosts are screening evidence only; no claim of general superiority, statistical significance, or improvement over the submitted log-polar paper under its different protocol. Timings in the pilot are not sequential runtime benchmarks. All final clean outputs passed certification; the full benchmark was not run.

A real eight-method common-input source-default smoke test completed 48 cases (one host, two logos, three conditions), with exact host/payload fingerprint checks. A separate source check completed 16 baseline executions, including the full-spectrum Hamidi check. The source-based Nha sequential adaptation produced zero clean errors on both Airplane logos, with its fast decoder matching the scalar reference. The source-default Hamidi full-spectrum check had substantial clean errors; the main two-bit half-spectrum adapter is retained and honestly identified as an adaptation. Native source fidelity is unresolved; see `docs/baseline_fidelity_audit.md`.

The critical profile-copy bug was fixed: control and primary profiles now have independent metadata and array state. The previous contaminated pilot was discarded and is not included. The earlier historical smoke showing no consensus order effect may have been affected by this issue. The new tests check isolation and channel-bank cache identity. All source parameter, payload identity and selected regression tests are in the patch.

## Reviewer closure

`docs/reviewer_revision_plan.md` maps the actual reports. The experimental pipeline is materially strengthened, but original-author code/native numerical reproduction for all comparators, complete independent full-benchmark and low-FPR evidence, and manuscript rewrites are not completed. Do not set `paper_reproduction_verified` true merely to make the release audit pass. Do not use the historical manuscript's 0.2318 BER or the two-host pilot as a controlled head-to-head comparison: the protocols differ. The final manuscript must accurately describe the revised local spectral geometry, mode normalization, conditional projection, heuristic consensus, actual integer certificate and final measured results. Related work, reviewer-suggested citation verification, citation order, notation, motivation, discussion and conclusion are manuscript tasks. No edited manuscript is asserted in this code-only patch.

## Fresh verification against main(10)

25 selected tests passed and Python compilation passed. A separate broad pytest invocation exceeded its 22-second local limit without completing; it does not establish a full-suite pass. No new attack benchmark was run during this packaging revision.
