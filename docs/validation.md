# Local verification evidence

These checks were executed on the supplied code and bundled images. They are not independent published-paper reproduction or a full calibrated benchmark.

| Check | Result |
|---|---|
| Upstream margin optimization | 5/5 tests passed (39/40 SLSQP reference solves) |
| Conic projection and A2/source registry | 3/3 tests passed; 20 independent conic QP comparisons |
| Fourier, integer realization, gain invariance | 7/7 passed |
| Release prerequisite and registry | 2/2 passed |
| Literature adapter interface and equations | 6/6 passed |
| Selected baseline equation and registry checks | 4/4 passed |
| Single-operation execution | 60/60 |
| Ordered-workflow execution | 24/24; input/output hash continuity checked |
| Final eight-method local smoke | 64/64 cases completed; clean, three individual operations and four real local workflows |
| Integrated runner | 80/80 completed; two payloads, five conditions, one host, all eight methods (before final entropy default-parameter alignment) |

The final smoke uses one bundled evaluation host (pepper), one balanced 4096-bit payload, three separate bundled development hosts to fit proposal normalization units, default baseline parameters and a fixed proposal period. It is deliberately not a distortion-matched or tuned ranking.

| Method | Clean PSNR (dB) | Clean BER |
|---|---:|---:|
| proposal | 50.2808 | 0.000000 |
| dc_dm | 45.8398 | 0.000732 |
| hess_nha2023 | 50.5440 | 0.000000 |
| camd_qim2024 | 49.9830 | 0.001709 |
| hahn_dm2026 | 49.0118 | 0.000000 |
| entropy_lqim2018 | 59.9046 | 0.013428 |
| interblock_dct2023 | 41.7277 | 0.000000 |
| hamidi_dft_dct2018 | 34.2295 | 0.012451 |

The conic method passed the hard RGB budget and exact clean recovery on the smoke host. Several baselines have nonzero clean BER; these are flagged for additional reproduction review, not interpreted as evidence against their published algorithms. The entropy comparator uses source-default companding parameters and explicit selected-block metadata. The full benchmark, independent native-paper reproductions, all-metric superiority, and literature-wide novelty are not established. Review the raw records under `validation/local/`. The proposal’s source theorem and measured smoke outcomes are separate from the paper-reproduction status.

## Reviewer-focused extension checks

- Three new unit tests passed: prescribed guards, exact confidence bounds and evidence-map handling of missing outputs. The synthetic score vectors in the statistical unit test verify arithmetic only, not watermark detection performance.
- Local integration uses the actual bundled images, three development hosts, one evaluation host, two payloads, and clean/JPEG70/R02 conditions. It uses only one proposal-period candidate (14) plus the direct-control candidate periods 8, 10 and 12; it is not the expanded parameter search.
- Main cases: 12/12 completed. Dedicated low-FPR negative extraction: 6/6 completed on two local negative hosts; this tiny run cannot establish a low false-positive rate.
- Ablation cases: 24/36 completed; 12 failed (point-coset and fixed guarded-QIM controls for both payloads). The development-selected control periods were 10 and 14. Both controls explicitly reported hard-budget infeasibility on the evaluation host. No failed case is treated as a successful zero-error result.
- The single-attack-only configuration selected the same period as the main method in the one-period integration check; the full runner detects and reports identical configurations instead of duplicating them.
- Prior smoke logs above refer to the preserved core implementation before these reviewer-track additions. The full 43,520-case benchmark and 4,900-negative study have not been run locally.

See `validation/reviewer_tests.log` and `validation/reviewer_integration.log`; the integration script is `validation/check_reviewer_tracks.py`.

## Consolidated release checks

- Seven source PDF SHA-256 hashes were independently rechecked against the original supplied literature ZIP; all matched the one-paper-per-method registry (`validation/source_hash_check.json`).
- The direct-control development grid was extended to periods 4 and 6 as well as the existing candidates. The development-only search still selected periods 10 and 14 on the small local integration, and both controls remained infeasible on the held-out house host. They are not silently relaxed or removed. The full split may select other periods; the issue must be examined in the full experiment.
- The repeated local integration completed 12/12 main cases, 6/6 dedicated negative extraction cases, and 24/36 ablation cases; 12 terminal failures were recorded. See `validation/final_reviewer_integration.log`.
- Two new audit tests passed. The post-run audit checks planned versus terminal cases, dataset disjointness, source coverage and actual low-FPR confidence bounds. It deliberately fails the native-reproduction check until genuine independent reproduction evidence is available. This is not a publication certification.
- The proposal itself is unchanged from the tested joint conic method. No untested performance improvement is claimed.

- Final targeted tests: 2/2 release-audit checks, 3/3 reviewer-evidence checks and 3/3 conic/registry tests passed. The broad attack-suite regression was started separately; no complete-suite pass is asserted.
