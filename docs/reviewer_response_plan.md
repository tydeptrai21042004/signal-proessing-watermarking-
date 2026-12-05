# Reviewer response evidence plan

Source: IMAGE-D-26-01925-reviews.pdf (two pages; Reviewer 1 dated 16 November 2026; Reviewer 2 dated 24 October 2026). This document maps requests to measurements, not a completed response letter. Run the expanded protocol and inspect coverage before inserting numbers.

| Comment | Evidence to examine | Remaining scientific or writing task |
|---|---|---|
| R1.1: distinguish safe-set projection from QIM and guard intervals | Direct same-carrier point-coset and guarded-QIM controls (development grid adds periods 4, 6, 8, 10 and 12 to accommodate their higher distortion), fixed/radial references, DC-DM paper comparator, matched distortion, KKT and conic theorem, margin vulnerability | Explain why fixed-interval convex conic projection differs from classical quantizer; do not claim universal BER dominance. Confirm originality against related work. |
| R1.2: establish connection between method and ordered processing | Joint versus single-only development selection, reversed order and isolated-stage diagnostics, per-stage perturbation traces, seen/unseen conditions | Explain calibration link; if selection is identical, report it. Conic projection alone is not a channel-specific theorem. |
| R1.3: fair comparison and adapted capacity | Receiver access, metadata bytes, fixed development parameters, actual paired PSNR, same 4096 net bits and same attack seeds, native-parameter sanity check | Native-paper reproduction is NOT certified. Validate original test images, original payloads, parameters and expected outcomes before asserting faithful reproduction. Do not compare side-information groups as if identical. |
| R1.4: empirical false positives | Standard negative and wrong-message tests; dedicated proposal 1100/3800 negative split for clean/JPEG70/R02; ROC-AUC, PR-AUC, EER, exact FPR/TPR CIs, 1%/0.1% thresholds | Report threshold resolution and measured CIs; not all methods have a compatible unwatermarked-image receiver. Report wrong-message acceptance separately. |
| R1.5: larger dataset and recent baselines | 32 test hosts, 20 development hosts, bundled/DIV2K/COCO; two structured logos and two random payloads, one of each per host; seven distinct papers including 2023–2026 | Verify complete downloads and no split duplicates; discuss modern literature beyond the seven adapters. |
| R2: unclear motivation and lengthy contributions | Order interaction, rank agreement, calibration ablation, actual operational traces | Rewrite motivation and three contributions: evaluation framework, mathematical method, empirical validation. |
| R2: references, recent progress and comparisons | Seven source-paper manifests, baseline validation, family-level results and paired tests | Check suggested references below, update related work, cite in order of first appearance. |
| R2: explain advantages theoretically and deepen discussion | Conditional conic distortion theorem, actual RGB and decision bounds, margin vulnerability, controlled ablations, access-specific ranks and failure rates, sequential timing | Explain measured advantages and weaknesses; a smaller continuous projection cost does not imply smaller attacked BER. |
| R2: conclusion, future directions, language, equations | Results and limitations | Revise the manuscript: independent measured platform traces, native reproduction, synchronization, false-positive calibration and notation checks. |

## Reviewer-suggested references (as printed; verify before citing)

- Y. H. Guo et al., Nonlinear Dynamics, 2026, 114: 1147.
- N. R. Zhou et al., International Journal of Theoretical Physics, 2024, 63(4): 100.
- X. H. Zhang et al., Nonlinear Dynamics, 2026, 114(15): 1028.
- J. Z. Zou et al., Signal Processing, 2026, 246: 110609.
- J. Z. Zou et al., Neurocomputing, 2025, 614: 128834.
- L. H. Gong et al., Journal of Modern Optics, 2026, 73(9): 687–703.
- M. Z. Li et al., Optics & Laser Technology, 2026, 204: 116176.

The bibliographic records have been screened in `reviewer_reference_screening.md`; full-text comparison remains open. Do not insert unrelated encryption or steganography algorithms into the watermarking benchmark solely because they were suggested. The reviewer did not specify a 0.1% target; it is an additional stringent operating point selected for this revision.

## Scope and interpretation

The main track plans 32 × 2 × 8 × 85 = 43,520 distinct clean/attacked image cases. The standard detection study uses a 500+500 subset of the larger COCO negative split across 15 conditions and supported receiver contracts. Dedicated low-FPR detection reuses those negatives and adds independent hosts, not independent replications of the standard study. The four shared payloads are not all embedded in every host; the assignment is deterministic. No test-host parameter selection is permitted. Prescribed-margin controls obey the same RGB budget, but their realized clean BER is reported rather than discarded merely for being nonzero, as for the external baselines. Ablation and matched tracks use a declared 13-condition subset and stratified host subsets. Runtime is measured separately with a single process. Real codecs and local browser/PDF workflows are not measurements of commercial platform servers or physical capture.

Each stage may be incomplete under the 11-hour budget. `reviewer_evidence.csv` lists available outputs, but a present file may contain incomplete results. Inspect `pipeline_status.json`, each `progress_*.json`, `coverage.csv`, `baseline_validation.csv` and failure logs before writing the response. No native reproduction or performance superiority is certified merely by running this package. The reviewer-requested manuscript text and references must still be revised separately.
