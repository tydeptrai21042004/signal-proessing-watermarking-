# Integrated six-study reviewer supplement

This patch replaces the separate `supplements/` workflow for **new full runs**. It does not replace any baseline, modify any matched target, or change the main proposal, canonical receiver, attack definitions or ranked registry. The standard `configs/benchmark.json` enables `reviewer_supplement` and the budget detection configuration. The ordinary `scripts/run_experiments.py` and `scripts/run_all.sh` entry points suffice. Install the same dependencies and Chromium as the original benchmark.

```bash
python scripts/run_experiments.py --config configs/benchmark.json --data-dir benchmark_data --output benchmark_results_revision --workers 4 --download --resume --export-zip
```

Use the same new output directory to resume this exact configuration. The primary stages execute first; `reviewer-supplement` is an additional stage before reporting and packaging. To run only this stage after the **integrated version's** main calibration has completed:

```bash
python scripts/run_experiments.py --mode full --track reviewer-supplement --data-dir benchmark_data --output benchmark_results_revision --workers 4
```

That command writes the stage coverage; the standard full fast command regenerates the unified pipeline report and archive. It requires the actual main profile and matching dataset; it does not silently substitute a bundled historical profile. Use explicit paths rather than the default aliases. `--no-reviewer-supplement` disables the new stage for a new run. `--supplement-negative-mode existing` uses the original negatives only, with lower statistical power. `--supplement-annotations` or `--supplement-train-archive` can provide cached official COCO metadata/archive. Default budget mode selectively downloads only the additional clean negatives (2,900 calibration + 200 test, ignoring exact pixel duplicates). The full publication protocol is fixed to seed 42 and the existing fast split. Smoke/pilot runs use only one positive host and one negative per split for this stage.

## Scope

| Study | Primary records |
|---|---:|
| JA-SPSSP supplementary evaluation (32 hosts, five payloads, 13 conditions) | 2,080 |
| Point QIM control (32 hosts, two logos, 13 conditions) | 832 |
| Baseline validation | 128 |
| Clean negative extraction | 8,000 |
| N02 negative extraction | 4,900 |
| R02 negative extraction | 4,900 |
| Total added | 20,840 |

Wrong-message scoring and margin statistics reuse extraction results. Guarded QIM at identical parameters is a mathematical equivalence control; it is not a duplicate competing method. Native-source diagnostics do not certify exact paper reproduction. Unsupported thresholds are explicitly recorded. The existing PSNR-matched protocol is unchanged; distinguish nominal and achieved distortion when writing the manuscript. No new learned baseline or scientific gate is introduced. An 8-hour main benchmark plus the estimated 1h54m–2h45m supplement targets under 11 hours; no hard deadline or runtime guarantee is imposed.

## Outputs and provenance

- `reviewer_supplement/attack_results.csv`, `embedding_results.csv`, `new_qim_paired_comparison.csv`, `guarded_equivalence.csv`, `margin_distributions.csv`
- `reviewer_supplement/detection_results.csv`, `detection_coverage.csv`, `wrong_message_summary.csv`, `positive_detection_predictions.csv`, `negative_scores.csv`
- `reviewer_supplement/baseline_validation/` for existing equation tests and native-capacity diagnostics
- `reviewer_supplement/identity.json`, `supplement_profile.json`, `supplement_dataset_manifest.json`, `status.json` for provenance
- `progress_reviewer-supplement.json` and `pipeline_status.json` for measurement completeness; the main archive includes the supplementary reports but excludes the per-task JSON cache.

The source fingerprint necessarily changes because the original code hash includes all benchmark Python files, scripts and root JSON configurations. **Do not overwrite or resume a historical output directory with this integrated version.** Keep the already-completed 157,212-record archive intact. If the sole goal is adding studies to that exact historical run without a fresh main run, use the previous additive 11-hour patch on its original source snapshot. The new patch intentionally does not bypass historical identity checks. New full runs use one output directory and one archive. If the old patch was uploaded, the old `supplements/` folder and `APPLY_JA_SPSSP_SUPPLEMENT.md` are obsolete for new full runs; remove them manually if desired. They are not needed by the integrated code.
