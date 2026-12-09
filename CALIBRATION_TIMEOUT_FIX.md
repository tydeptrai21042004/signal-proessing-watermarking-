# No-deadline experiment patch

This cumulative changed-files patch applies to the original 14edab29 repository or to that repository with the earlier calibration timeout patch. Extract at the repository root, overwrite files, and commit. It replaces the previous deadline instructions.

- Removed weighted stage budgets, process termination at time limits, worker deadline checks, and deadline-related export omissions.
- The old `--time-budget-hours` option is accepted for notebook compatibility but ignored, regardless of its value. Old `PSSP_DEADLINE` environment variables cannot stop experimental work.
- Retained the previous parallel proposal calibration, atomic pair/profile and baseline-method checkpoints, SQLite resume, strict feasibility checks, bounded numerical iteration counts, scientific scope, two original logos, and genuine error/coverage reporting.
- Network I/O and browser safeguards are intentionally not disabled. Real errors remain errors. A long-running or hung stage can require manual interruption; no guarantee of completion within a Kaggle session is made.

## Run on Kaggle

Install dependencies and Chromium as in the existing notebook. Reuse an existing compatible dataset at `/kaggle/working/PSSP_benchmark_data`. Use a new output directory after applying this patch because the repository checks source fingerprints. For future resumes, use the same patched code, environment, dataset, and output directory.

```bash
cd /kaggle/working/signal-proessing-watermarking-
unset PSSP_DEADLINE
export PSSP_GATE_POLICY=strict PSSP_NUM_THREADS=1
python scripts/run_experiments.py --config configs/benchmark.json --mode fast --track all --methods all --proposal-variant consensus --reviewer-experiments --data-dir /kaggle/working/PSSP_benchmark_data --output /kaggle/working/PSSP_Results_no_deadline --workers auto --seed 42 --download --resume --export-zip
```

The existing Kaggle cell is also compatible without removing its legacy time budget argument; the updated code ignores it. `pipeline_status.json` records `deadline_enabled: false`, null budget fields, and actual stage wall times. No experiment is declared complete merely because deadlines are disabled.

Kaggle itself may still terminate the notebook at its platform session limit. Preserve the full output directory (including `checkpoints/` and SQLite files) and the exact dataset manifest/images before ending a session if possible. The compact results ZIP intentionally excludes the resume cache and databases; it cannot serve as a complete resume backup. Previously generated outputs from a different code hash cannot be resumed directly; reuse the dataset instead.

## Local verification

```
python -m pytest -q tests/test_no_deadline.py tests/test_calibration_resume.py tests/test_final_protocol.py tests/test_local_consensus_revision.py tests/test_pairing_audit.py tests/test_reviewer_expansion.py tests/test_exact_speed_revision.py
```

31 tests passed. The suite checks expired legacy deadlines, actual child-process exit behavior, export despite expired deadline, spawned worker compatibility, interrupted calibration resume, and selected protocol/numerical regressions. The full expanded benchmark was not executed locally.
