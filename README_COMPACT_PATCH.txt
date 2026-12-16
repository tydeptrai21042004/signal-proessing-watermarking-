JA-SPSSP full benchmark + compact analysis ZIP patch

This patch is for the repository archive supplied in this chat. It contains two replacement files:
- paper_export.py adds a --compact option for summaries and audit tables only.
- kaggle_parquet_reviewer.py is a one-cell Kaggle runner. It clones the GitHub main branch, installs dependencies, runs the complete 178,052-record fast benchmark and reviewer supplement, audits the output, then creates a compact ZIP. It does not create the separate full raw result ZIP.

GitHub upload
1. Unzip this patch.
2. Replace the matching paper_export.py and kaggle_parquet_reviewer.py in the GitHub repository with these versions.
3. Commit/push both files to main.

Kaggle
1. Enable Internet. CPU is sufficient; GPU is not required.
2. Paste all contents of kaggle_parquet_reviewer.py into one Kaggle code cell and run.
3. Download the *_COMPACT.zip shown at the end. The cell expects the repository's current Parquet reviewer patch to be present on main; it validates this before running.

The complete run is computationally substantial (up to about 11 hours, based on the current protocol and prior execution log). Kaggle time limits, network downloads, or missing dataset access can cause an incomplete run; the script reports COMPLETE only after its stage, audit, baseline, and reviewer-supplement checks pass. Partial results and a ZIP are retained when the checks fail.

The compact ZIP contains the summary/coverage/failure tables, paired and bootstrap comparisons, matched-distortion results, detection and wrong-message summaries, reviewer evidence, runtime data, and available run/audit metadata. It omits case-level CSVs, figures, and image panels. Keep the full Kaggle working directory if later host-level or bit-level analysis may be needed. No measurements are altered by the export.
