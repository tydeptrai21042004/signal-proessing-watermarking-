# Paper-only export (JA-SPSSP v2)

Copy the files in this patch into the repository root, preserving relative paths. Commit and push. The embedding, extraction, calibration, datasets, benchmark conditions, and planned measurement count are unchanged. The Kaggle runner now skips its intermediate large scalar archive and writes `_PAPER.zip` after the final audit. Other CLI users keep the previous full archive default unless `PSSP_PAPER_ONLY=1` is explicitly set.

## Already completed run (no benchmark rerun)
Paste `KAGGLE_PAPER_EXPORT_ONLY.py` into one Kaggle cell. The default run name matches the supplied log. Set `SOURCE` manually if your original ZIP is mounted under `/kaggle/input`. The exporter accepts either the original result directory or the legacy ZIP. It does not delete or modify the input. For images, the original benchmark source, frozen profile, original key (when used), and original host images must remain accessible. If those are absent or the source/attack hashes do not match, the exporter records the failure in `PAPER_EXPORT_MANIFEST.json` and still exports measured tables and existing plots. No fabricated image or metric is substituted. Use `--examples 0` to disable image replay entirely.

`run_protocol.py` is among the files used by the benchmark's code identity hash. This export-only patch changes the hash for future full runs; do not try to resume the old run with the modified protocol. Keep the original checkout for illustrating the completed run. The standalone exporter is deliberately outside the hashed experiment code and can read the old results directly. For future runs the new checkout's code hash is recorded normally.

## Contents
- Main, attack-level, family, strata, paired, CI, distortion-matched, runtime, ablation and hyperparameter data, plus reviewer supplement and detection evidence.
- Compact scalar case/score tables, not full bit strings, repeated image fingerprints, nested execution traces or SQLite databases. Raw wrong-message rows are omitted; detection and wrong-message summaries remain. Original results are needed for further bit-level or full provenance audits.
- Up to 10 existing vector PDF plots and two new NC plots (ablation and sensitivity), if their inputs exist.
- At most three lossless illustration panels, one fixed lexicographically first test host per dataset, logo1, clean/N02/R02. These are 320px preview tiles, not new experiment results. A CSV records the original case metrics and attack image hashes. Source code hash, key fingerprint, host image hash, marked image hash, attacked image hashes and recovered NC/BER are checked before a panel is saved.
- Manifest with missing expected outputs, exclusions, file sizes and SHA-256 hashes. Source measurement status is retained rather than inferred from the ZIP contents.

The archive size is reported after export; it depends on actual results and image content. Do not delete the original until the reduced archive has been inspected. The full original dataset is not included.

## Checks performed locally
- Python compilation of modified scripts.
- Synthetic result directory and legacy ZIP: selected CSVs unchanged, excluded caches/bit strings/database, compact scalar columns, generated ablation plots, preserved status, ZIP CRC check.
- Real bundled host: frozen default profile, three actual clean/N02/R02 cases; successfully replayed with matching hashes and NC/BER, generated one PNG panel.
- The complete 178,052-measurement Kaggle archive was not supplied, so full-size reduction and all three panels on that run have not been verified.
