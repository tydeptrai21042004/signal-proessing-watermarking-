> Superseded by [APPLY_JA_SPSSP_FINAL.md](APPLY_JA_SPSSP_FINAL.md). The historical JA-PSSP public-parameter profile is not compatible with the current keyed release.

# JA-PSSP production revision

Apply to repository snapshot 4e434f570352aec182375e5f86154e9d56672dd8a9cd4a8c01667996ca232886. Extract this patch at repository root and overwrite matching files. Only `proposal` is ranked as the proposed method; the historical CJ-PSSP source and its unit tests are retained but not registered. The seven baseline algorithm implementations, normal60, operational24, host assets, watermark assets and NC/NCC/BER definitions remain unchanged. No performance-based execution gates are introduced.

## Algorithm and scope

This ports the `native_risk32` code from PSSP_operational_probe_evidence.zip. The fixed public profile uses 32x32 blocks, 16 lowest non-DC orthonormal DCT modes per block, dither seed 1232, 16 learned periods, half width 0.1, and three RGB rounding/clipping passes. Coordinates use sqrt(3) times BT.601 luminance. The minimum-energy result holds in continuous RGB space; the realized integer image is **not** globally optimal. Exact clean recovery does not imply every guarded constraint is satisfied. Do not claim exact integer allocation or full safe-set feasibility.

The same delivered image is available to every receiver. JA-PSSP uses the observed raw raster dimensions before its internal bicubic normalization; existing baseline adapters retain their original 512x512 preprocessing. This is a changed receiver preprocessing contract relative to the earlier benchmark, not supplied attack metadata. Report it explicitly. No method receives the workflow ID, attack parameters or original message for extraction. Stage metrics use normalized images only for PSNR/SSIM/MSE, and native receiver evidence is recorded separately. Positive and negative detections both use the same receiver contract.

The 16 periods are frozen from four separate skimage photos, random payloads, and five codec chains. `scripts/reproduce_ja_periods.py` reproduces the original calibration procedure for audit; the production run uses the frozen vector, not test-dependent tuning. Differences in codec/library versions can change a rederived vector. This does not claim calibration against all 24 operational journeys. The same eight historical bundled images were already explored, not a fresh independent test cohort.

## Run

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_ja_pssp.py' -v
python -m unittest discover -s tests -p 'test_cj_baseline_equations.py' -v
python scripts/run_experiments.py --config configs/benchmark.json --mode fast --track all --methods all --proposal-variant ja_pssp --workers auto --resume --export-zip
```

Install Chromium using `python -m playwright install chromium` and, if needed, `python -m playwright install --with-deps chromium`. For Kaggle, paste `kaggle_relaxed_gates.py` into one cell after pushing the changes. Its output directory is commit-scoped `JA_PSSP_Results_...`. Do not point the new implementation at old CJ-PSSP result directories. The existing code/profile/manifest identity guard remains active. No baseline cache or result is copied. The full protocol retains 43,520 unique main rows, 157,212 configured stage records, 64 baseline-validation records, 2 payloads, 8 methods, 60 normal and 24 operational conditions. Full runtime and coverage are not established by smoke testing.

## Validate operational performance first (optional)

For an already prepared expanded dataset and a fresh output directory, run full-mode `--track calibrate` and `--track operational` using the same `--data-dir`, `--output`, `--seed 42`, `--proposal-variant ja_pssp` and `--workers auto` on both invocations. For full fast-protocol counts, prepare with `--download --dev-per-source 10 --test-per-source 10 --negative-hosts 4900`. The operational track includes the clean rows. Inspect `summary.csv` by operational NC, with NCC, BER and clean PSNR. Do not select methods using held-out results. The full fast orchestrator can later resume matching cases in the same output directory only if the code, configuration, environment, and manifest identities agree; using a separate pilot output directory is recommended. 

## Revised scientific evidence

Ablations: uniform periods, disabled attenuation compensation, disabled geometric registration, complete JA-PSSP. Sensitivity: five period multipliers and three widths. Mechanism tests verify continuous RGB minimum-energy identity and zero-DC brightness cancellation, not the historical fixed-sum integer theorem. Matched comparisons now export paired NC/NCC as well as BER. The NC ranking is descriptive across receiver-access classes. Source-paper baseline reproduction remains unverified; existing baseline code was intentionally preserved.

## Tests actually executed for this patch

- Four JA-PSSP tests and seven retained baseline equation tests passed.
- Original runner: 96/96 cases on House, both original logos, all eight methods, clean/N02/R02/R08/R13/R17; zero failed cases. Baselines used defaults, not calibrated full-benchmark operating points. JA-PSSP clean PSNR 50.485847 dB, exact clean 2/2; selected four operational conditions mean NC 0.879335, BER 0.131897.
- Compared the ten House clean/operational proposal records from that smoke with the executed native_risk32 prototype CSV: maximum absolute difference in NC, BER and PSNR was zero. The additional 24-journey sequential replication reached 49/50 cases before the local tool execution limit; full replication was not completed in this patch session. A second multiprocessing run stalled at browser cleanup/startup. No assertion of full integration coverage or Kaggle runtime compliance is made.
- Math evidence: 5,052 coordinates outside the strict guarded intervals across the two clean House embeddings (of 8,192), even though all bits decoded correctly. Retained without suppressing results. Continuous mechanism: six checks, zero energy and constraint errors, max zero-DC numerical error 0.000355. Further tightening guards would change the empirically selected method and is not included here.
- Prior exploratory evidence (not a new full run): 384 operational cases on eight bundled hosts, mean NC 0.853858, BER 0.158133, PSNR 50.4371 dB; CAMD-QIM archived NC 0.848161. Paired host bootstrap interval includes zero. Full independently held-out superiority remains unestablished.
