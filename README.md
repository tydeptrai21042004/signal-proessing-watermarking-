# JA-SPSSP: current production candidate

See **[APPLY_JA_SPSSP_FINAL.md](APPLY_JA_SPSSP_FINAL.md)** for the current protocol, launch commands, receiver access, calibration and limitations. The ranked registry has one proposed method (`proposal`) and seven unchanged baseline implementations. CLI alias `ja_pssp` is retained. Current algorithm identity: `ja_spssp_v2`.

## Integrated reviewer revision (11-hour target)

The standard benchmark now includes the six reviewer studies in the normal fast protocol. Use the same entry point as before:

```bash
python scripts/run_experiments.py --config configs/benchmark.json --data-dir benchmark_data --output benchmark_results_revision --workers 4 --download --resume --export-zip
```

The new `reviewer-supplement` stage uses the main run's calibrated profile and data manifest. The same `pipeline_status.json`, `runtime_profile.csv`, `reviewer_evidence.csv`, and result ZIP include its outputs. Controls and random payloads remain in `reviewer_supplement/` inside the result folder; they do not enter the primary method registry or the original two-logo results. See [the integrated revision guide](docs/reviewer_supplement.md) for the scope and compatibility notes. Use a **new output directory** for this integrated source version; the original fingerprint is deliberately not reused.

The following retained repository documentation describes historical public-parameter experiments; do not use it as the specification of the current keyed method.

---

> **Current production revision: JA-PSSP.** See [APPLY_JA_PSSP_REVISION.md](APPLY_JA_PSSP_REVISION.md) for the active method and launch instructions. All previous CJ-PSSP, Fourier/conic method descriptions and commands below are historical.

# Public-Parameter Safe-Set Projection

Research software for blind RGB image watermarking and reproducible evaluation under single operations and ordered processing chains. **Current cumulative patch:** see [APPLY_FINAL_REVISION.md](APPLY_FINAL_REVISION.md) for authoritative protocol, actual evidence and remaining limitations. The main method uses orthogonal 16×16 local Fourier analysis, mode-homogeneous references and encoder-only channel consensus. The proposed method allocates geometric-mean Fourier safety margins, then jointly projects carrier and reference magnitudes onto the corresponding convex safe cones. It accepts an integer RGB realization only when the hard distortion and clean-decoding checks pass. The decoder uses a fixed public spectral profile; it does not require the host or a private embedding key.

## Reproduce the benchmark

Python 3.10 or newer, a CPU with enough memory, and internet access for DIV2K/COCO downloads are required. The browser and PDF processing chains use actual Chromium and PyMuPDF; unsupported operations fail explicitly rather than using substitutes.

```bash
python -m pip install -e .
python -m playwright install --with-deps chromium
PSSP_GATE_POLICY=strict python scripts/run_experiments.py --config configs/benchmark.json --data-dir benchmark_data_final --output benchmark_results_final --export-zip
```

Alternatively, use `bash scripts/run_all.sh --config configs/benchmark.json`. The runner reserves time for reporting and ZIP export, and stops within the configured compute budget where possible. Keep `benchmark_data` and `benchmark_results` between runs to resume. Do not reuse a result directory produced by a different code or parameter identity. The local SQLite and embedding caches are trusted local files only; never load caches received from untrusted sources.

Run a small source-equation/image-interface validation without downloading the expanded dataset:

```bash
python -m unittest discover -s tests -p 'test_margin_optimization.py' -v
python -m unittest discover -s tests -p 'test_fourier_proposal.py' -v
python -m unittest discover -s tests -p 'test_literature_adapters.py' -v
python scripts/run_experiments.py --config configs/local_check.json
```

The local check is not a reproduction of published numerical tables. `--mode full --track normal`, `operational`, `matched`, `ablation`, `baseline-validation`, `detection`, `security`, `low-fpr`, `runtime` or `mathematics` runs an individual track. `--mode fast --track all` orchestrates all tracks. `--mode pilot` and `--mode smoke` use smaller declared scopes. The fast protocol uses a reduced sensitivity/detection subset and a 12-host matched evaluation, recorded in `fast_config.json`.

## Method and comparisons

One proposed algorithm (`proposal`) and seven external paper-guided comparators are registered. Each comparator has exactly one distinct source publication: Chen–Wornell DC-DM, Nha HESS, Mao CAMD-QIM (A2), Elbatawy Hahn-DM, Liu entropy LQIM, Zhu inter-block DCT, and Hamidi DFT-DCT. The Zhang QWT-QSVD adapter is excluded: it did not implement the published quaternion transform and singular-vector branches. No native-paper reproduction is certified. See [source audit](docs/baseline_references.md) and the source PDF hashes in `docs/source_manifest.json`.

The common benchmark uses 512×512 RGB hosts, 4,096 net bits, the two original 64×64 logo assets on every host, 60 single operations, and 24 ordered workflows. The expanded data split uses 12 bundled test hosts (Lenna excluded), 10 DIV2K and 10 COCO test hosts, 20 development hosts, and 1,100 + 3,800 disjoint negative-calibration/test hosts (500 + 500 subset for standard multi-method detection; full split for proposal low-FPR validation). Both proposal and baselines use development validation images for parameter selection; candidate grids and achieved PSNR are exported. Methods with different receiver information are identified separately. The matched track evaluates target PSNR values 46, 48, 50 and 52 dB, including closest unsupported settings with explicit labels. The main track uses a 45 dB quality floor for PSSP and flexible baseline development calibration; the actual PSNR is not forced to equal a target. Baselines below the preferred floor remain reportable. A supplementary paired quality-interval result requires the two methods' actual clean PSNRs to differ by at most 2 dB and both to be within 2 dB of target; it is not an equal-distortion claim. No test image is used for parameter calibration.

Seven planned controlled ablations: fixed-reference projection, radial-reference projection, point-coset QIM, fixed guarded QIM, disabled consensus (the main period is fixed from the previous pilot), disabled integer repair, and disabled free-frequency refinement. All use the same carrier bank, decoder and hard distortion audit; QIM controls select their own period on development data. If the single-only configuration equals joint calibration it is reported as mathematically identical rather than evaluated twice. These controls are not extra paper-based baselines.

For a locally executed smoke check of all 60 single operations, all 24 workflows and eight methods (one host, eight conditions per method):

```bash
python scripts/validate_release.py --output validation/local
```

Use `--all-attacks` for all operations on each method. The release includes the actual small-scale smoke records, not invented results. These are not calibrated or distortion-matched performance comparisons. Browser screenshots use Chromium; document rendering uses PyMuPDF; JPEG, JPEG2000 and WebP execute actual codec round trips. The named workflow families are local operational models, not measurements of WhatsApp, Instagram, or physical print/scan. See [operation evidence](docs/operations.md).

## Results

- `summary.csv`: measured conditional means, coverage, and pessimistic failure-aware BER (failed cases scored as 1; pending cases separately counted).
- `distortion_matched.csv` and `robustness_distortion_points.csv`: achieved PSNR, development support, quality-interval pair counts and paired BER.
- `projection_energy.csv`: initial continuous comparison and separate realized RGB distortions; unavailable comparisons remain blank.
- `baseline_calibration.json`, `baseline_validation.csv`: search grid evidence, sanity checks, receiver contracts and explicit reproduction status.
- `paired_tests.csv`, `ber_host_bootstrap.csv`: paired comparisons and host-level intervals.
- `reviewer_evidence.csv`: comment-to-output map; presence is not proof that a scientific claim is supported. See `docs/reviewer_response_plan.md`.
- `low_fpr/detection_results.csv`: dedicated proposal detection at 1% and 0.1% with exact binomial intervals, for clean, JPEG70 and one messaging chain.
- `sequential_runtime_summary.csv`: single-process warmed-up runtime measurements, three repeats per host.
- `method_runtime.csv`: embedding timing once per host/payload and extraction timing by track; `runtime_profile.csv`: stage wall-clock cost.
- `math_certificate.json`, `mathematical_validation.csv`: continuous and realized RGB audits, observed BER-bound violations, and clean recovery.
- `coverage.csv`, `failures.csv`, `pipeline_status.json`, `archive_status.json`: completion evidence; inspect before making scientific claims.

Embedding timing includes the integer feasibility and clean-recovery audit. Numba compilation is warmed in workers. Extraction timing excludes experiment diagnostics and reporting, but includes actual method extraction. Realized margins and target margins are distinguished. The default method accepts only exact clean recovery within the original-host RGB budget. It reports a failed embedding when the bounded reserve search, direct-cone integer repair and free-frequency refinement cannot find one. This is not a proof of globally optimal integer embedding.

The algorithm is public and is not a cryptographic authentication scheme. Public overwriting and collusion are evaluated as limitations, not treated as security guarantees. See [mathematical framework](docs/mathematical_framework.md), [validation evidence](docs/validation.md), and [reproducibility](docs/reproducibility.md).

## Final evidence audit

The orchestrator automatically writes `release_audit.csv` and `release_audit.json`. To audit an existing result directory independently:

```bash
python scripts/audit_results.py benchmark_results_fast
```

A nonzero exit means one or more evidence requirements are unmet. A failed embedding is counted as a terminal recorded case, not a successful case. The native reproduction check deliberately remains unresolved until independent original-paper validation has actually been completed. This audit is not an acceptance or novelty certificate. See `docs/reviewer_response_plan.md` and `docs/reviewer_reference_screening.md` for the response-letter and literature tasks that cannot be completed by executing the software.

## Current revision evidence

See [current revision evidence](docs/revision_evidence.md) and `validation/revision/` for executed experiments and limitations. `validation/historical/` contains older evidence only. Use a fresh result directory; the old profile is supplied only for exact regression. The new repair is conditional and does not establish 100% external-image success or all-metric superiority. See [joint-feasibility revision](docs/joint_feasibility_revision.md) and `validation/joint/` for the newest paired pilot. The older 64 historical cases and six known failures can be checked manually with `scripts/reproduce_embedding_failures.py`. They are not part of the new two-logo protocol. The historical pilot is in `validation/final_revision_evidence/` in the previous full evidence patch; the code-only patch omits these raw results.

### Certified embedding preflight

After calibration, the current frozen profile can be checked independently without changing test parameters:

```bash
python scripts/check_certified_embeddings.py --manifest benchmark_data/manifest.json --profile benchmark_results/public_profile.json --output benchmark_results/certified_embeddings.csv --workers 4
```

Use the actual paths supplied to your benchmark run. This optional preflight reports all test host/logo pairs and exits nonzero if any pair fails certification. It does not replace the main benchmark or permit tuning on test images. The main floor is 45 dB, with the common period chosen on development hosts. The previously tested 20-unit period is a candidate, not a test-set override. No new synchronization or weighted-margin variant is promoted. The seven baseline adapters remain explicitly unverified as native-paper reproductions until independent source evidence is available. The security results distinguish raw reference acceptance from closed-set identification; neither is cryptographic authentication.
