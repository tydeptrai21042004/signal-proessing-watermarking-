# Unconditional measurement revision

Apply this overlay to the repository root. Replace files of the same name and add the new test/document. Do not upload the enclosing ZIP as a single repository file. No original host, payload, baseline algorithm, attack suite or benchmark configuration is replaced.

## Run on Kaggle

After pushing the overlay to `main`, paste `kaggle_relaxed_gates.py` into a single Kaggle Python cell, with Internet enabled. It clones/updates the repository, installs dependencies and Chromium, runs the complete publication protocol (`--mode fast`, not `smoke`/`pilot`), independently measures and certifies the 64 pairs, audits common inputs, and exports the scalar result ZIP. It deliberately supplies no internal deadline or case limit. Kaggle's external runtime limit still applies.

The output directory includes the Git commit. Do not resume a pre-revision output folder: code hashes, calibration and cache identities have changed. The existing dataset directory can be reused if its manifest matches the protocol. This fresh run recalibrates on the original development split; results need not be bit-identical to the prior revision. Keep the previous archive for comparison.

## What changed

- Legacy `PSSP_GATE_POLICY` values cannot re-enable strict execution gates. Constrained embedding is still tried first; joint feasibility repair remains enabled whenever the profile enables it.
- Rejected but measurable constrained candidates are retained and compared with a deterministic fallback. All clean BER and distortion values remain actual measurements. A06 never re-enables the disabled repair mechanisms.
- Matched distortion retains the 46/48/50/52 dB targets and the original paired tolerance tests. `matched_case_quality.csv` records actual PSNR, target offset, tolerance membership and proposal certification. Unmatched measurements are not counted as matched.
- Bound violations are recorded instead of aborting measurement. Genuine invalid inputs, integrity failures, numerical errors and missing measurements still fail. The release audit remains independent and can flag scientific problems.
- Independent certification CSV contains `measurement_status` (whether the measurement ran), `integer_certified`, and `certificate_status`. Its legacy `status=complete` still means certified, to prevent older notebook code falsely counting uncertified pairs as certificates. The checker exit code reflects measurement execution, not scientific certification; use `integer_certified` for the latter.
- The compact archive includes the certificate and matched-case quality CSV. The Kaggle cell reports both coverage and certification separately, without hiding execution errors.

## Verification performed

39 selected regression tests passed locally (including four forced-infeasible embeddings using two real bundled host images and both manuscript logos, two independent certificate measurements, A06 profile isolation, joint-repair dispatch, calibration, provenance, release audits and no-deadline behavior). The exact downloaded COCO and DIV2K hosts from the prior run and the full Kaggle environment were not available locally; the prior 91 failed evaluations and full 157,732-stage target must be reverified with the full benchmark. No 100% empirical completion or certification is asserted before that run.

Local tests:

```sh
python -m pytest -q tests/test_measurement_revision.py tests/test_relaxed_gates.py tests/test_flexible_revision.py tests/test_no_deadline.py tests/test_local_consensus_revision.py tests/test_margin_optimization.py tests/test_final_audit.py tests/test_final_protocol.py tests/test_release_dependencies.py tests/test_pairing_audit.py
```
