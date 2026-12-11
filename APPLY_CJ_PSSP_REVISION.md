# CJ-PSSP production integration (overlay patch)

Extract the archive into the root of the exact repository `signal-proessing-watermarking--main(20261211-150001).zip`. Overwrite the listed files. No host or watermark assets, cached embeddings or archived experimental measurements are included or modified.

## Run

```bash
python -m pip install -e .
python -m unittest discover -s tests -p 'test_cj*.py' -v
python scripts/verify_cj_pssp.py --output validation/cj_pssp_smoke
python scripts/run_experiments.py --config configs/benchmark.json --mode fast --track all --workers auto --resume --export-zip
```

Kaggle: after uploading the overlay to GitHub, use `kaggle_relaxed_gates.py` as the one-cell launcher. It checks out the current commit, installs dependencies, runs the CJ unit tests and launches the expanded benchmark. It exports to a new commit-keyed `CJ_PSSP_Results_*` directory. The default benchmark output is also new. Do not resume into an old PSSP output directory. `fast` retains the full expanded publication protocol (32 test hosts, two original 4096-bit logos, 60 normal and 24 operational conditions, 8 ranked methods), with its existing supplementary subsets. Runtime under the Kaggle session limit is not established; registration is more expensive than the historical decoder.

## Single production method

Only `proposal` (CJ-PSSP) and the seven source IDs are in FAST_METHODS. The active implementation is `benchmark/active_proposal.py` adapting `benchmark/cj_pssp.py` to the original runner; historical Fourier `proposal.py` and its specialist modules/tests remain for reproducibility, not reachable through the production proposal registry. The historical standalone regression scripts and tests that assume conic-profile fields are not the new production test suite. Use the CJ test pattern above. The production CLI only accepts `cj_pssp` as the proposal variant. Ablations are isolated: narrow safe set, single harmonic, and disabled registration; sensitivity profiles are isolated as well. The frozen proposal profile comes from prototype development; no per-image PSNR acceptance floor. Baselines are development-calibrated for balanced BER and separately compared at nominal quality points. In the matched track the *same frozen proposal* is used as the reference at each nominal target; only paired observations meeting the measured quality tolerance are called matched. This is not a claim of four calibrated proposal operating points.

The exact fixed-sum integer allocator handles saturation. Nearby joint candidate search is not a global integer optimum; fallback candidate energies now use actual allocated pixel costs. Both identity and registered images use the common harmonic fusion decoder. Registration uses the opponent harmonic search and an ideal-null multiple-search threshold in addition to the improvement criterion, to avoid false alignment on weak evidence. This statistical decision rule is not a scientific acceptance gate; real-image phase dependence requires empirical evaluation. No true attack parameters, original host or watermark bits are supplied to extraction. Missing blocks remain in ordinary BER. Diagnostics and case hashes are stored separately from receiver information.

## Baseline scope

- DC-DM: existing source mechanism and DCT adapter retained; numerical equation checked.
- CAMD-QIM: existing A2/2A2 assignment and radial map retained; lattice nearest search checked against exhaustive enumeration, metadata access retained.
- Hahn: signed target/remainder and weighted Hahn orthogonality checked; ambiguity in printed negative-coefficient rule remains disclosed.
- Hessenberg: embedding statistics removed from receiver key; native 32x32 source-parameter check added, with resized logos; ranked adapter remains 4096 bits.
- Entropy-LQIM: CDF 9/7 reconstruction and companding tested; block-map and sign convention remain disclosed adaptations.
- Interblock DCT: removed arbitrary cap on source Eq. (2) adaptive step; overlap interpretation in Eqs. (3)-(4) remains disclosed.
- Hamidi DFT-DCT: explicit normalized PN correlation; real-synthesis half-spectrum capacity adaptation retained, full-spectrum diagnostic remains separate.

These are paper-guided corrections and mathematical checks, NOT certified exact reproductions of published tables. See `docs/baseline_fidelity_audit.md`. Source ambiguities and unavailable author code prevent claiming native equivalence. No baseline is intentionally weakened. All native validation records keep `paper_reproduction_verified=false`.

## Actual validation performed during this patch

On one original bundled House image with both original logos and the existing clean/N02/R02 conditions, all 48 cases (eight methods) completed, with no execution failures. CJ-PSSP clean PSNR 50.472762 and 50.565823 dB, both clean BER zero. N02 BER 0.196777 and 0.197510; R02 BER 0.049561 and 0.051270. Before the multiple-search correction, the second N02 result was 0.479248 and R02 results were 0.490479 and 0.485596; incorrect shift selections were removed in the repeated smoke. All 18 baseline validation records completed, including the separately labelled native-capacity/source-structure checks. All seven baseline equation test groups and five CJ core unit tests passed. The six integer mechanism measurements on real host pixels reported zero energy or sum mismatches. Clean safe-set violations zero on the two smoke pairs. These measurements do not establish superiority over the baseline suite: for example, CAMD-QIM had lower BER on N02 and R02 in this smoke, and DC-DM also had lower BER at lower fidelity. Full expanded protocol, geometric generalization of the new fusion/registration rule, paired historical-method comparison, native reproduction, and Kaggle runtime remain to be established. No previous measured results are claimed for the new code.
