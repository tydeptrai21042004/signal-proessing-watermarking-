# Joint integer-conic feasibility refinement

This is a research patch against the uploaded source commit `4cfdaa7ea5af`. It retains the earlier tested CI-JCSP code and adds a last-resort spatial–spectral solver. The public decoder, 4096-bit payload, and per-image PSNR floor are unchanged. No mode marker, host-derived decoder key or budget relaxation is introduced.

## Algorithm and scope

For fixed parity-compatible cells, a positive scale floor and guards, `spectral_project` replaces only the designated carrier and reference banks by their numerical safe-cone projection. It preserves all unused Fourier coefficients of the current iterate. For each band, the cone solution clips the carrier magnitudes to the scale-dependent interval and projects reference magnitudes onto the nonnegative simplex with the prescribed mean. When the unconstrained scale minimizer falls below the positive scale floor, the constrained minimizer is at the floor. The phase at zero magnitude is chosen deterministically by the encoder. The image-domain stage uses the exact per-pixel integer sum cost and the priced proximal allocation in `integer_projection.py`, respecting RGB headroom and the hard host-to-output SSE budget. The reflected iteration feeds back the difference between a budget-feasible integer field and the spectral projection. It is a bounded heuristic, not an exact projection onto the global discrete budget set, and is not a proof of convergence.

The ordinary conic path is unchanged from the certified revision. Only if the normal and direct-cone repair paths fail does the new branch run. All returned adaptive proposal images pass both the exact and deployed public decoders and the same RGB SSE budget. On success of the new branch, the realized spectrum is used as the diagnostic target; `spectral_energy_kind=realized_achromatic` differentiates its energy from the continuous-target energy of other paths. No fixed-reference distortion-saving statistic is claimed for the new branch. The free-frequency-disabled ablation uses identical decoding and disables only this last branch. All failure records remain failures; they are never assigned zero BER or omitted from failure-aware metrics.

## Newly executed tests

`validation/joint/pilot.csv` is a paired local pilot, 56 attempts (28 host/budget pairs times two configurations), with a frozen historical public decoder, balanced payload seed 42 and seven attacks. Lossless PNG round-trip, exact clean recovery and actual RGB SSE were verified for every completed case. These bundled images have been examined in earlier experiments, so the results are not independent test-set evidence. Timing includes some cold compilation and is not a fair runtime ranking.

| Group | Certified repair without free-frequency stage | With stage |
|---|---:|---:|
| 12 natural hosts, 50.2 dB | 12/12 | 12/12 |
| 12 natural hosts, 54 dB | 6/12 | 7/12 |
| 4 pathological hosts, 50.2 dB | 0/4 | 0/4 |
| Overall | 18/28 | 19/28 |

All 12 ordinary natural cases have identical measured PSNR and attack BER/NC under the two configurations: mean PSNR 50.638398, single BER 0.333743, NC 0.667006. Pepper at 54 dB is newly rescued in three joint iterations: RGB SSE 203511, PSNR 54.001536, zero clean BER and single-attack NC 0.601798. Local total embedding time for that case is 1412 ms; failed difficult cases can take over 15 seconds. There is no claim of faster fallback, stronger attack robustness, or universal feasibility. Unit tests check positive scale floor and preservation of unused frequencies and parity.

## Required external regression and release gate

```bash
python scripts/reproduce_embedding_failures.py --data-dir benchmark_data_fast --output embedding_regression.csv
python scripts/reproduce_embedding_failures.py --data-dir benchmark_data_fast --output historical_embedding_regression.csv --all-original
```

The historical list is copied from the original Kaggle result manifest. Source-file and normalized-pixel hashes are verified; payloads are reconstructed from the same unchanged deterministic seed/assignment and bundled logo files. Payload hashes are recorded. The frozen historical decoder parameters are unchanged; integer correction and both repair stages are enabled. The original DIV2K/COCO pixels were not available locally. The fast protocol runs the six and 64-case checks automatically for seed 42 and the audit requires all 64 historical embeddings to succeed, plus the new calibrated main-track certificate. Use a fresh result directory. Both regression files are exported in the result ZIP. These are regression tests, not independent confirmation. The other reviewer tracks remain in place.

## Unresolved scientific work

The 100% original dataset embedding gate, independent test set, stronger NC under rotation/crop/shear, genuine journey-specific optimization beyond selection, lower end-to-end compute time, and faithful native-paper baseline reproduction still require further evidence. The baseline registry retains one distinct source per method; it does not certify that the common-capacity adaptations reproduce every original paper (especially Hamidi DFT-DCT). Historical baseline and operation smoke tests are preserved as historical evidence only. No novelty or all-metric superiority is asserted. Do not replace manuscript results with these pilot numbers.
