# Safe-Set Projection Watermarking under Ordered Processing Chains

Reference implementation and benchmark for the paper

> U. Nguyen, K. H. Tran, B. T. Dang, *Evaluating Blind Image Watermarking under Ordered Processing Chains with Safe-Set Projection*, Signal Processing: Image Communication (under revision, manuscript IMAGE-D-26-01925).

The repository contains:

1. **The proposed watermarking method.** It is a blind, keyed watermark. Each low-frequency block-DCT carrier is moved by the minimum distance into a parity safe set, the change is synthesized with minimum RGB energy, and a registration-based extractor undoes geometric and photometric changes before the bits are decided.
2. **An evaluation protocol for ordered processing chains.** Each test case is an ordered chain of operations, together with its processing agent, extractor information and required task. The image is recorded after every stage.
3. **A benchmark** that compares the proposed method with seven re-implemented baselines under 60 individual attacks and 24 ordered workflows.

The evaluated revision is `3ecf37cc848a`. In the code, the proposed method is registered as `proposal`, its algorithm identity is `ja_spssp_v2`, and `ja_pssp` is kept as a command-line alias.

---

## Contents

- [Installation](#installation)
- [Quick check](#quick-check)
- [Reproducing the benchmark](#reproducing-the-benchmark)
- [Method parameters](#method-parameters)
- [Watermark extractor parameters](#watermark-extractor-parameters)
- [Baselines](#baselines)
- [Data and protocol](#data-and-protocol)
- [Outputs](#outputs)
- [Regenerating the paper figures](#regenerating-the-paper-figures)
- [Repository layout](#repository-layout)
- [Scope and limitations](#scope-and-limitations)
- [Citation](#citation)

---

## Installation

You need Python 3.10 or newer. The screenshot and document workflows use Chromium (through Playwright) and PyMuPDF.

```bash
git clone https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git
cd signal-proessing-watermarking-
python -m pip install -e .
python -m playwright install --with-deps chromium
```

## Quick check

These commands run the unit tests for the method and the baseline equations, then a small local benchmark. They do not download the DIV2K or COCO images.

```bash
python -m unittest discover -s tests -p 'test_ja_spssp_release.py' -v
python -m unittest discover -s tests -p 'test_literature_adapters.py' -v
python scripts/run_experiments.py --config configs/local_check.json
```

To smoke-test all 60 individual attacks, all 24 workflows and all eight methods on one host:

```bash
python scripts/validate_release.py --output validation/local
```

## Reproducing the benchmark

```bash
python scripts/run_experiments.py \
    --config configs/benchmark.json \
    --data-dir benchmark_data \
    --output benchmark_results \
    --workers 4 --download --resume --export-zip
```

- `--download` fetches the DIV2K and COCO validation images and writes a hashed manifest.
- `--resume` continues an interrupted run. Always use a **new output directory** for a different code revision or configuration: the runner refuses to mix results from different code or parameter identities.
- `--export-zip` packages all result tables, figures and metadata.

The run executes these stages in order:

| Stage | What it does |
|---|---|
| `prepare`, `calibrate` | Download data; calibrate every method on the development images |
| `normal`, `operational` | Main benchmark: 60 individual attacks and 24 workflows |
| `detection`, `low-fpr` | False-positive calibration and detection on unwatermarked images |
| `matched`, `source-parameters` | Distortion-matched (35–50 dB) and source-parameter comparisons |
| `ablation`, `hyperparameters` | Component ablations; period and half-width sweeps |
| `order-effects`, `security` | Reversed-order operation pairs; key-security scenarios |
| `mathematics`, `mechanism` | Margin and energy audits of the realized embeddings |
| `runtime`, `reviewer-supplement`, `report` | Timing, random payloads and point-QIM control, final report |

Use `--mode fast --track all` for the full protocol, or `--mode full --track <name>` to run a single track.

## Method parameters

| Parameter | Value |
|---|---|
| Host normalization | 512 × 512 RGB |
| Luminance | v = √3 ℓᵀx, with ℓ = (0.299, 0.587, 0.114) |
| Transform | Orthonormal 2-D DCT on 16 × 16 blocks |
| Carriers | 4 non-DC coefficients per block (smallest k₁² + k₂²), 4096 in total |
| Payload | 4096 bits (64 × 64 binary watermark) |
| Period Δ | 25.224 (calibrated on the development images to a mean PSNR of 50 dB) |
| Safe-set half-width h | 0.1 (decision margin (1/2 − h)Δ = 10.09) |
| Integer correction passes | 3 |
| Key and nonce | 256-bit key, 128-bit asset nonce; dither and mask derived with domain-separated HMAC-SHA256 |

**Key handling.** Benchmark runs use a reproducible research key, which is public by design, and deterministic per-asset nonces. For any real use, set your own secret key and use random nonces:

```bash
export PSSP_SECRET_KEY_HEX=<64 hex characters>
```

The research key is **not** a secret and must not be used to protect content.

## Watermark extractor parameters

The extractor scores each geometric hypothesis G with a weighted phase coherence:

```
C(G, a, η) = Σ w_i cos(2π q_i(G, a, η)) / Σ w_i − λ_c (1 − c_G) − λ_η |η|
q_i(G, a, η) = z_i(G) / (a Δ exp(−η r_i)) − u_i
w_i = (1 + z_i(G)² / (30 Δ)²)⁻¹
```

Here c_G is the fraction of blocks that remain inside the image, and r_i ∈ [0, 1] is the normalized squared frequency radius of carrier i. The same search and thresholds are used for watermarked, unwatermarked and wrong-key inputs.

| Quantity | Value |
|---|---|
| Coverage penalty λ_c | 0.04 |
| Attenuation penalty λ_η | 0.12 |
| Gain grid | 0.75 to 1.45, step 0.01 |
| Crop–resize scales | isotropic 1.015–1.30 (step 0.015); anisotropic 1.025–1.825 (step 0.025) |
| Rotation | ±3°, step 0.5° |
| Shear | ±0.035, step 0.005 |
| Translation | integer shifts in [−12, 12]² |
| Lock threshold τ_lock | 0.48 (no further search once reached) |
| Crop acceptance | score ≥ max(τ_min, C₀ + 0.02), τ_min = 0.075 |
| Affine acceptance | training and validation scores > max(τ_val, C* + γ), τ_val = 0.15, γ = 0.035 |
| Photometric acceptance | refined score ≥ τ_η = 0.055, otherwise (a, η) = (1, 0) |
| Screening blocks | 96 sampled blocks on one checkerboard half |

The search runs in stages and stops at the first accepted hypothesis:

1. identity and resolution change;
2. crop–resize;
3. rotation, shear and translation, where a candidate is fitted on even checkerboard blocks and validated on odd blocks;
4. photometric refinement, for centered scalings only.

See `watermark_pipeline/benchmark/canonical_receiver.py`.

## Baselines

Each baseline is re-implemented from a single source publication at the common 4096-bit payload. Each passes an equation-level unit test of its source embedding rule (`tests/test_literature_adapters.py`). They are **not** certified reproductions of the published numerical tables.

| Name | Source | Extraction |
|---|---|---|
| DC-DM | Chen & Wornell, IEEE TIT 2001 | Blind |
| HESS-NHA | Nha et al., Appl. Intell. 2023 | Blind |
| CAMD-QIM | Mao et al., IEEE TIFS 2024 | Semi-blind |
| Hahn-DM | Elbatawy et al., Sci. Rep. 2026 | Blind |
| Entropy-LQIM | Liu et al., Entropy 2018 | Semi-blind |
| Interblock-DCT | Zhu et al., Electronics 2023 | Blind |
| Hamidi DFT-DCT | Hamidi et al., Multimed. Tools Appl. 2018 | Blind |

Source sections, adapter defaults and calibrated parameters are listed in `docs/baseline_references.md` and in the exported `baseline_calibration.json`.

## Data and protocol

| Item | Content |
|---|---|
| Test hosts | 32: 12 standard images in `data/host/` (Lenna excluded), 10 DIV2K and 10 COCO validation images |
| Development hosts | 20 disjoint DIV2K/COCO images, used only for calibration |
| Watermarks | Two 64 × 64 binary images in `data/watermark/` (W₁, W₂); 3 random payloads in a supplementary experiment |
| Individual attacks | 60, in five groups: compression, noise, filtering, geometric, photometric |
| Ordered workflows | 24, in eight families: Messaging, Publishing, Web preview, Screenshot, Document, Editing, Forwarding, Cross-format |
| Negative images | Up to 4000 calibration and 4000 test unwatermarked images for false-positive evaluation |

The workflows are local, reproducible models of platform and user processing. They use real codec round trips (JPEG, JPEG2000, WebP), Chromium rendering and PyMuPDF rasterization. They are **not** captures from real platforms. See `docs/operations.md` for every operation and its parameters.

## Outputs

The main files in the result directory are:

| File | Content |
|---|---|
| `summary.csv`, `family_summary.csv` | Mean BER, NC, centered NCC and recovery rate per method, track and family |
| `all_cases.csv`, `bit_level/predictions.csv` | Case-level results and extracted bits |
| `journey_stages.csv` | BER after every stage of every chain |
| `rank_agreement.csv`, `paired_tests.csv`, `ber_host_bootstrap.csv` | Kendall τ, paired Wilcoxon tests, host-level bootstrap intervals |
| `distortion_matched.csv`, `matched_*/` | Distortion-matched comparison at 35, 40, 45 and 50 dB |
| `low_fpr/`, `detection_results.csv`, `wrong_message_scores.csv` | False-positive calibration and wrong-message tests |
| `security_cases.csv` | Wrong key, forgery, replay, overwrite and collusion |
| `ablation/`, `hyperparameters/`, `order_effects/` | Ablation, sensitivity and order-reversal studies |
| `mathematical_validation.csv`, `reviewer_supplement/margin_distributions.csv` | Realized margins and projection audits |
| `runtime_breakdown.csv`, `sequential_runtime_summary.csv` | Embedding and extraction times |
| `pipeline_status.json`, `coverage.csv`, `failures.csv` | Completion status; check these before using any result |

## Regenerating the paper figures

The stage-wise chain figure and the noise-margin figure are generated from the result tables without running any new experiment:

```bash
python scripts/make_revision_figures.py --results benchmark_results/paper_results --out figures
```

This writes `fig_stagewise_chains.pdf`, `fig_noise_margin_prediction.pdf` and `noise_margin_prediction.json` (predicted and measured BER). The other figures are exported by `paper_export.py`.

## Repository layout

```
watermark_pipeline/
  benchmark/
    active_proposal.py      proposed method: keys, nonce, embedding, extraction
    ja_pssp.py              safe-set projection and minimum-energy synthesis
    canonical_receiver.py   registration-based watermark extractor
    attacks.py, workflows.py individual attacks and ordered workflows
    runner.py               benchmark orchestration
  baselines/                re-implemented comparison methods
  shared/                   I/O and metrics
scripts/                    entry points (run_experiments.py, validate_release.py, figures)
configs/                    benchmark and local-check configurations
data/                       bundled test images and watermarks
docs/                       method, operations, baseline references, reproducibility
tests/                      unit and integration tests
```

Files named `APPLY_*.md` and `*_MANIFEST.json`, and `validation/historical/`, document earlier development versions, including the public-parameter method of the first submission. They are kept for traceability only and do not describe the current method.

## Scope and limitations

- The method is keyed, but it is a research watermark and not a cryptographic authentication scheme.
- The ordered workflows are local models of platform processing, not measured platform traces.
- Baselines are paper-guided re-implementations at a common payload, not certified reproductions.
- Extraction after strong geometric changes takes about 1 s on a CPU, because of the bounded geometric search.

## Citation

If you use this code, please cite the paper above and the evaluated revision `3ecf37cc848a`.

## License and image rights

The repository does not yet include a software license. Bundled standard test images remain subject to their original terms. DIV2K and COCO images are downloaded from their official sources and are not redistributed.
