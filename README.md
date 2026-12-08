# ReFINE
[![CPU model smoke tests](https://github.com/sh3037656-oss/ReFINE/actions/workflows/smoke.yml/badge.svg)](https://github.com/sh3037656-oss/ReFINE/actions/workflows/smoke.yml)

**Degradation-guided residual correction for blind remote sensing image super-resolution**

> Research code and reproducibility package — manuscript in preparation for submission. No publication, DOI, or acceptance is claimed.

[Md Sabbir Hossain](https://orcid.org/0009-0001-7859-6735) · [Md Raiyan Mahmud](https://orcid.org/0009-0007-9197-1599) · [Kalol Roy](https://orcid.org/0009-0002-3927-5290) · [Md Khalid Hasan Sakib](https://orcid.org/0009-0001-0839-9496) · [Dristi Datta](https://orcid.org/0000-0002-9426-9750)

[Method](#method) · [Quick start](#quick-start) · [Results](#representative-results) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Model zoo](checkpoints/README.md) · [Citation](#citation)

![ReFINE architecture](assets/architecture.png)

## Method

ReFINE augments GDRNet-R, a local GDRNet-inspired backbone, with a Forward-Consistency Adapter (FCA). Eight fixed Gaussian hypotheses project a preliminary HR reconstruction into the LR domain. Degradation-conditioned weighting, residual and disagreement evidence, and bounded feature modulation guide a compact additive correction. The hypotheses are not estimates of the true physical kernel. Training uses RGB L1 reconstruction, not an auxiliary forward-consistency loss.

- **Scales:** ×2, ×3 and ×4; separate archived implementations.
- **Track N:** joint end-to-end training; 18,667 optimizer updates.
- **Track H:** staged training; backbone 18,667 updates, followed by 3,111 adapter-only updates (16.7% additional updates).
- **Evaluation:** synthetic blur/noise, native Sentinel-2 RGB, external UC Merced, controlled ablations, clipping, trustworthiness and input-size-dependent latency.

**Implementation and archival naming.** The proposed model is implemented by the scale-specific `ReFINE` class (`src/gdrnet_fca_model*_v1.py`). The loader uses `ReFINE` for the `fca` model kind; `GDRNetR` is the paired backbone. `GDRNetFCA` is retained solely as a backwards-compatible alias for archived scripts. The class-name change does not alter layers, parameters or state-dictionary keys. The original source hashes in `docs/SOURCE_SHA256.json` are retained as archival provenance; `SHA256SUMS.txt` records the current repository files. Archived experiment labels beginning with `DRFCA`, original checkpoint IDs and archive filenames are retained for traceability and compatibility with the recorded hashes and evaluation scripts. See [results provenance](results/README.md#model-label-crosswalk) for the exact label mapping.

## Quick start

Python 3.11 or newer is recommended for the standalone inference interface. Install a suitable PyTorch CPU or CUDA wheel, then install the dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Download the checkpoint archives from [v1.0.0 — Pretrained Models](https://github.com/sh3037656-oss/ReFINE/releases/tag/v1.0.0). Choose the required scale and protocol; there is no need to download all eight archives for single-model inference.

| Protocol | Scale / seed | Files | Archive |
|---|---|---:|---|
| Track N | ×2 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_N_x2.zip) |
| Track N | ×3 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_N_x3.zip) |
| Track N | ×4 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_N_x4.zip) |
| Track H | ×2 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_H_x2.zip) |
| Track H | ×3 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_H_x3.zip) |
| Track H | ×4 | 3 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Track_H_x4.zip) |
| Ablation | ×4, Seed A | 7 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Ablation_Seed_A.zip) |
| Ablation | ×4, Seed B | 7 | [Download](https://github.com/sh3037656-oss/ReFINE/releases/download/v1.0.0/ReFINE_Checkpoints_Ablation_Seed_B.zip) |

The eight archives contain 32 original checkpoint files: nine Track N, nine Track H, and fourteen ablation checkpoints. All 32 original files passed local SHA256 verification, strict loading and finite CPU inference. Extract each selected archive into `checkpoints/`, preserving its `track_h/`, `track_n/` or `ablation/` paths. Do not add an extra archive-name directory. Archive-level SHA-256 digests are in [RELEASE_SHA256SUMS.txt](RELEASE_SHA256SUMS.txt); see the [model zoo](checkpoints/README.md) for verification commands. To verify all 32 checkpoints, extract all eight archives and run:

```bash
python tools/verify_checkpoints.py --weights checkpoints --smoke
```

Run ×4 RGB inference on your own image:

```bash
python infer.py --input input.png --output outputs/sr.png \
  --model track_h_fca_x4_A --weights checkpoints --device cpu
```

Use `--device cuda` if CUDA is available. Model IDs and exact hashes are listed in [manifest.json](checkpoints/manifest.json). The CLI converts an ordinary 8-bit image to RGB in [0,1], runs FP32 inference, and clips the saved output. It does **not** implement native satellite normalization, ROI masking or benchmark scoring. For native multispectral inputs, use the documented evaluation protocol. The standalone example notebook is [Inference_Quickstart.ipynb](notebooks/Inference_Quickstart.ipynb).

## Representative results

These are protocol-specific archived results, not a claim of state-of-the-art superiority. Proposed results are means of two seed-level metrics, not output-image ensembles. Confidence intervals are conditional on the evaluated checkpoints.

| Evaluation | Metric | Paired backbone | Proposed | Difference |
|---|---|---:|---:|---:|
| Matched stress, Track N (2,160 LR cases) | Clipped PSNR-Y | 27.3215 | 27.5062 | +0.1847 dB |
| Matched stress, Track H (2,160 LR cases) | Clipped PSNR-Y | 27.2883 | 27.5528 | +0.2645 dB |
| Native Sentinel-2, Track H (119 scenes) | PSNR-RGB | 35.8256 | 36.1076 | +0.2820 dB |
| UC Merced, Track H (150 scenes, 450 cases) | Clipped PSNR-Y | — | — | +0.4513 dB |

The newly locked stress cohort is distinct from the historical stress cohort. Full raw and clipped scores, condition-specific summaries and paired intervals are retained in [`results/`](results/README.md).

### Native trustworthiness

RGB-only OpenSR v1.3.3 evaluation (119 scenes):

| Metric | Bicubic | GDRNet-R | Proposed |
|---|---:|---:|---:|
| Reflectance | 0.002385 | 0.002868 | 0.001778 |
| Spectral | 0.547331 | 1.213223 | 0.926684 |
| Hallucination | 0.042600 | 0.133682 | 0.125597 |
| Improvement | 0.050310 | 0.161272 | 0.167212 |

The proposed model improves selected trustworthiness measures relative to its backbone, but does not dominate Bicubic. Native PSNR advantage over Bicubic is statistically inconclusive; MAE is slightly higher. This is an RGB-only application of the official metric package, not a full RGB-NIR benchmark.

### Model size and latency

| Scale | GDRNet-R parameters | ReFINE parameters |
|---|---:|---:|
| ×2 | 1,467,724 | 1,521,920 |
| ×3 | 1,476,379 | 1,539,230 |
| ×4 | 1,488,496 | 1,563,464 |

| LR tile | GDRNet-R | Proposed (mean of seed medians) |
|---|---:|---:|
| 64 × 64 | 8.97 ms | 14.40 ms |
| 128 × 128 | 15.54 ms | 40.03 ms |
| 256 × 256 | 62.27 ms | 174.92 ms |

![Latency scaling](assets/latency.svg)

Tesla T4, FP32, batch 1, fresh processes, 12 warmups and 80 synchronized measurements. Parameter-efficient does not mean low latency at large tile sizes.

## Repository layout

```text
src/          Original scale-specific model and degradation source
infer.py      SHA-verified single-image inference
notebooks/    Portable inference quickstart
tests/        Shape, parameter-count, initialization smoke tests
tools/        Checkpoint and integrity verification
checkpoints/  Model zoo and original SHA256 manifest
data/         Original frozen train/evaluation manifests
results/      Audited CSVs and identity manifests
assets/       Architecture and performance figures
docs/         Dataset protocols, release checklist and reproducibility guide
.github/      CPU test workflow
```

## Datasets and limitations

Raw imagery is not redistributed. The original training and evaluation CSVs (3,500 training and 140 evaluation entries) are included in [data/manifests](data/manifests/README.md), with contract-matched hashes. See [dataset instructions](docs/DATASETS.md). The frozen partitions, source versions where recorded, clipping policies and known provenance limits must be preserved. Native ablation indicates only a small incremental benefit of forward evidence (~0.00545 dB), and some simplified variants perform slightly better. The two-seed results share a staged backbone; uncertainty across independent retraining is not established. Geographic independence is not proved by image-hash screening.

## Citation

Use [CITATION.cff](CITATION.cff) for the research software draft. The manuscript is not yet assigned a verified DOI or publication date. Replace this metadata with the final bibliographic record after publication. Original GDRNet, other comparison methods and OpenSR should also be cited when reused; see [attribution](docs/ATTRIBUTION.md).

## License and release status

The repository and [v1.0.0 checkpoint release](https://github.com/sh3037656-oss/ReFINE/releases/tag/v1.0.0) are research resources accompanying a manuscript in preparation. No open-source license is currently specified; public access does not grant unrestricted permission to reuse or redistribute the code or weights. Contact the authors about permissions. No MIT license has been assumed from FAHRNet. See [release checklist](docs/RELEASE_CHECKLIST.md). Original Kaggle training and full evaluation notebooks are retained in the separate private reproducibility bundle pending redistribution review; they are not claimed to be standalone retraining scripts.
