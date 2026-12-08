# Reproducibility

## Levels of verification

1. CPU smoke tests verify shapes, counts and zero-initialized correction. All 32 supplied archival checkpoints were SHA256 checked and loaded using `weights_only=True`, with strict tensor key matching and finite output. The GitHub Actions workflow also passed for the initial main and v1.0.0 runs and the README update, as shown in the repository owner’s Actions screenshot. These are smoke tests, not a rerun of the GPU benchmark. Archive-level checksums are provided in [`RELEASE_SHA256SUMS.txt`](RELEASE_SHA256SUMS.txt); the remote release assets have not been independently downloaded for byte-level verification.
2. `results/` contains exact exported CSVs from the executed GPU campaigns. The repair run supersedes the unsuccessful initial OpenSR configuration and incomplete CLRS identity check, not the full native ablation or latency outputs.
3. Full evaluation requires the original private reproducibility archive (two exact Kaggle notebook sources with outputs cleared), original pinned checkpoint files, original locked synthetic tensors (`DRFCA_R1_R2_PAPER_EVIDENCE(1).zip`), and mounted datasets. The user retains that input archive. It is not redistributed because it contains source-dataset-derived image tensors.

## Kaggle evaluation

Use T4 GPU, internet enabled, FP32; mount original `fast-123`, ablation backup, Track N joint datasets and the optional original comparator checkpoints. Run `DRFCA_Review_6_8_Master_Evaluation_Kaggle.ipynb` and then `DRFCA_R6_R7_Targeted_Repair_Kaggle.ipynb`. The master originally used a rejected spectral metric key; the repair uses `sad` and the correct training hash convention. The archived notebooks automatically inventory files and enforce expected checkpoint hashes. Missing files must be reported, not approximated. Original source contains third-party comparator modules and must be approved before public upload.

The eight archives listed in [release v1.0.0](https://github.com/sh3037656-oss/ReFINE/releases/tag/v1.0.0) together preserve the 32 original checkpoint files for all three scales of Track N and Track H, plus the 14 ablation variants. The three recovered Track N ×4 files match the independent Kaggle evaluation SHA256 registry. The additional ×2/×3 baselines and ×3 joint seeds match their archived per-image evaluation records. The recovery audit is in `results/identity/joint_recovery_audit.json`. Optional comparator weights are not redistributed. Their hashes are recorded in `results/review6_8/EXPECTED_CHECKPOINT_SHA256.json`.

## Statistical and timing protocols

The scene is the resampling unit for paired statistics: seed metric means first, then scene contrasts; 12,000 percentile bootstrap draws. Metrics are conditional on fixed checkpoints. Track N synthetic LR hashes correspond to the new locked cohort, not historical stress inputs. Distinguish raw/clipped PSNR-Y from native PSNR-RGB. The full source preserves original image operators and data normalization.

GPU timing: Tesla T4, FP32, batch 1, input sizes 64/128/256, 12 warmups, 80 synchronized measurements, fresh process per model/size, host-to-device transfer excluded. The run environment is recorded in the original JSON. Local CPU version is not equivalent.

## Training provenance

The private bundle includes archived baseline, joint and staged training scripts and training/evaluation notebooks (outputs cleared where valid). They retain Kaggle path assumptions and require original contracts, training partitions and prerequisite artifacts. They have not been re-executed as a complete training pipeline. Do not claim one-command retraining or identical full reproduction until the missing dependencies and permissions are resolved. Train from scratch only as a separately identified experiment.

## Recovered split manifests

The four original training/evaluation CSVs are now available under [`data/manifests`](../data/manifests/README.md), including a SHA256 and identity audit. The two training manifests match the original joint-training contract. Complete training-pool artifacts and designated development manifests are not supplied by this update; the full training pipeline has not been rerun.


**Naming:** The manuscript uses ReFINE. Original notebook filenames and experimental labels are kept exactly as archived so that existing paths, model selectors and recorded evidence remain traceable. See the model-label crosswalk in the results documentation.
