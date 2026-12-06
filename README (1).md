# Model zoo

The eight downloadable archives for the 32 original checkpoint files are listed in [GitHub Release v1.0.0](https://github.com/sh3037656-oss/DRFCA-Net/releases/tag/v1.0.0). The `manifest.json` contains model IDs, scale, path, exact SHA256 digest, byte size and source archive member.

| Protocol | Checkpoints | Count |
|---|---|---:|
| Track N | ×2/×3/×4: one GDRNet-R baseline plus two joint DRFCA-Net seeds per scale | 9 |
| Track H | ×2/×3/×4: one GDRNet-R baseline plus two staged DRFCA-Net seeds per scale | 9 |
| Ablation | ×4: seven adapter configurations, two seeds each; baseline reused | 14 |
| Total | Original checkpoint files (not 32 independent training runs) | 32 |

## Download and verify

Download the required ZIPs from the release, or use the links below. Choose only the scale and protocol required for inference.

| Release asset | Checkpoints | Size (MiB) |
|---|---:|---:|
| [DRFCA_Checkpoints_Ablation_Seed_A.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Ablation_Seed_A.zip) | 7 | 42.63 |
| [DRFCA_Checkpoints_Ablation_Seed_B.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Ablation_Seed_B.zip) | 7 | 42.63 |
| [DRFCA_Checkpoints_Track_H_x2.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_H_x2.zip) | 3 | 27.37 |
| [DRFCA_Checkpoints_Track_H_x3.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_H_x3.zip) | 3 | 27.70 |
| [DRFCA_Checkpoints_Track_H_x4.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_H_x4.zip) | 3 | 28.16 |
| [DRFCA_Checkpoints_Track_N_x2.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_N_x2.zip) | 3 | 48.13 |
| [DRFCA_Checkpoints_Track_N_x3.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_N_x3.zip) | 3 | 48.80 |
| [DRFCA_Checkpoints_Track_N_x4.zip](https://github.com/sh3037656-oss/DRFCA-Net/releases/download/v1.0.0/DRFCA_Checkpoints_Track_N_x4.zip) | 3 | 49.41 |

The exact original archive digests are in [RELEASE_SHA256SUMS.txt](RELEASE_SHA256SUMS.txt). To verify all eight downloaded ZIPs on Linux/macOS with GNU coreutils (or Git Bash on Windows), copy that checksum file into the download directory and run:

```bash
sha256sum -c RELEASE_SHA256SUMS.txt
```

For a single file on Windows PowerShell, use `Get-FileHash -Algorithm SHA256 -Path "DRFCA_Checkpoints_Track_H_x4.zip"` and compare with the corresponding entry. The published copies should match these original local digests; remote downloads have not been independently byte-verified in this audit.

Extract each selected archive into this directory without renaming paths or adding an extra archive-name folder. From the repository root, after extracting **all eight** archives, run:

```bash
python tools/verify_checkpoints.py --weights checkpoints --smoke
```

All 32 files passed local SHA256 verification, safe `weights_only=True` strict loading and finite CPU inference. The seven recovered files match their archived per-image evaluation SHA256 records (420 per checkpoint). The three ×4 Track N files additionally match the independent Review 6–8 expected hashes. Recovery audit: `../results/identity/joint_recovery_audit.json`.

Do not commit checkpoint binaries to ordinary Git history. The published v1.0.0 release provides separate assets; confirm all applicable distribution permissions before reuse or redistribution. The archive preserves original bytes, including optimizer/resume metadata where present. Comparator weights are not included.

For single-model inference with only the selected archive, `infer.py` verifies the chosen checkpoint hash before loading. The all-model verification command above expects all 32 files.
