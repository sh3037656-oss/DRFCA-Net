# Model zoo

All 32 original checkpoint files are available in eight ZIP archives at [GitHub Release v1.0.0](https://github.com/sh3037656-oss/ReFINE/releases/tag/v1.0.0). Select the archive for the required scale and protocol using the [download table](../README.md#quick-start). Archive-level SHA256 digests are listed in [RELEASE_SHA256SUMS.txt](../RELEASE_SHA256SUMS.txt). The `manifest.json` contains model IDs, scale, path, exact SHA256 digest, byte size and source archive member.

| Protocol | Checkpoints | Count |
|---|---|---:|
| Track N | ×2/×3/×4: one GDRNet-R baseline plus two joint ReFINE seeds per scale | 9 |
| Track H | ×2/×3/×4: one GDRNet-R baseline plus two staged ReFINE seeds per scale | 9 |
| Ablation | ×4: seven adapter configurations, two seeds each; baseline reused | 14 |
| Total | Original checkpoint files (not 32 independent training runs) | 32 |

Download the required ZIP archive(s), then extract them into `checkpoints/` without adding an extra archive-name directory. Preserve the original `track_h/`, `track_n/`, and `ablation/` paths. For verification of all 32 checkpoints, download and extract all eight archives. From the repository root run:

```bash
python tools/verify_checkpoints.py --weights checkpoints --smoke
```

All 32 files passed local SHA256 verification, safe `weights_only=True` strict loading and finite CPU inference. The seven recovered files match their archived per-image evaluation SHA256 records (420 per checkpoint). The three ×4 Track N files additionally match the independent Review 6–8 expected hashes. Recovery audit: `../results/identity/joint_recovery_audit.json`.

Do not commit checkpoint binaries to ordinary Git history. The pretrained archives are hosted as separate GitHub Release assets. Public access does not grant unrestricted redistribution rights; see the [repository license and release status](../README.md#license-and-release-status). The archive preserves original bytes, including optimizer/resume metadata where present. Comparator weights are not included.
