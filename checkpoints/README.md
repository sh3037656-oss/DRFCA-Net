# Model zoo

All 32 original checkpoint files are available in the separately supplied `DRFCA-Net_Original_Checkpoints_32.zip`. The `manifest.json` contains model IDs, scale, path, exact SHA256 digest, byte size and source archive member.

| Protocol | Checkpoints | Count |
|---|---|---:|
| Track N | ×2/×3/×4: one GDRNet-R baseline plus two joint DRFCA-Net seeds per scale | 9 |
| Track H | ×2/×3/×4: one GDRNet-R baseline plus two staged DRFCA-Net seeds per scale | 9 |
| Ablation | ×4: seven adapter configurations, two seeds each; baseline reused | 14 |
| Total | Original checkpoint files (not 32 independent training runs) | 32 |

Extract the weights archive into this directory without renaming paths. From the repository root run:

```bash
python tools/verify_checkpoints.py --weights checkpoints --smoke
```

All 32 files passed local SHA256 verification, safe `weights_only=True` strict loading and finite CPU inference. The seven recovered files match their archived per-image evaluation SHA256 records (420 per checkpoint). The three ×4 Track N files additionally match the independent Review 6–8 expected hashes. Recovery audit: `../results/identity/joint_recovery_audit.json`.

Do not commit checkpoint binaries to ordinary Git history. After author and licensing approval, use a separate GitHub Release asset or approved archival host and publish a stable URL. The archive preserves original bytes, including optimizer/resume metadata where present. Comparator weights are not included.
