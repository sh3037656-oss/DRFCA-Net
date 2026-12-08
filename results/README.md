# Results provenance

- `review6_8/`: original 2026-12-06 master GPU run. Native ablation, matched stress, external clipping, latency and hypothesis weights.
- `review6_7_repair/`: corrected OpenSR and CLRS identity run. Its native subset is **not** the full ablation campaign. Use its OpenSR and CLRS results instead of failed/incomplete original checks.
- `identity/`: archived input identities, not image data.

CSV files are copied unchanged from the exported ZIPs. They contain per-case and aggregate records, including adverse and inconclusive findings. Historical literature tables and earlier runs remain in the authors' original evidence archives; the release draft does not claim complete coverage of every historical manuscript table. Do not merge cohorts, treat two seed means as output ensembles, or interpret learned hypothesis weights as true-kernel estimates.

## Model label crosswalk

The proposed model is named **ReFINE** in the manuscript and current documentation. The archived CSV exports retain their original model labels. For interpretation and reporting, use this mapping; do not rewrite the source CSVs or change model grouping keys in the archived evaluation scripts.

| Archived CSV label | Manuscript model | Protocol / seed |
|---|---|---|
| `DRFCA Track H A` | ReFINE | Track H / A |
| `DRFCA Track H B` | ReFINE | Track H / B |
| `DRFCA Track N A` | ReFINE | Track N / A |
| `DRFCA Track N B` | ReFINE | Track N / B |

The public loader uses the `ReFINE` class and `fca` model kind. `GDRNetFCA` is a backwards-compatible alias, not a separate model. For the full models, the manifest IDs follow `track_h_fca_x{scale}_{seed}` or `track_n_fca_x{scale}_{seed}` (scales 2, 3, 4; seeds A, B). Baseline and ablation IDs retain their separate meanings. See [checkpoint manifest](../checkpoints/manifest.json) for exact paths and SHA256 digests. These are naming correspondences for the preserved implementation and results, not new experiments or modified scores.
