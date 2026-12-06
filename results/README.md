# Results provenance

- `review6_8/`: original 2026-12-06 master GPU run. Native ablation, matched stress, external clipping, latency and hypothesis weights.
- `review6_7_repair/`: corrected OpenSR and CLRS identity run. Its native subset is **not** the full ablation campaign. Use its OpenSR and CLRS results instead of failed/incomplete original checks.
- `identity/`: archived input identities, not image data.

CSV files are copied unchanged from the exported ZIPs. They contain per-case and aggregate records, including adverse and inconclusive findings. Historical literature tables and earlier runs remain in the authors' original evidence archives; the release draft does not claim complete coverage of every historical manuscript table. Do not merge cohorts, treat two seed means as output ensembles, or interpret learned hypothesis weights as true-kernel estimates.
