# Frozen internal data partitions

Original CSV bytes retained. No imagery is included.

| Dataset | Train | Evaluation | Classes |
|---|---:|---:|---:|
| NWPU-RESISC45 | 2250 | 90 | 45 |
| CLRS | 1250 | 50 | 25 |

Each class has 50 training and 2 evaluation entries. The two training CSVs were recovered from the archived RCAN matched-comparison evidence, and their SHA256 values match the original DRFCA-Net joint-training contract exactly. The two evaluation CSVs supplied by the authors are byte-identical to the archived baseline evaluation manifests. No shared row identifiers or stored content hashes were found within either train/evaluation pair. The CLRS training identity rows also match the prior repair evidence. See `SPLIT_AUDIT.json` for exact hashes and limitations.

Paths are historical Kaggle paths; resolve them to your own mounted source and verify the original hashes. CLRS labels use numeric IDs; missing `label_name` values have intentionally been preserved. No new split has been generated. Designated development partitions are not included here. The original dataset files, joint pool/cache, immutable source revisions and complete retraining are not verified by this manifest check.
