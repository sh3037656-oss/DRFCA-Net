# Datasets and frozen protocols

| Dataset | Role | Frozen study partition |
|---|---|---|
| NWPU-RESISC45 | Training/internal | 2,250 train, 225 designated development, 90 evaluation |
| CLRS | Training/internal | 1,250 train, 125 designated development, 50 evaluation |
| ESA OpenSR-Test | Native evaluation only | 119 scene ROIs: NAIP 62, SPOT 9, Spain crops 28, Spain urban 20 |
| UC Merced Land Use | External evaluation only | 150 scenes, 21 classes, three D0–D2 conditions = 450 cases |

No dataset or derived LR/HR image tensors are redistributed here. Obtain original files from the respective providers and honor their licenses.

- NWPU and CLRS: use the original author-maintained Kaggle inputs and training identity records. The available `fast-123` checkpoint/evidence collection is at https://www.kaggle.com/datasets/sabbirhardworker/fast-123 . This is not asserted to be a complete original dataset mirror. Immutable original Kaggle dataset revisions are not established. Do not substitute arbitrary mirrors or create new splits and label them the original protocol.
- CLRS: the successful repair run used the six original named parquet shards under the mounted `grdnet-fca-x3` dataset. Exact training identity checks (1,250/1,250) are retained in results. Full-screening source reference: https://www.kaggle.com/datasets/sabbirhardworker/grdnet-fca-x3 . Access may require author permission.
- OpenSR: https://github.com/ESAOpenSR/opensr-test ; dataset repository https://huggingface.co/datasets/isp-uv-es/opensr-test . Package `opensr-test==1.3.3`; load `naip`, `spot`, `spain_crops`, `spain_urban`. L2A RGB band indexes [3,2,1], HRharm indexes [0,1,2]; reflectance normalization 10000. Use original masks and archived ROI identities; historical HR/mask hashes were unavailable. See original notebooks for the complete protocol.
- UC Merced: https://vision.ucmerced.edu/datasets/ ; pinned source https://huggingface.co/datasets/blanchon/UC_Merced/tree/b79f9bfb55cd7731306d583c3e072c8c010bac61 . Frozen manifest SHA256 `3138135a76312b60285c411d89ea86eab64e5d9d2e3f4e5adf8faf2cb6a64c94`.

HR images are 256×256 (mod-cropped to 255×255 at ×3). LR tile sizes for internal evaluation are 128, 85 and 64 at scales ×2/×3/×4. Designated development identities are incompletely documented; final-step checkpoint selection and prior access to internal evaluation scenes limit independence.

For overlap, CLRS and NWPU use exact decoded RGB SHA256 and 64-bit perceptual hashes with Hamming distance ≤4. The CLRS training identity check uses the archived dimension-prefixed RGB hash. The potential match UCM_029 is retained in the primary 150-scene evaluation; 149-scene sensitivity is reported separately. No geographic non-overlap is claimed.

## Frozen manifest recovery

The original 2,250 NWPU and 1,250 CLRS training manifests and 90/50 evaluation manifests are now included under [`data/manifests`](../data/manifests/README.md). Training CSV SHA256 values match the archived ReFINE joint-training contract; evaluation CSVs match the archived baseline manifests byte-for-byte. No shared stored identifiers or hashes were found within the respective train/evaluation pairs. This is a manifest-level check, not a new image-level audit. Designated development manifests remain unavailable in this update.
