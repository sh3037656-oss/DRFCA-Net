# Release and reproducibility checklist

## Technical status

- [x] Public repository created: [https://github.com/sh3037656-oss/DRFCA-Net](https://github.com/sh3037656-oss/DRFCA-Net).
- [x] Repository snapshot contains the source, a single root README, architecture, results, frozen split manifests and CPU workflow.
- [x] Release v1.0.0 published, as shown by the repository owner; eight checkpoint archives are linked in the README and model zoo.
- [x] All 32 original local checkpoint files match the pinned SHA-256 identities and passed strict loading and finite CPU inference.
- [x] The eight original local release ZIPs pass archive integrity checks; their SHA-256 values are recorded separately.
- [x] GitHub Actions CPU smoke tests passed (three workflow runs visible in the owner's screenshot).
- [x] Original NWPU/CLRS training and evaluation manifests recovered (3,500 training and 140 evaluation entries); original source hashes verified.
- [ ] Independently download the eight published release assets and verify their archive digests against `checkpoints/RELEASE_SHA256SUMS.txt`.
- [ ] Apply the documentation patch and verify the final source snapshot against `SHA256SUMS.txt` (excluding the checksum file itself).

## Permissions and manuscript metadata

- [ ] Confirm all authors agree to authorship, public release and distribution of code, weights, dataset-derived tables, hashes and figures. Public visibility does not establish a reuse license.
- [ ] Review third-party code and weight licenses, and add an author-approved license. Do not assume FAHRNet's MIT license.
- [ ] Confirm the corresponding-author contact; do not publish an unverified email, DOI, acceptance status or affiliation.
- [ ] Keep private training/evaluation notebooks and original dataset imagery/tensors outside the public repository unless distribution rights are established.
- [ ] Review the original private notebooks and restore prerequisites before claiming complete retraining or end-to-end reproduction. Development manifests and some comparator checkpoints remain unavailable in this public snapshot.
- [ ] Insert the actual repository and release URLs into the manuscript Data Availability Statement, subject to author approval. Update citation metadata after publication.
