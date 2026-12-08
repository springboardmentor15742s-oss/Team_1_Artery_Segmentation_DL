# Dataset notes: ImageCAS-X

Status: to be verified by the group. Fill in the "Confirmed" column after reading the dataset's README.

| Item | Expected | Confirmed |
|---|---|---|
| Source | ImageCAS-X (2026), built on ImageCAS CCTA volumes | |
| Scans | 800 | |
| Volume format | NIfTI (.nii.gz) | |
| Labels | Voxel-wise lumen and coronary segments | |
| Extras | Centerlines, meshes, dominance, image quality, CHD descriptor, pretrained weights for 6 methods | |
| Licence and citation | Read before use | |
| Official splits | Check; use them if provided | |
| Stenosis lesion labels | Not described; stenosis will be derived | |

Access: the repository link supplied (github.com/kitbransby/ImageCAS-X) returned 404 when fetched during planning and the paper is under review. Confirm access and terms first.

## EDA checklist (ML team, in `ml/notebooks/`)

- Volumes: shape and voxel spacing distributions, HU range, orientation, empty margins.
- Labels: lumen voxel fraction, segment class counts, centerline lengths, disconnected components.
- Descriptors: disease, image quality and dominance balance across splits.
- Decide and write into `ml/configs/preprocessing.yaml`: target spacing, HU window, patch size.

## Stenosis plan

No stenosis labels are expected, so Milestone 3 derives narrowing from the centerline and lumen diameter profile: `(D_reference - D_min) / D_reference x 100`. Severity bands must cite a published standard and be reported as derived, not validated against this dataset.
