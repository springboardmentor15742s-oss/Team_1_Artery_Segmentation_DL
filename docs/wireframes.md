# UI wireframes

Implemented in `frontend/src`. The frontend owner may refine the layout; the endpoints below are fixed by `api-contract.md`.

## 1. Sign in and register (`pages/Login.tsx`)

```
+--------------------------------+
| Sign in                        |
| Email    [__________________]  |
| Password [__________________]  |
| [ Sign in ]                    |
| Need an account? Register      |
+--------------------------------+
```
Endpoints: `POST /api/auth/login`, `POST /api/auth/register`, `GET /api/auth/me`

## 2. Cases list (`pages/Cases.tsx`)

```
| Artery Analysis   Cases  Patients          Name (role)  [Sign out] |
+-------------------------------------------------------------------+
| Cases                                                             |
| [Case code] [Patient v] [Scan date] [Create case]   (write roles)|
| Case    | Patient | Modality | Scan date  | Status                |
| C-0001  | P-0001  | CCTA     | 2026-03-02 | preprocessed          |
+-------------------------------------------------------------------+
```
Endpoints: `GET, POST /api/cases`, `GET /api/patients`

## 3. Patients (`pages/Patients.tsx`)

```
| Patients                                                          |
| [Code] [Age] [Gender] [Risk factors] [Add patient]                |
| Use pseudonymous codes only.                                      |
| Code   | Age | Gender | Risk factors | Created                    |
```
Endpoints: `GET, POST /api/patients`

## 4. Case detail with upload and slice viewer (`pages/CaseDetail.tsx`)

```
| < All cases                                                       |
| C-0001  [preprocessed]                                            |
| Modality CCTA | Scan date | Dominance | Quality | Model version   |
| Upload CT volume (.nii, .nii.gz, zipped DICOM)  [Choose file]     |
| Format | Size | Original | Voxel spacing | Processed              |
| +---------------------------------------------------+            |
| |                  slice image                      |            |
| +---------------------------------------------------+            |
| Plane [Axial v]   Slice 96 of 192  |----o----------|            |
```
Endpoints: `GET /api/cases/{id}`, `POST /api/cases/{id}/images`, `GET /api/images/{id}/slice`

## Later milestones

Segmentation overlay and centerline toggle (Milestone 2), stenosis markers with severity and confidence plus an explainability map (Milestone 3), dashboard and report export (Milestone 4).
