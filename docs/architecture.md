# System architecture

## Overview

```
React (Vite)  --HTTP/JSON + Bearer JWT-->  FastAPI
                                             |- api/       thin routers: validate, authorize, call services
                                             |- services/  audit, storage, preprocessing, slice rendering
                                             |- models/    SQLAlchemy tables
                                             |- schemas/   Pydantic request/response models
                                             |- core/      settings, JWT, password hashing
                                             |- ml/        (Milestone 2+) inference
                                             `- workers/   (Milestone 2+) background jobs
                      PostgreSQL                 File storage                 Redis + worker (Milestone 2+)
               users, patients, cases,      <STORAGE_DIR>/cases/<case>/        long-running inference jobs
               images, audit_logs           <image>/original.*, processed.nii.gz
```

A modular monolith: one deployable API with clear layers. Microservices would add cost without benefit for this team size and timeline.

## Layer rules

- Routers parse input, check permissions and return schemas. They hold no heavy logic.
- Services contain reusable or heavy logic (preprocessing, storage, slices, audit).
- Models describe tables only. Schemas describe the API only.
- Configuration comes from environment variables (`app/core/config.py`). No secrets in code.

## Security

- Passwords: bcrypt. JWT (HS256) with `sub`, `role`, `exp` (60 minutes by default).
- Roles: `clinician`, `researcher`, `data_scientist`, `admin`. Read: all roles. Create or edit: clinician, researcher, admin. Delete and user management: admin only. Enforced on the server for every request.
- Public registration cannot create admins. The first admin comes from environment variables; admins change roles through `PATCH /api/users/{id}/role`.
- Uploads: extension allow-list, streaming size limit, random storage names, zip-slip and zip-size protection, voxel-count guard.
- Every write is recorded in `audit_logs`.
- CORS is limited to configured frontend origins.

## Upload and preprocessing flow

1. Stream the upload to `<STORAGE_DIR>/cases/<case_id>/<image_key>/original.<fmt>` (limit `MAX_UPLOAD_MB`).
2. Load with SimpleITK: NIfTI directly, or the largest DICOM series inside a zip.
3. Validate: 3D, single channel, minimum size, valid spacing, finite values, not blank.
4. Reorient to LPS.
5. Resample to the target voxel spacing (default 0.5 mm isotropic).
6. Clip to the HU window (default -200 to 800) and scale to [0, 1].
7. Save `processed.nii.gz`, record shapes and spacings, set the case status to `preprocessed`.

Invalid volumes return HTTP 422 and nothing is stored. The values in steps 5 and 6 are defaults that the ML team confirms in `ml/configs/preprocessing.yaml` after EDA.

## Viewer

A 3D volume cannot be shown in an `img` tag, so `GET /api/images/{id}/slice` renders one slice (axial, coronal or sagittal) as PNG. The frontend fetches it with the token and displays a blob URL.

## Deployment (Milestone 1)

Docker Compose runs PostgreSQL (persistent volume, health check) and the API (runs `alembic upgrade head`, then Uvicorn). Cloud deployment, monitoring and a worker queue arrive in later milestones.

## Growth path

| Milestone | Backend additions |
|---|---|
| 2 (Weeks 3-4) | Segmentation inference, centerline and diameter analysis, model registry, background jobs |
| 3 (Weeks 5-6) | Stenosis analysis from the diameter profile, severity, explainability, dashboard statistics |
| 4 (Weeks 7-8) | Reports (PDF, CSV, JSON), alerts, hardening, cloud deployment, monitoring |
