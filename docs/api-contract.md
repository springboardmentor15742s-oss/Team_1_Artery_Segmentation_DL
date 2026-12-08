# API contract (frontend <-> backend)

The source of truth is the running API: `/docs` and `/openapi.json`. Generate types with `npm run gen:types`. Adding a field is safe. Renaming or removing one is a breaking change and needs both owners to agree in the pull request.

Base URL (dev): `http://localhost:8000`. JSON everywhere except login (form-encoded) and upload (multipart). All endpoints except register, login and health need `Authorization: Bearer <token>`.

| Method | Path | Body | Returns | Roles |
|---|---|---|---|---|
| POST | /api/auth/register | JSON `{email, full_name, password(8-72 bytes), role?}` | User 201 | public |
| POST | /api/auth/login | form `username`(email), `password` | `{access_token, token_type, user}` | public |
| GET | /api/auth/me | | User | any |
| GET | /api/users | | User[] | admin |
| PATCH | /api/users/{id}/role | `{role}` | User | admin |
| GET | /api/patients?skip&limit(1-200) | | Patient[] | any |
| POST | /api/patients | PatientIn | Patient 201 | clinician, researcher, admin |
| GET, PUT | /api/patients/{id} | PatientIn (PUT) | Patient | read: any, write: writers |
| DELETE | /api/patients/{id} | | 204 | admin |
| GET | /api/cases?skip&limit&patient_id&status | | Case[] | any |
| POST | /api/cases | CaseIn | Case 201 | writers |
| GET, PUT | /api/cases/{id} | CaseUpdate (PUT) | Case | read: any, write: writers |
| DELETE | /api/cases/{id} | | 204 | admin |
| POST | /api/cases/{id}/images | multipart field `file` | Image 201 | writers |
| GET | /api/cases/{id}/images | | Image[] | any |
| POST | /api/cases/{id}/analyze | JSON `{image_id, model_name?, slice_index?}` | AnalysisResult 200 | writers |
| GET | /api/cases/{id}/analysis | | Latest AnalysisResult; 404 when none exists | any |
| GET | /api/images/{id}/file?processed=true | | NIfTI file | any |
| GET | /api/images/{id}/slice?axis=axial&index=&source=processed | | PNG | any |
| GET | /api/images/{id}/overlay?analysis_id=&slice_index= | | Segmentation overlay PNG | any |
| GET | /api/health | | `{status:"ok"}` | public |

Shapes are in `frontend/src/api/types.ts`. Shapes and spacings are `[x, y, z]`. Slice counts: axial = z, coronal = y, sagittal = x of `processed_shape`.

## Errors

`{"detail": "message"}`, or for 422 `detail` is a list of `{loc, msg, type}`.

| Code | Meaning |
|---|---|
| 400 | Duplicate code, or unsupported file type |
| 401 | Missing, invalid or expired token |
| 403 | Role not permitted |
| 404 | Not found |
| 413 | Upload larger than `MAX_UPLOAD_MB` (default 1024) |
| 422 | Validation error, unreadable, blank or too small volume, bad slice index |

## Gotchas

- Login is form-encoded: `new URLSearchParams({username, password})`.
- Upload field name is exactly `file`. Allowed: `.nii`, `.nii.gz`, `.zip` containing a DICOM series.
- Slices are fetched with the token and shown through `URL.createObjectURL`; `img src` cannot send headers.
- Preprocessing runs inside the upload request. Large volumes can take a minute, so show a progress message.

## AI analysis

Analysis is a research-prototype single-axial-slice operation, not full-volume inference. The request accepts `image_id`, optional `model_name` (`attention_unet` or `unet`, default `attention_unet`), and optional non-negative `slice_index` (default: middle axial slice).

`AnalysisResult` includes `id`, `case_id`, `image_id`, `model_name`, `status`, `slice_index`, `inference_duration_ms`, `foreground_pixels`, `centerline_status`, `centerline_px`, `mean_diameter_px`, `mean_diameter_mm`, `mld_px`, `mld_mm`, `reference_diameter_px`, `reference_diameter_mm`, `stenosis_pct`, `severity_category`, `pixel_spacing_mm`, `physical_spacing_available`, `error_message`, `created_at`, and `disclaimer`. Measurement fields may be `null` when unavailable. The disclaimer is part of the backend response; measurements and severity are research estimates, not clinically validated diagnoses.

The overlay endpoint returns an `image/png`, not JSON. `analysis_id` selects a specific saved analysis; without it, the most recent analysis for the image is used. `slice_index` is optional. Fetch the PNG with the authenticated API client and display it through a blob URL because an `<img src>` cannot supply the authorization header.
