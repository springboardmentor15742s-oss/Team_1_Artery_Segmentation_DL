# Database schema

```mermaid
erDiagram
  users ||--o{ patients : creates
  users ||--o{ cases : creates
  users ||--o{ images : uploads
  patients ||--o{ cases : has
  cases ||--o{ images : has
  users ||--o{ audit_logs : performs
```

## Tables

**users**: id, email (unique, lower-case), full_name, hashed_password, role, is_active, created_at

**patients**: id, patient_code (unique, pseudonymous), age, gender, medical_history, risk_factors, clinical_notes, created_by, created_at

**cases**: id, case_code (unique), patient_id, modality (default `ccta`), scan_date, anatomical_region, coronary_dominance, image_quality, status, model_version, created_by, created_at

**images**: id, case_id, storage_key (unique), original_path, processed_path, file_format (`nii`, `nii.gz`, `zip`), size_bytes, original_shape [x,y,z], voxel_spacing_mm [x,y,z], processed_shape, processed_spacing_mm, uploaded_by, uploaded_at

**audit_logs**: id, user_id, action, resource, resource_id, timestamp

## Rules

- Deleting a patient deletes its cases and images (database cascade) and the files on disk. Deleting a case does the same for its images. Only admins can delete.
- Case status: `created` -> `uploaded` -> `preprocessed` -> `analyzed`, or `failed`. The backend sets it, not the client. Milestone 1 moves a case straight from `created` to `preprocessed` on a successful upload.
- `coronary_dominance` and `image_quality` mirror the scan-level descriptors that ImageCAS-X provides.
- Enums are stored as strings, so adding a role or status needs no database type migration.
- Schema changes go through Alembic: `alembic revision --autogenerate -m "message"`, review, then `alembic upgrade head`.

## Milestone 2 additions (planned)

`analyses` (case_id, image_id, model_version, status, results JSON, started_at, finished_at) and `model_versions` (name, weights_path, metrics JSON, created_at).
