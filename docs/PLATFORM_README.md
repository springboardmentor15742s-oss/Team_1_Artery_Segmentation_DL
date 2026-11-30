# Artery Analysis Platform

Clinical decision-support and research platform for coronary artery segmentation and stenosis analysis on 3D coronary CT angiography (CCTA). This repository contains **Milestone 1 (Weeks 1-2)**: architecture, database, authentication, case management, volume upload and a preprocessing pipeline, with a minimal React frontend.

> AI-assisted analysis is not a clinical diagnosis. Use public or de-identified data only. Patient codes must be pseudonymous (for example `P-0001`).

## Repository layout

```
artery-platform/
|- backend/            FastAPI app (api, services, models, schemas, core), Alembic migrations, tests
|- frontend/           React + TypeScript (Vite) client
|- ml/                 notebooks, configs and training scripts (shared with the ML team)
|- docs/               architecture, schema, wireframes, API contract, dataset notes
|- data/               local datasets (gitignored)
|- docker-compose.yml  PostgreSQL + API
|- .env.example
`- .github/workflows/  CI (lint, tests, frontend build)
```

## Quick start

**1. Backend with Docker (recommended)**

```bash
cp .env.example .env        # edit the secrets
docker compose up --build
```

API: http://localhost:8000, interactive docs: http://localhost:8000/docs.
The first admin is created from `FIRST_ADMIN_EMAIL` and `FIRST_ADMIN_PASSWORD`.

**2. Backend without Docker**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export DATABASE_URL=sqlite:///./dev.db STORAGE_DIR=./storage   # or point at PostgreSQL
alembic upgrade head
uvicorn app.main:app --reload
pytest -q
```

**3. Frontend**

```bash
cd frontend
cp .env.example .env
npm install
npm run dev                 # http://localhost:5173
npm run gen:types           # regenerates src/api/schema.d.ts from the running backend
```

## Milestone 1 checklist

| Task | Where it lives |
|---|---|
| System architecture | `docs/architecture.md` |
| Database schema | `docs/database-schema.md`, `backend/app/models/`, `backend/alembic/` |
| UI wireframes | `docs/wireframes.md` |
| Frontend and backend setup | `frontend/`, `backend/`, `docker-compose.yml` |
| Authentication | `backend/app/api/auth.py`, `deps.py`, `core/security.py` |
| Case management | `backend/app/api/patients.py`, `cases.py` |
| Image upload | `backend/app/api/images.py` |
| Preprocessing pipeline | `backend/app/services/preprocessing.py` |
| Dataset selection, analysis, EDA | `docs/dataset-notes.md`, `ml/notebooks/` (ML team) |

## Team rules

- `main` is protected. Work on feature branches and merge through a pull request with one review.
- Never commit `.env`, data, volumes or model weights.
- `docs/api-contract.md` changes only with the frontend owner's approval in the same pull request.
- CI must pass before merging.
