# Artery Segmentation and Stenosis Detection Using Advanced Deep Learning Techniques

**Archery AI** is a research-oriented medical imaging platform for coronary artery vessel segmentation and stenosis-candidate analysis. It combines deep-learning inference, vessel geometry analysis, explainability features, case management, and automated reporting through a React frontend and FastAPI backend.

The project's primary analysis focus is **2D coronary X-ray angiography** using ARCADE-related data and models. The platform is intended for research and decision-support experimentation. It is not a clinically validated diagnostic system.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Analysis Workflows](#analysis-workflows)
- [Backend Architecture](#backend-architecture)
- [Machine Learning Models](#machine-learning-models)
- [Vessel and Stenosis Analysis](#vessel-and-stenosis-analysis)
- [Explainable AI](#explainable-ai)
- [Frontend and Backend](#frontend-and-backend)
- [Database and Persistence](#database-and-persistence)
- [Datasets](#datasets)
- [Automated Reports](#automated-reports)
- [Technology Stack](#technology-stack)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [Testing and Code Quality](#testing-and-code-quality)
- [Limitations and Future Scope](#limitations-and-future-scope)
- [Disclaimer](#disclaimer)

## Overview

Coronary artery analysis involves identifying vessel structures and examining possible regions of narrowing in angiographic images. Archery AI provides an application workflow for:

1. Uploading and managing patient cases and medical images.
2. Running deep-learning-based vessel segmentation.
3. Identifying and measuring stenosis candidates where the available image and model outputs permit.
4. Reviewing segmentation, geometry, and explainability visualizations.
5. Persisting analysis results for later review.
6. Generating downloadable JSON and CSV reports.

The system separates image inference, geometric post-processing, persistence, explainability, and presentation into distinct components.

## Key Features

- **Image and case management:** Patient records, cases, image uploads, and analysis history.
- **Deep-learning inference:** Attention U-Net and standard U-Net CT segmentation models, alongside ARCADE-based X-ray models.
- **Vessel analysis:** Binary masks, skeletonization, connected components, and vessel geometry measurements.
- **Stenosis-candidate analysis:** Candidate localization and geometry-based narrowing estimates, with non-assessable outcomes when measurements are unreliable.
- **Explainable AI:** Grad-CAM-based visualization for supported X-ray vessel-segmentation inference.
- **Automated reporting:** Case-linked JSON and CSV report downloads.
- **Authentication and access control:** JWT-based authentication, password hashing, and role-aware access.
- **Audit and notifications:** Supporting application workflows for tracking activity and updates.
- **Dataset exploration:** Tools for inspecting configured dataset images and annotation availability.

## System Architecture

```mermaid
flowchart LR
    U[User] --> FE[React Frontend]
    FE --> API[FastAPI Backend]

    API --> AUTH[Authentication and Access Control]
    API --> CASE[Patient and Case Management]
    API --> ML[ML Inference Services]
    API --> XAI[XAI Services]
    API --> REPORT[Report Services]

    ML --> CT[CT Segmentation Models]
    ML --> XR[X-ray ARCADE Models]
    XR --> GEO[Vessel and Stenosis Geometry]

    AUTH --> DB[(Database)]
    CASE --> DB
    ML --> DB
    XAI --> DB
    REPORT --> DB

    ML --> STORE[Image and Model Storage]
    XAI --> STORE
    REPORT --> STORE
```

*The diagram shows the main application components and their interactions. Explainability and reporting are separate backend capabilities rather than mandatory stages of every inference request.*

## Analysis Workflows

The application supports different processing paths according to image modality. The primary research workflow is X-ray angiography. CT segmentation components are retained as a separate workflow and should not be interpreted as clinically validated stenosis analysis.

```mermaid
flowchart TD
    A[Upload Image] --> B{Image Modality}

    B -->|X-ray Angiography| C[Image Validation and Preprocessing]
    C --> D[ARCADE Vessel Segmentation]
    D --> E[Vessel Mask]
    E --> F[Centerline and Geometry Analysis]
    F --> G[Stenosis Candidate Localization]
    G --> H{Measurement Reliable?}
    H -->|Yes| I[Estimate Percentage Narrowing]
    H -->|No| J[Mark as Not Assessable]
    I --> K[Persist Analysis Results]
    J --> K

    B -->|CT| L[CT Preprocessing]
    L --> M[Attention U-Net or Standard U-Net]
    M --> N[CT Segmentation Output]
    N --> K

    K --> O[Case Review and Visualization]
    O --> P[Optional XAI Explanation]
    O --> Q[JSON and CSV Reports]
```

*The X-ray path includes the experimental stenosis-candidate and geometry workflow. The CT path represents segmentation functionality and does not imply validated CT stenosis assessment.*

## Backend Architecture

The backend uses a layered structure to separate API routing, business logic, machine-learning services, persistence, and supporting utilities.

```mermaid
flowchart TB
    CLIENT[Frontend / API Client] --> ROUTER[FastAPI API Routes]

    ROUTER --> SCHEMA[Pydantic Schemas]
    ROUTER --> SERVICE[Application Services]

    SERVICE --> ML[Machine Learning]
    SERVICE --> XAI[Explainability]
    SERVICE --> REPORT[Reporting]
    SERVICE --> CASE[Case and Patient Logic]

    ML --> PRE[Preprocessing]
    ML --> MODEL[Model Inference]
    ML --> POST[Post-processing and Geometry]

    SERVICE --> REPO[Database Access]
    REPO --> ORM[SQLAlchemy Models]
    ORM --> DB[(SQLite / PostgreSQL)]

    SERVICE --> STORAGE[File and Artifact Storage]
    ROUTER --> AUTH[Authentication and Authorization]
```

*The backend architecture keeps HTTP request handling separate from model inference, persistence, and report generation.*

## Machine Learning Models

### CT segmentation models

The project contains two CT segmentation model options:

- **Attention U-Net:** An attention-based U-Net architecture used as the default CT segmentation model.
- **Standard U-Net:** An alternative segmentation model.

The CT pipeline includes image preprocessing and segmentation-mask generation. Its presence in the codebase does not establish clinical validation or equivalence to the primary X-ray workflow.

### X-ray angiography models

The X-ray workflow uses ARCADE-based U-Net models:

- **ARCADE vessel segmentation:** Produces a vessel mask for downstream vessel analysis.
- **ARCADE stenosis-candidate segmentation:** Produces candidate regions used by the experimental stenosis-analysis pipeline.

The stenosis-candidate output is not, by itself, a validated stenosis measurement. Measurements require additional geometric processing and reliability checks.

### Checkpoint availability

Model weights are stored under the backend ML checkpoint directory. Their availability can depend on the branch or release being used. Before running inference, verify that the required checkpoint files are present and that their architecture and configuration match the application code.

## Vessel and Stenosis Analysis

The vessel-analysis pipeline uses image masks and geometric post-processing to derive measurements.

### Vessel analysis

The processing stages include:

1. Vessel-mask generation from model inference.
2. Binary-mask post-processing.
3. Skeletonization and connected-component analysis.
4. Centerline and topology extraction.
5. Distance-transform-based vessel measurements.
6. Pixel-space diameter profiling.

Physical measurements require reliable image calibration or spacing information. Pixel measurements must not be presented as millimetres when physical spacing has not been verified.

### Stenosis-candidate analysis

The experimental stenosis pipeline uses candidate regions together with vessel segmentation and geometric measurements. Where a reliable reference diameter and stenosis diameter are available, percentage narrowing is estimated using:

\[
\text{Narrowing (\%)} =
\frac{D_{\text{reference}}-D_{\text{stenosis}}}
{D_{\text{reference}}}\times 100
\]

The result is dependent on image quality, segmentation quality, candidate localization, and the reliability of the geometric measurements.

The application supports project-specific severity categories such as Normal, Mild, Moderate, Severe, and Critical. These labels are research classifications and must not be interpreted as official CAD-RADS categories or clinical conclusions.

When the geometry or reference measurements are insufficient, the system should report the candidate as **Not assessable** rather than presenting an unreliable percentage.

## Explainable AI

The project includes an Explainable AI component to help users inspect model behavior.

For supported X-ray vessel-segmentation inference, the backend provides a Grad-CAM-based visualization associated with the `ArcadeUNet` decoder (`dec0`).

The XAI workflow is intended to:

- Generate a model-activation visualization.
- Help users inspect image regions influencing the segmentation model.
- Support review of model outputs alongside segmentation masks.
- Persist and retrieve case-linked explanation artifacts where supported by the application.

**Grad-CAM and geometric overlays represent different information.** Grad-CAM visualizes model activation; vessel contours, centerlines, and stenosis-candidate overlays represent segmentation or post-processing results. Neither should be treated as proof of a clinical finding.

## Frontend and Backend

### Frontend

The frontend is built with React, TypeScript, and Vite. It provides the user interface for:

- Dashboard and application navigation.
- Patient and case management.
- Image upload and analysis review.
- X-ray analysis and stenosis-candidate visualization.
- Dataset exploration.
- Explainability and report access.
- Notifications and settings.

The exact available pages depend on the routes registered in the current frontend version.

### Backend

The backend is built with FastAPI and provides:

- Authentication and authorization.
- Patient, case, and image APIs.
- Model inference and analysis services.
- XAI endpoints and explanation persistence.
- JSON and CSV report generation.
- Database access and migrations.
- Audit and notification functionality.

## Database and Persistence

The application uses SQLAlchemy for database access and Alembic for schema migrations.

Supported database configurations include:

- **SQLite:** Suitable for local development and testing.
- **PostgreSQL:** Suitable for a multi-user deployment configuration.

Persistent application data includes patient and case records, analysis results, and other supported application entities. Image files, model checkpoints, and generated artifacts are handled through configured storage paths.

Database schema changes are maintained through Alembic migrations. Apply migrations before using a database with a newer application version.

## Datasets

### ARCADE

ARCADE is the primary dataset associated with the project's coronary X-ray angiography research workflow. The application includes functionality for working with configured image and annotation data, including dataset exploration and annotation inspection.

Dataset files are **not assumed to be bundled with the Git repository**. Obtain the dataset separately and comply with its applicable access and usage terms.

A typical configured directory structure is:

```text
data/
└── arcade/
    ├── syntax/
    │   ├── train/
    │   │   ├── images/
    │   │   └── annotations/
    │   │       └── train.json
    │   ├── val/
    │   │   ├── images/
    │   │   └── annotations/
    │   │       └── val.json
    │   └── test/
    │       ├── images/
    │       └── annotations/
    │           └── test.json
    └── stenosis/
        ├── train/
        │   ├── images/
        │   └── annotations/
        │       └── train.json
        ├── val/
        │   ├── images/
        │   └── annotations/
        │       └── val.json
        └── test/
            ├── images/
            └── annotations/
                └── test.json
```

The directory layout above illustrates the expected organization; use the structure required by the dataset loader and the annotation files available in your dataset copy.

Configure the dataset location through `ARCADE_DATA_ROOT`. Do not assume that local dataset counts, split contents, or annotation completeness will be identical across installations.

### Other datasets and modalities

CADICA has been considered as a secondary research dataset. Its availability and supported workflows depend on the configured data and the relevant implementation.

CT segmentation code and checkpoints are also present in the project. ImageCAS-X is not documented here as an integrated active dataset source.

## Automated Reports

The backend supports downloadable case reports in JSON and CSV formats.

| Format | Endpoint |
|---|---|
| JSON | `GET /api/cases/{case_id}/report/json` |
| CSV | `GET /api/cases/{case_id}/report/csv` |

Reports can include available case and patient metadata, modality information, analysis results, timing and spacing information, and relevant stenosis metadata.

The fields included depend on the modality and the assessment status. Report generation does not imply that every analysis type has the same fields. The current report functionality described here is JSON and CSV; PDF export is not documented as an implemented endpoint.

## Technology Stack

| Area | Technologies |
|---|---|
| Backend API | Python, FastAPI, Uvicorn |
| Data validation | Pydantic |
| Database and ORM | SQLAlchemy, SQLite, PostgreSQL |
| Migrations | Alembic |
| Authentication | JWT, bcrypt |
| Machine learning | PyTorch |
| Image processing | NumPy, SciPy, scikit-image, Pillow |
| Medical image handling | SimpleITK, NiBabel |
| Visualization | Matplotlib |
| Frontend | React, TypeScript, Vite |
| Testing and linting | pytest, Ruff |
| Deployment support | Docker, Docker Compose |
| CI | GitHub Actions |

## Installation and Setup

### Prerequisites

- Python 3.11 (the project's Docker and CI runtime target).
- Node.js 20 or a compatible version.
- npm.
- Git.
- PostgreSQL for a PostgreSQL-backed configuration, or SQLite for local development.
- The required model checkpoints.
- Separately obtained dataset files if using dataset-exploration or dataset-dependent workflows.

### 1. Clone the repository

```bash
git clone <repository-url>
cd Team_1_Artery_Segmentation_DL
```

Replace `<repository-url>` with the repository URL available to your team.

### 2. Configure the backend

Create and activate a virtual environment:

**Windows PowerShell**

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the development requirements:

```powershell
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Create the backend environment file from the repository template:

```powershell
Copy-Item ..\.env.example .env
```

The backend loads `.env` relative to its working directory. When running the backend from the `backend` directory, keep the local configuration at `backend/.env`.

Review the template and configure the values required by your environment. In particular:

- Set a strong `SECRET_KEY`.
- Configure the database connection through `DATABASE_URL`.
- Configure any required initial administrator credentials.
- Set `ARCADE_DATA_ROOT` when using the ARCADE dataset.
- Set any required storage or upload configuration supported by the application.

The repository template contains only a subset of the settings supported by the application. Add required local settings to `backend/.env` rather than assuming the template configures every option.

Do not commit `.env` files or real credentials.

### 3. Configure the frontend

Open a separate terminal:

```bash
cd frontend
npm ci
```

If the frontend requires a custom backend URL, configure it using the environment variable supported by the frontend build.

## Running the Application

### Local development with SQLite

Configure `DATABASE_URL` in `backend/.env` for a local SQLite database. For example, when the backend is started from its own directory:

```env
DATABASE_URL=sqlite:///./dev.db
```

Apply migrations:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
alembic upgrade head
```

Start the API:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The API should be available at:

```text
http://127.0.0.1:8000
```

### Start the frontend

In another terminal:

```bash
cd frontend
npm run dev
```

Open the local URL printed by Vite in the terminal.

### PostgreSQL and Docker Compose

The repository includes Docker Compose configuration for a PostgreSQL-backed API setup.

Configure the root `.env` file used by Docker Compose interpolation, including a strong PostgreSQL password and the other required deployment values. This root Docker Compose configuration is separate from the `backend/.env` file used when starting the backend directly from its directory.

Start the services:

```bash
docker compose up --build
```

The API container is configured to apply database migrations before starting the FastAPI application. Docker Compose also provides persistent volumes for PostgreSQL data and application storage.

Stop the services:

```bash
docker compose down
```

This stops the containers. Avoid using volume-removal options unless you intentionally want to delete persisted database data.

## API Documentation

When the backend is running, FastAPI provides interactive API documentation:

| Resource | URL |
|---|---|
| Swagger UI | `http://127.0.0.1:8000/docs` |
| ReDoc | `http://127.0.0.1:8000/redoc` |
| OpenAPI schema | `http://127.0.0.1:8000/openapi.json` |
| Health endpoint | `http://127.0.0.1:8000/api/health` |

The API includes route groups for authentication, patients, cases, image analysis, explainability, reports, and other application features. Consult the running OpenAPI documentation for the exact registered paths, request schemas, and response formats.

## Testing and Code Quality

Run backend lint checks from the `backend` directory:

```bash
python -m ruff check app tests
```

Run backend tests:

```bash
python -m pytest -q
```

Build the frontend:

```bash
cd frontend
npm ci
npm run build
```

The CI workflow is configured to check backend code quality, execute backend tests, and build the frontend.

A passing test suite verifies the tested software behavior; it does not establish clinical accuracy or validate model performance on unseen clinical data.

## Limitations and Future Scope

The project is an evolving research prototype. Important limitations include:

- Stenosis-candidate segmentation and geometry-based measurements require further validation against reliable clinical ground truth.
- ARCADE annotations do not automatically provide validated stenosis severity or reference-diameter measurements.
- Image quality, projection, vessel overlap, calibration, and segmentation errors can affect geometric estimates.
- Physical measurements require verified image spacing or calibration.
- Grad-CAM visualizations are explanatory aids, not proof that a prediction is correct.
- CT segmentation components are separate from the primary X-ray research workflow and should not be treated as clinically validated CT stenosis analysis.
- Dataset availability, annotation completeness, and split provenance must be checked for each configured dataset copy.
- Model performance must be evaluated on appropriately separated and representative data before making claims about generalization.

Potential future work includes:

- Validation against expert-reviewed stenosis measurements.
- Improved handling of vessel overlap and complex coronary anatomy.
- More robust physical calibration and diameter estimation.
- Expanded model evaluation and reproducible benchmarking.
- Improved XAI evaluation and presentation.
- Dataset-quality checks and annotation validation.
- Additional deployment, monitoring, and security hardening.

## Disclaimer

Archery AI is intended for academic research, experimentation, and software development. It is **not a medical device** and has not been established as a clinically validated diagnostic system.

Its segmentation masks, stenosis candidates, geometric measurements, severity labels, and explainability visualizations must not be used as substitutes for professional medical judgment, clinical assessment, or validated diagnostic procedures.