# Archery AI – Backend and Machine Learning Implementation

**Branch:** `Somesh_Singh`  
**Project:** Artery Segmentation and Stenosis Detection Using Advanced Deep Learning Techniques  
**Team:** Team 1  
**Repository:** [Team_1_Artery_Segmentation_DL](https://github.com/springboardmentor15742s-oss/Team_1_Artery_Segmentation_DL)

---

## 1. Branch Overview

This branch focuses on the backend development and machine-learning integration of Archery AI. My primary contribution involved developing and integrating backend APIs, connecting deep-learning models with application services, implementing medical-image processing workflows, and developing the logic required for vessel analysis and experimental stenosis assessment.

The backend was designed using Python and FastAPI, with modular components for image preprocessing, model inference, post-processing, geometric analysis, database operations, authentication, and report generation.

The objective was to establish a functional processing pipeline that could receive medical images, perform model-based analysis, process the resulting segmentation masks, and return structured results to the frontend.

## 2. My Contributions

My work primarily covered the following areas:

- **Backend API Development:** Implemented and extended FastAPI endpoints for authentication, patient and case management, image uploads, health checks, and medical-image analysis.
- **Machine Learning Integration:** Integrated U-Net-based segmentation models into the backend inference workflow.
- **Image Preprocessing:** Developed image-processing steps required to prepare medical images for model inference.
- **Vessel Analysis:** Implemented binary-mask processing, connected-component analysis, skeletonization, centerline extraction, and diameter profiling.
- **Stenosis Analysis:** Integrated stenosis-candidate segmentation with geometric measurements to estimate vessel narrowing when reliable measurements were available.
- **Model Services:** Connected model inference with backend application services so that predictions could be processed and returned through APIs.
- **Explainable AI:** Integrated Grad-CAM-based visualization for supported X-ray vessel-segmentation inference.
- **Database Integration:** Worked with SQLAlchemy models and Alembic migrations for persistent case and analysis data.
- **Testing:** Worked on backend tests covering authentication, uploads, cases, analysis APIs, and AI-engine functionality.

## 3. Backend Architecture

The backend follows a modular architecture in which individual components handle specific responsibilities.

| Component | Responsibility |
|---|---|
| API Layer | Receives HTTP requests and returns responses through FastAPI |
| Authentication | JWT-based authentication and role-aware access control |
| Preprocessing | Validates and prepares uploaded medical images |
| ML Inference | Loads segmentation models and generates predictions |
| Post-processing | Converts model outputs into usable segmentation masks |
| Vessel Analysis | Extracts centerlines and calculates vessel diameter profiles |
| Stenosis Analysis | Examines candidate regions and estimates percentage narrowing |
| Explainable AI | Generates Grad-CAM visualizations |
| Database Layer | Stores patient, case, and analysis information |
| Reporting | Generates downloadable JSON and CSV reports |

### Processing Architecture

```mermaid
flowchart TD
    A[React Frontend] --> B[FastAPI Backend]
    B --> C[Authentication and Validation]
    C --> D[Image Upload and Preprocessing]
    D --> E{Imaging Workflow}
    E -->|X-ray Angiography| F[ARCADE Segmentation Models]
    E -->|CT Imaging| G[Standard U-Net / Attention U-Net]
    F --> H[Vessel and Stenosis Candidate Masks]
    H --> I[Post-processing and Vessel Geometry]
    I --> J[Stenosis Measurement and Reliability Check]
    G --> K[CT Segmentation Output]
    J --> L[Analysis Result]
    K --> L
    L --> M[Database Persistence]
    M --> N[Frontend Visualization and Reports]
```

## 4. X-ray Angiography Processing Pipeline

The primary machine-learning workflow focuses on 2D coronary X-ray angiography using ARCADE-related data and models.

The processing pipeline consists of the following stages.

### 4.1 Image Upload and Validation

The frontend sends the uploaded angiography image to the FastAPI backend. The backend receives the image, performs the required validation, and prepares it for preprocessing and inference.

The uploaded image is associated with its corresponding patient case.

### 4.2 Image Preprocessing

The image is prepared in the format expected by the segmentation model. Preprocessing ensures that the input is suitable for inference and that the model receives the expected image dimensions and representation.

### 4.3 AI-Based Vessel Segmentation

The ARCADE-based U-Net model, implemented through the `ArcadeUNet` architecture, processes the input angiography image and generates a vessel segmentation output.

The model output is converted into a binary vessel mask representing the detected coronary vessel structures.

### 4.4 Stenosis-Candidate Segmentation

A separate ARCADE-based U-Net model processes the angiography image to identify potential stenosis-related regions.

The resulting candidate mask is used alongside the vessel segmentation output for subsequent analysis. Candidate segmentation alone is not treated as a validated stenosis measurement.

### 4.5 Mask Post-processing

The segmentation outputs undergo post-processing operations, including:

- Binary-mask processing.
- Connected-component analysis.
- Removal or handling of irrelevant segmented regions.
- Skeletonization.
- Vessel topology and centerline extraction.

These operations convert the raw segmentation output into a representation suitable for geometric analysis.

## 5. Geometric Vessel Analysis

After segmentation, the backend performs geometric analysis on the vessel mask.

### 5.1 Centerline Extraction

Skeletonization converts the segmented vessel structures into thin centerline representations. These centerlines help identify the vessel paths and provide reference locations for diameter measurements.

### 5.2 Vessel Diameter Estimation

Distance-transform-based measurements are used to estimate vessel diameter along the extracted centerline.

The resulting diameter profile is represented in pixel-space units.

### 5.3 Percentage Narrowing Calculation

When reliable reference and stenosis diameters are available, the backend estimates percentage narrowing using:

\[
\text{Narrowing}(\%) =
\frac{D_{\text{reference}}-D_{\text{stenosis}}}
{D_{\text{reference}}}\times100
\]

Where:

- \(D_{\text{reference}}\) represents the reference vessel diameter.
- \(D_{\text{stenosis}}\) represents the diameter at the suspected narrowing.

A reliability check determines whether the available measurements are sufficient. If the geometry or reference measurements are unreliable, the system returns **Not assessable** instead of generating an unsupported measurement.

## 6. Privacy-Conscious Processing Design

An important design decision was to avoid transmitting confidential patient images or associated medical information to externally hosted LLM APIs for stenosis assessment.

Although external AI services can provide additional analytical capabilities, sending patient data to third-party services introduces data privacy, confidentiality, and security considerations.

For this reason, the implemented workflow uses AI-based segmentation followed by locally processed geometric calculations for vessel measurements and narrowing estimation.

This approach avoids depending on external LLM services for patient-specific analysis. Locally deployed AI models could be explored as an alternative in future development, subject to appropriate training and validation.

## 7. Separate CT Segmentation Workflow

In addition to the primary X-ray angiography pipeline, the backend includes a separate CT segmentation workflow.

It supports:

- Standard U-Net.
- Attention U-Net.

These models generate CT segmentation masks through their respective inference workflows.

The CT workflow is independent of the ARCADE-based X-ray stenosis-analysis pipeline. Its segmentation outputs are not treated as stenosis measurements.

## 8. Explainable AI Integration

Grad-CAM-based visualization is integrated for supported X-ray vessel-segmentation inference.

The implementation is associated with the `dec0` decoder layer of `ArcadeUNet`.

Grad-CAM generates activation visualizations that help inspect image regions influencing the model's segmentation output.

These visualizations are presented separately from vessel masks, centerlines, and stenosis-candidate overlays because they represent different types of information.

Grad-CAM is intended for model inspection and does not establish prediction or clinical correctness.

## 9. Backend APIs and Integration

FastAPI provides the REST API layer through which the frontend communicates with the backend.

The backend exposes functionality for:

- User authentication and authorization.
- Patient and case management.
- Medical-image uploads.
- X-ray analysis.
- Analysis-result retrieval.
- Health monitoring.
- Report generation and downloads.

Important analysis and reporting routes include:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/health` | GET | Backend health check |
| `/api/xray/analyze` | POST | Standalone X-ray analysis |
| `/api/cases/{id}/xray/analyze` | POST | X-ray analysis associated with a case |
| `/api/cases/{case_id}/report/json` | GET | Download JSON report |
| `/api/cases/{case_id}/report/csv` | GET | Download CSV report |

The complete registered API specification can be inspected through FastAPI's OpenAPI documentation.

- Swagger UI: `/docs`
- ReDoc: `/redoc`
- OpenAPI JSON: `/openapi.json`

The React frontend communicates with these APIs and displays the resulting analysis information.

## 10. Database and Result Persistence

SQLAlchemy is used for database operations, while Alembic manages database schema migrations.

The application supports SQLite for local development and PostgreSQL for deployment configurations.

Patient records, cases, analysis results, and other supported application entities are persisted through the backend.

The analysis workflow associates generated results with their corresponding cases, allowing previously generated results to be retrieved and reviewed.

## 11. Report Generation

The backend supports automated case-linked report generation.

The available export formats are:

- **JSON:** Structured representation of case and analysis information.
- **CSV:** Tabular representation of available report fields.

The reports are generated from persisted case and analysis data and can be downloaded through the corresponding API endpoints.

## 12. Testing and Code Quality

Backend functionality is supported by a pytest-based test suite.

The tests cover areas including:

- Authentication.
- Patient and case operations.
- Image uploads.
- Analysis API functionality.
- AI-engine integration.

Ruff is used for Python code-quality checks.

The GitHub Actions workflow checks backend code quality, executes backend tests, and builds the frontend.

Software tests verify the behaviour covered by the test suite; they do not establish clinical accuracy or model performance on unseen clinical data.

## 13. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| Machine Learning | PyTorch |
| Segmentation Architecture | U-Net, Attention U-Net, ArcadeUNet |
| Image Processing | NumPy, SciPy, Pillow, scikit-image |
| Medical Imaging | SimpleITK, NiBabel |
| Explainable AI | Grad-CAM |
| Database ORM | SQLAlchemy |
| Database Migration | Alembic |
| Authentication | JWT, bcrypt |
| Testing | pytest |
| Code Quality | Ruff |
| API Documentation | Swagger UI, ReDoc |
| Version Control | Git, GitHub |

## 14. Implementation Summary

My work on the `Somesh_Singh` branch focused on establishing the backend and machine-learning foundation of Archery AI.

The implementation connects medical-image uploads with preprocessing, deep-learning inference, segmentation-mask processing, vessel geometry analysis, experimental stenosis assessment, explainability, database persistence, and report generation.

The resulting backend provides the processing and API infrastructure required by the frontend to interact with the machine-learning functionality.

The stenosis-analysis workflow remains experimental and the application is intended for research and development. It has not been clinically validated and must not be used as an autonomous diagnostic system.

---

**Contribution Focus:** Backend Development | Deep Learning Integration | Medical Image Processing | Vessel Analysis | Stenosis Assessment | Explainable AI | API Development
