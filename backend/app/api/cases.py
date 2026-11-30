import base64
import csv
import io
import json
import shutil
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from sqlalchemy import inspect as sqlalchemy_inspect
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import admins, get_current_user, writers
from app.api.xray import _mask_to_png_base64, _validate_and_decode_xray
from app.db.session import get_db
from app.models.models import AnalysisResult, Case, CaseStatus, Image, Patient, User, XRayExplanation
from app.schemas.schemas import AnalysisOut, AnalysisRequest, CaseIn, CaseOut, CaseUpdate, XRayExplainOut
from app.services import audit, storage, xray_explanation
from app.services.ai_engine import ai_engine
from app.services.notification_service import safe_create_notification
from app.services.report_service import build_report
from app.services.stenosis_severity import analyze_stenosis_candidates

router = APIRouter(prefix="/api/cases", tags=["cases"])


@router.get("", response_model=list[CaseOut])
def list_cases(skip: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200),
               patient_id: int | None = None, status: CaseStatus | None = None,
               db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    query = select(Case).options(selectinload(Case.images)).order_by(Case.id.desc())
    if patient_id is not None:
        query = query.where(Case.patient_id == patient_id)
    if status is not None:
        query = query.where(Case.status == status)
    return db.scalars(query.offset(skip).limit(limit)).all()


@router.post("", response_model=CaseOut, status_code=201)
def create_case(data: CaseIn, db: Session = Depends(get_db), user: User = Depends(writers)):
    if not db.get(Patient, data.patient_id):
        raise HTTPException(404, "Patient not found")
    if db.scalar(select(Case).where(Case.case_code == data.case_code)):
        raise HTTPException(400, "case_code already exists")
    case = Case(**data.model_dump(), created_by=user.id)
    db.add(case)
    db.commit()
    audit.log(db, user.id, "create", "case", case.id)
    return case


def _get_case(db: Session, case_id: int) -> Case:
    case = db.scalar(select(Case).options(selectinload(Case.images)).where(Case.id == case_id))
    if not case:
        raise HTTPException(404, "Case not found")
    return case


@router.get("/{case_id}", response_model=CaseOut)
def get_case(case_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return _get_case(db, case_id)


@router.put("/{case_id}", response_model=CaseOut)
def update_case(case_id: int, data: CaseUpdate, db: Session = Depends(get_db), user: User = Depends(writers)):
    case = _get_case(db, case_id)
    for key, value in data.model_dump(exclude_unset=True).items():
        setattr(case, key, value)
    db.commit()
    audit.log(db, user.id, "update", "case", case.id)
    return case


@router.delete("/{case_id}", status_code=204)
def delete_case(case_id: int, db: Session = Depends(get_db), admin: User = Depends(admins)):
    case = _get_case(db, case_id)
    db.delete(case)
    db.commit()
    storage.delete_case_files(case_id)
    audit.log(db, admin.id, "delete", "case", case_id)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Automated case report exports
# ---------------------------------------------------------------------------

REPORT_CSV_COLUMNS = [
    "case_id",
    "case_code",
    "patient_code",
    "modality",
    "scan_date",
    "status",
    "model_version",
    "case_created_at",
    "analysis_id",
    "analysis_model_name",
    "analysis_status",
    "analysis_created_at",
    "inference_duration_ms",
    "physical_spacing_available",
    "slice_index",
    "foreground_pixels",
    "centerline_status",
    "centerline_px",
    "mean_diameter_px",
    "mean_diameter_mm",
    "mld_px",
    "mld_mm",
    "reference_diameter_px",
    "reference_diameter_mm",
    "stenosis_pct",
    "severity_category",
    "original_image_url",
    "vessel_mask_url",
    "stenosis_mask_url",
    "stenosis_assessment_status",
    "stenosis_overall_severity",
    "stenosis_overall_percentage_narrowing",
    "stenosis_candidates_json",
    "candidate_id",
    "candidate_location",
    "candidate_reference_diameter_px",
    "candidate_minimum_diameter_px",
    "candidate_percentage_narrowing",
    "candidate_severity",
    "candidate_assessment_status",
    "candidate_measurement_method",
    "candidate_limitations",
    "stenosis_measurement_method",
    "stenosis_reference_selection",
    "stenosis_reference_window_px",
    "stenosis_branch_exclusion_radius_px",
    "stenosis_minimum_reference_samples",
]


def _build_case_report_or_404(db: Session, case_id: int) -> dict:
    """Validate the case and build its latest successful analysis report."""
    _get_case(db, case_id)

    try:
        return build_report(db, case_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{case_id}/report/json", response_class=JSONResponse)
def get_case_report_json(
    case_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Download a JSON report for a case."""
    report = _build_case_report_or_404(db, case_id)
    safe_create_notification(
        user_id=user.id,
        event_type="report_generated",
        title="Case report generated",
        message=f"JSON report for case {case_id} was generated.",
        case_id=case_id,
        dedupe_key=f"report:json:{case_id}:{report.get('analysis_id')}",
    )

    return JSONResponse(
        content=report,
        headers={
            "Content-Disposition": (
                f'attachment; filename="case_report_{case_id}.json"'
            )
        },
    )


@router.get("/{case_id}/report/csv", response_class=StreamingResponse)
def get_case_report_csv(
    case_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Download a CSV report for a case."""
    report = _build_case_report_or_404(db, case_id)
    safe_create_notification(
        user_id=user.id,
        event_type="report_generated",
        title="Case report generated",
        message=f"CSV report for case {case_id} was generated.",
        case_id=case_id,
        dedupe_key=f"report:csv:{case_id}:{report.get('analysis_id')}",
    )

    output = io.StringIO(newline="")
    csv_report = dict(report)
    for key in ("candidate_location", "candidate_limitations"):
        if isinstance(csv_report.get(key), (dict, list)):
            csv_report[key] = json.dumps(csv_report[key], allow_nan=False)
    writer = csv.DictWriter(
        output,
        fieldnames=REPORT_CSV_COLUMNS,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerow(csv_report)

    csv_content = output.getvalue()
    output.close()

    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="case_report_{case_id}.csv"'
            )
        },
    )

# AI Analysis endpoints
# ---------------------------------------------------------------------------

@router.post("/{case_id}/analyze", response_model=AnalysisOut, status_code=200)
def analyze_case(
    case_id: int,
    body: AnalysisRequest,
    db: Session = Depends(get_db),
    user: User = Depends(writers),
):
    """
    Run AI segmentation on one axial slice of the specified image.

    **RESEARCH PROTOTYPE – NOT FOR CLINICAL USE.**
    All measurements are geometric estimates and have not been validated.
    """
    from app.models.models import Image
    from app.services.analysis_service import run_case_analysis

    # 1. Verify the case exists
    case = _get_case(db, case_id)

    # 2. Verify the image belongs to this case
    image = db.get(Image, body.image_id)
    if not image or image.case_id != case_id:
        raise HTTPException(404, "Image not found in this case")

    # 3. Verify the processed file is present
    if not image.processed_path:
        raise HTTPException(422, "Image has not been preprocessed yet")

    try:
        analysis = run_case_analysis(
            image=image,
            slice_index=body.slice_index,
            model_name=body.model_name,
            user_id=user.id,
            db=db,
        )
        case.status = CaseStatus.analyzed
        case.model_version = body.model_name
        db.commit()
        audit.log(db, user.id, "analyze", "case", case_id)
        db.refresh(analysis)
        safe_create_notification(
            user_id=user.id,
            event_type="analysis_completed" if analysis.status == "success" else "analysis_failed",
            title="CT analysis completed" if analysis.status == "success" else "CT analysis failed",
            message=f"CT analysis for case {case_id} finished with status {analysis.status}.",
            case_id=case_id,
            image_id=analysis.image_id,
            analysis_id=analysis.id,
            severity="info" if analysis.status == "success" else "error",
            dedupe_key=f"ct-analysis:{analysis.id}",
        )
        return analysis

    except HTTPException:
        raise
    except Exception as exc:
        # Mark case as failed and persist
        try:
            case.status = CaseStatus.failed
            db.commit()
        except Exception:
            db.rollback()
        safe_create_notification(
            user_id=user.id,
            event_type="analysis_failed",
            title="CT analysis failed",
            message=f"CT analysis for case {case_id} failed.",
            case_id=case_id,
            severity="error",
            dedupe_key=f"ct-analysis-failed:{case_id}:{body.image_id}:{body.slice_index}",
        )
        raise HTTPException(500, f"Analysis failed: {exc}") from exc


@router.get("/{case_id}/analysis", response_model=AnalysisOut)
def get_latest_analysis(
    case_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """Return the most recent analysis result for a case."""
    from app.models.models import AnalysisResult

    _get_case(db, case_id)   # 404 if case missing
    result = db.scalar(
        select(AnalysisResult)
        .where(AnalysisResult.case_id == case_id)
        .order_by(AnalysisResult.id.desc())
    )
    if not result:
        raise HTTPException(404, "No analysis found for this case")
    return result

# New X-ray ARCADE analysis linked to a case
@router.post("/{case_id}/xray/analyze", response_model=AnalysisOut, status_code=200)
def analyze_xray_case(
    case_id: int,
    file: UploadFile = File(..., description="2D X-ray angiography image (png, jpg, jpeg, bmp, tif, tiff)"),
    threshold: float = Query(default=0.50, ge=0.0, le=1.0, description="Probability threshold"),
    db: Session = Depends(get_db),
    user: User = Depends(writers),
):
    """Upload an X‑ray image, run ARCADE inference, and store results.
    Requires the case modality to be ``coronary_angiography``.
    """
    # ------------------------------------------------------------
    # 1. Verify case exists and has the correct modality
    # ------------------------------------------------------------
    case = _get_case(db, case_id)
    if case.modality != "coronary_angiography":
        raise HTTPException(400, "X-ray analysis is only allowed for coronary_angiography cases")

    # ------------------------------------------------------------
    # 2. Whole operation inside a single try / except block so that
    #    any failure rolls back the DB and cleans the on‑disk folder.
    # ------------------------------------------------------------
    folder = None
    try:
        # --------------------
        # Validate the uploaded file (size, extension, MIME)
        # --------------------
        grayscale = _validate_and_decode_xray(file)
        # Reset file pointer for later saving
        file.file.seek(0)

        # --------------------
        # Prepare storage folder and save the original file
        # --------------------
        key = uuid.uuid4().hex
        folder = storage.image_dir(case_id, key)
        folder.mkdir(parents=True, exist_ok=True)
        ext = Path(file.filename or "").suffix.lower() or ".png"
        original_path = folder / f"original{ext}"
        # Save file; the validator already enforced the size limit.
        from app.api.images import _stream_to_disk
        size_bytes = _stream_to_disk(file, original_path)

        # --------------------
        # Persist the Image row (processed_path stays None for X‑ray)
        # --------------------
        image = Image(
            case_id=case_id,
            storage_key=key,
            original_path=str(original_path),
            processed_path=None,
            file_format=ext.lstrip('.'),
            size_bytes=size_bytes,
            uploaded_by=user.id,
        )
        db.add(image)
        db.flush()  # obtain image.id for the AnalysisResult

        # --------------------
        # Run ARCADE inference for vessel and stenosis models
        # --------------------
        inference_started = time.perf_counter()
        vessel_res = ai_engine.predict_xray_vessel(
            grayscale, threshold=threshold, return_native_resolution=True
        )
        stenosis_res = ai_engine.predict_xray_stenosis(
            grayscale, threshold=threshold, return_native_resolution=True
        )
        inference_duration_ms = round((time.perf_counter() - inference_started) * 1000.0, 2)

        # --------------------
        # Write the two PNG mask files
        # --------------------
        vessel_mask_path = folder / "vessel_mask.png"
        stenosis_mask_path = folder / "stenosis_mask.png"
        vessel_mask_path.write_bytes(
            base64.b64decode(_mask_to_png_base64(vessel_res["mask_native"]))
        )
        stenosis_mask_path.write_bytes(
            base64.b64decode(_mask_to_png_base64(stenosis_res["mask_native"]))
        )
        try:
            stenosis_measurements = analyze_stenosis_candidates(
                vessel_res["mask_native"], stenosis_res["mask_native"]
            )
        except (TypeError, ValueError) as exc:
            stenosis_measurements = {
                "assessment_status": "invalid_geometry",
                "overall_severity": None,
                "overall_percentage_narrowing": None,
                "candidates": [],
                "error": str(exc),
                "disclaimer": "Research geometry assessment unavailable; no severity was assigned.",
            }

        # --------------------
        # Persist AnalysisResult – CT‑specific fields are left NULL
        # --------------------
        analysis_kwargs = dict(
            case_id=case_id,
            image_id=image.id,
            model_name=f"{vessel_res['model_name']}+{stenosis_res['model_name']}",
            status="success",
            physical_spacing_available=False,
            created_by=user.id,
            mask_path=str(vessel_mask_path),
            overlay_path=str(stenosis_mask_path),
            inference_duration_ms=inference_duration_ms,
        )
        analysis_columns = sqlalchemy_inspect(db.bind).get_columns("analysis_results")
        if any(column["name"] == "stenosis_measurements" for column in analysis_columns):
            analysis_kwargs["stenosis_measurements"] = stenosis_measurements
        analysis = AnalysisResult(**analysis_kwargs)
        db.add(analysis)
        # Update case status to mirror the CT analysis flow
        case.status = CaseStatus.analyzed
        case.model_version = vessel_res["model_name"]
        audit.log(db, user.id, "analyze", "case", case_id, commit=False)
        db.commit()
        db.refresh(analysis)
        safe_create_notification(
            user_id=user.id,
            event_type="analysis_completed",
            title="X-ray analysis completed",
            message=f"X-ray analysis for case {case_id} completed successfully.",
            case_id=case_id,
            image_id=image.id,
            analysis_id=analysis.id,
            dedupe_key=f"xray-analysis:{analysis.id}",
        )
        overall_severity = stenosis_measurements.get("overall_severity")
        if overall_severity in {"Severe", "Critical"}:
            safe_create_notification(
                user_id=user.id,
                event_type="stenosis_severity_calculated",
                title=f"{overall_severity} research narrowing estimate",
                message=(
                    f"A {overall_severity.lower()} geometry-based narrowing estimate was "
                    f"calculated for case {case_id}; review required."
                ),
                severity="warning",
                case_id=case_id,
                image_id=image.id,
                analysis_id=analysis.id,
                dedupe_key=f"stenosis-severity:{analysis.id}:{overall_severity}",
            )
        return analysis

    except HTTPException as http_exc:
        # Preserve any explicit HTTPException (e.g., from validation)
        db.rollback()
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        raise http_exc
    except Exception as exc:
        # Catch‑all for unexpected failures – ensure DB rollback and clean folder
        db.rollback()
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)
        safe_create_notification(
            user_id=user.id,
            event_type="analysis_failed",
            title="X-ray analysis failed",
            message=f"X-ray analysis for case {case_id} failed.",
            case_id=case_id,
            severity="error",
            dedupe_key=f"xray-analysis-failed:{case_id}",
        )
        raise HTTPException(500, f"X-ray analysis failed: {exc}") from exc


def _latest_xray_image(db: Session, case_id: int) -> Image:
    case = _get_case(db, case_id)
    if case.modality != "coronary_angiography":
        raise HTTPException(400, "X-ray explanation is only available for coronary_angiography cases")
    analysis = db.scalar(
        select(AnalysisResult)
        .join(Image, Image.id == AnalysisResult.image_id)
        .where(
            AnalysisResult.case_id == case_id,
            AnalysisResult.status == "success",
            Image.case_id == case_id,
        )
        .order_by(AnalysisResult.id.desc())
    )
    if not analysis:
        raise HTTPException(404, "No successful X-ray analysis found for this case")
    image = db.get(Image, analysis.image_id)
    if not image or image.case_id != case_id:
        raise HTTPException(404, "X-ray image not found in this case")
    return image


def _saved_xray_explanation(db: Session, image: Image) -> XRayExplanation | None:
    return db.scalar(
        select(XRayExplanation)
        .where(XRayExplanation.case_id == image.case_id, XRayExplanation.image_id == image.id)
    )


def _persistent_xray_response(db: Session, image: Image, row: XRayExplanation) -> XRayExplainOut:
    try:
        payload = xray_explanation.to_response(
            row,
            image,
            current_source_sha256=xray_explanation.source_sha256(image),
        )
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (FileNotFoundError, OSError) as exc:
        raise HTTPException(500, str(exc)) from exc
    return XRayExplainOut(**payload)


@router.get("/{case_id}/xray/explain", response_model=XRayExplainOut)
def get_case_xray_explanation(
    case_id: int,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    """Retrieve the current persisted XAI result for the latest X-ray image."""
    image = _latest_xray_image(db, case_id)
    row = _saved_xray_explanation(db, image)
    if not row:
        raise HTTPException(404, "No saved X-ray explanation found for this case")
    return _persistent_xray_response(db, image, row)


@router.post("/{case_id}/xray/explain", response_model=XRayExplainOut, status_code=200)
def create_case_xray_explanation(
    case_id: int,
    regenerate: bool = Query(default=False),
    db: Session = Depends(get_db),
    user: User = Depends(writers),
):
    """Create or retrieve one persisted explanation for the latest X-ray image."""
    image = _latest_xray_image(db, case_id)
    existing = _saved_xray_explanation(db, image)
    if existing and not regenerate:
        try:
            return _persistent_xray_response(db, image, existing)
        except HTTPException as exc:
            if exc.status_code != 409:
                raise

    try:
        grayscale = xray_explanation.load_stored_xray(image)
        result = ai_engine.explain_xray_vessel(grayscale)
        saved = xray_explanation.save_explanation(db, _get_case(db, case_id), image, user, result)
        safe_create_notification(
            user_id=user.id,
            event_type="xai_saved",
            title="X-ray explanation saved",
            message=f"X-ray Grad-CAM and geometry explanation for case {case_id} was saved.",
            case_id=case_id,
            image_id=image.id,
            xai_explanation_id=saved.id,
            dedupe_key=f"xai:{saved.id}",
        )
        return _persistent_xray_response(db, image, saved)
    except FileNotFoundError as exc:
        raise HTTPException(404, f"X-ray source or saved artifact unavailable: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(422, f"X-ray explanation unavailable: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(500, f"X-ray explanation failed: {exc}") from exc
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise HTTPException(500, f"Could not persist X-ray explanation: {exc}") from exc

# ---------------------------------------------------------------------------

@router.get("/{case_id}/xray/results/{kind}")
def get_case_xray_result_file(
    case_id: int,
    kind: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Serve saved coronary angiography images and experimental masks."""

    if kind not in {"original", "vessel-mask", "stenosis-mask"}:
        raise HTTPException(400, "Invalid X-ray result type")

    case = db.get(Case, case_id)
    if not case:
        raise HTTPException(404, "Case not found")

    if case.modality != "coronary_angiography":
        raise HTTPException(400, "This endpoint is only for coronary angiography cases")

    analysis = db.scalar(
        select(AnalysisResult)
        .where(AnalysisResult.case_id == case_id)
        .order_by(AnalysisResult.id.desc())
    )

    if not analysis or analysis.status != "success":
        raise HTTPException(404, "No successful X-ray analysis found")

    if kind == "original":
        image = db.get(Image, analysis.image_id)
        if not image:
            raise HTTPException(404, "Original image record not found")
        file_path = Path(image.original_path)
    elif kind == "vessel-mask":
        file_path = Path(analysis.mask_path or "")
    else:
        file_path = Path(analysis.overlay_path or "")

    try:
        resolved_path = file_path.resolve(strict=True)
        resolved_path.relative_to(storage.case_dir(case_id).resolve())
    except (ValueError, OSError):
        raise HTTPException(404, "Result file not found in case storage")

    if not resolved_path.is_file():
        raise HTTPException(404, "Result file not found")

    import mimetypes

    media_type = (
        "image/png"
        if kind != "original"
        else mimetypes.guess_type(str(resolved_path))[0] or "application/octet-stream"
    )

    return FileResponse(
        resolved_path,
        media_type=media_type,
        headers={"Cache-Control": "private, no-store"},
    )
