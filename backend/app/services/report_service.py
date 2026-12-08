"""Service for generating a JSON‑serializable report for a case.
Only fields that exist in the DB models are included – no invented
attributes, no base64 images.  The function raises ``ValueError`` when a
successful analysis cannot be found; the API layer can translate this to
HTTP 404.
"""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.models import AnalysisResult, Case, Image


def _latest_successful_analysis(db: Session, case_id: int) -> AnalysisResult | None:
    """Return the most recent ``AnalysisResult`` for *case_id* whose
    ``status`` is exactly ``"success"``.  ``None`` is returned if none
    exists.
    """
    return (
        db.scalars(
            select(AnalysisResult)
            .where(AnalysisResult.case_id == case_id, AnalysisResult.status == "success")
            .order_by(AnalysisResult.id.desc())
            .limit(1)
        )
        .first()
    )


def build_report(db: Session, case_id: int) -> dict[str, Any]:
    """Build a flat dict suitable for JSON export.

    * Raises ``ValueError`` if the case does not exist or if no successful
      analysis is present.
    * For CT (modality != "coronary_angiography") geometry/stenosis fields
      are included only when non‑null.
    * For coronary angiography only the original image and mask download
      URLs are provided.
    """
    # Load case with patient relationship (patient_code is needed).
    case = db.scalar(
        select(Case)
        .options(selectinload(Case.patient))
        .where(Case.id == case_id)
    )
    if not case:
        raise ValueError("Case not found")
    # eager‑load patient to avoid extra queries


    analysis = _latest_successful_analysis(db, case_id)
    if not analysis:
        raise ValueError("No successful analysis found for this case")

    report: dict[str, Any] = {
        "case_id": case.id,
        "case_code": case.case_code,
        "patient_code": case.patient.patient_code if case.patient else None,
        "modality": case.modality,
        "scan_date": case.scan_date.isoformat() if case.scan_date else None,
        "status": case.status.value if hasattr(case.status, "value") else str(case.status),
        "model_version": case.model_version,
        "case_created_at": case.created_at.isoformat(),
        "analysis_id": analysis.id,
        "analysis_model_name": analysis.model_name,
        "analysis_status": analysis.status,
        "analysis_created_at": analysis.created_at.isoformat(),
        "inference_duration_ms": analysis.inference_duration_ms,
        "physical_spacing_available": analysis.physical_spacing_available,
    }

    measurements = analysis.stenosis_measurements
    if measurements:
        candidates = measurements.get("candidates", [])
        first = candidates[0] if candidates else {}
        report.update(
            {
                "stenosis_assessment_status": measurements.get("assessment_status"),
                "stenosis_overall_severity": measurements.get("overall_severity"),
                "stenosis_overall_percentage_narrowing": measurements.get("overall_percentage_narrowing"),
                "stenosis_candidates": candidates,
                "candidate_id": first.get("candidate_id"),
                "candidate_location": first.get("location"),
                "candidate_reference_diameter_px": first.get("reference_diameter_px"),
                "candidate_minimum_diameter_px": first.get("minimum_diameter_px"),
                "candidate_percentage_narrowing": first.get("percentage_narrowing"),
                "candidate_severity": first.get("severity"),
                "candidate_assessment_status": first.get("assessment_status"),
                "candidate_measurement_method": first.get("measurement_method"),
                "candidate_limitations": first.get("limitations", []),
                "stenosis_measurement_method": measurements.get("measurement_method"),
                "stenosis_reference_selection": measurements.get("reference_selection"),
                "stenosis_reference_window_px": measurements.get("reference_window_px"),
                "stenosis_branch_exclusion_radius_px": measurements.get("branch_exclusion_radius_px"),
                "stenosis_minimum_reference_samples": measurements.get("minimum_reference_samples"),
                "stenosis_classification_reference": measurements.get("classification_reference"),
            }
        )
        report["stenosis_candidates_json"] = json.dumps(candidates, allow_nan=False)

    # CT‑specific fields – include only when non‑null and modality is not X‑ray.
    if case.modality != "coronary_angiography":
        ct_fields = [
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
        ]
        for f in ct_fields:
            val = getattr(analysis, f)
            if val is not None:
                report[f] = val
    else:
        # X‑ray case – provide download URLs for original image and masks.
        # The endpoints already exist: /api/cases/{case_id}/xray/results/{kind}
        base = f"/api/cases/{case_id}/xray/results"
        # Original image URL – we need the Image record linked to the analysis.
        image: Image | None = db.get(Image, analysis.image_id)
        if image:
            report["original_image_url"] = f"{base}/original"
        report["vessel_mask_url"] = f"{base}/vessel-mask"
        report["stenosis_mask_url"] = f"{base}/stenosis-mask"

    return report
