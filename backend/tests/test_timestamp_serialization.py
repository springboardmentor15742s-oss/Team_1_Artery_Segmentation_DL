"""Regression tests for UTC storage normalization and API serialization."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from sqlalchemy.dialects.sqlite import dialect as sqlite_dialect

from app.models.models import UTCDateTime
from app.schemas.schemas import AnalysisOut, XRayExplainOut


def test_sqlite_legacy_naive_datetime_is_interpreted_as_utc():
    legacy = datetime(2026, 11, 27, 6, 19, 46)
    normalized = UTCDateTime().process_result_value(legacy, sqlite_dialect())

    assert normalized == datetime(2026, 11, 27, 6, 19, 46, tzinfo=timezone.utc)


def test_case_api_returns_explicit_utc_timestamp(client, researcher):
    patient = client.post(
        "/api/patients",
        json={"patient_code": "P-TIMESTAMP-001"},
        headers=researcher,
    )
    assert patient.status_code == 201
    response = client.post(
        "/api/cases",
        json={"case_code": "C-TIMESTAMP-001", "patient_id": patient.json()["id"]},
        headers=researcher,
    )

    assert response.status_code == 201
    assert response.json()["created_at"].endswith("Z")


def test_explicit_utc_timestamp_converts_across_midnight_deterministically():
    utc_value = datetime.fromisoformat("2026-11-27T23:55:00+00:00")

    local_value = utc_value.astimezone(ZoneInfo("Asia/Kolkata"))

    assert local_value.date().isoformat() == "2026-11-28"
    assert local_value.strftime("%H:%M") == "05:25"


def test_analysis_and_xai_timestamps_serialize_as_explicit_utc():
    naive_utc = datetime(2026, 11, 27, 23, 55, 0)
    analysis = AnalysisOut(
        id=1,
        case_id=2,
        image_id=3,
        model_name="attention_unet",
        status="success",
        slice_index=None,
        inference_duration_ms=None,
        foreground_pixels=None,
        centerline_status=None,
        centerline_px=None,
        mean_diameter_px=None,
        mean_diameter_mm=None,
        mld_px=None,
        mld_mm=None,
        reference_diameter_px=None,
        reference_diameter_mm=None,
        stenosis_pct=None,
        severity_category=None,
        pixel_spacing_mm=None,
        physical_spacing_available=False,
        error_message=None,
        created_at=naive_utc,
    )
    explanation = XRayExplainOut(
        method="Grad-CAM",
        model_name="arcade_vessel",
        model_architecture="ArcadeUNet",
        target_layer="dec0",
        target_type="vessel_global",
        target_description="Global vessel probability.",
        normalization="per-image min-max",
        original_dimensions={"height": 64, "width": 64},
        model_input_shape=[128, 128],
        explanation_duration_ms=1.0,
        heatmap_png_base64="heatmap",
        overlay_png_base64="overlay",
        created_at=naive_utc,
    )

    assert analysis.model_dump(mode="json")["created_at"] == "2026-11-27T23:55:00Z"
    assert explanation.model_dump(mode="json")["created_at"] == "2026-11-27T23:55:00Z"


def test_null_xai_timestamp_is_safe():
    explanation = XRayExplainOut(
        method="Grad-CAM",
        model_name="arcade_vessel",
        model_architecture="ArcadeUNet",
        target_layer="dec0",
        target_type="vessel_global",
        target_description="Global vessel probability.",
        normalization="per-image min-max",
        original_dimensions={"height": 64, "width": 64},
        model_input_shape=[128, 128],
        explanation_duration_ms=1.0,
        heatmap_png_base64="heatmap",
        overlay_png_base64="overlay",
        created_at=None,
    )

    assert explanation.model_dump(mode="json")["created_at"] is None
