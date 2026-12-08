import csv
import io

import pytest
from sqlalchemy.orm import Session

from app.db.session import engine
from app.models.models import AnalysisResult, Image, User


def create_case(client, researcher, case_code, modality):
    patient_response = client.post(
        "/api/patients",
        json={"patient_code": f"P-{case_code}"},
        headers=researcher,
    )
    assert patient_response.status_code == 201, patient_response.text

    case_response = client.post(
        "/api/cases",
        json={
            "case_code": case_code,
            "patient_id": patient_response.json()["id"],
            "modality": modality,
        },
        headers=researcher,
    )
    assert case_response.status_code == 201, case_response.text

    return case_response.json()


def persist_analysis(case_id, email, modality, include_measurements=True):
    """Create a minimal persisted image and successful analysis for report tests."""
    with Session(engine) as db:
        user = db.query(User).filter(User.email == email).one()

        image = Image(
            case_id=case_id,
            storage_key=f"report-test-{case_id}",
            original_path=f"/tmp/report-test-{case_id}.png",
            file_format="png",
            size_bytes=128,
            uploaded_by=user.id,
        )
        db.add(image)
        db.flush()

        analysis = AnalysisResult(
            case_id=case_id,
            image_id=image.id,
            model_name="report-test-model",
            status="success",
            inference_duration_ms=18.5,
            physical_spacing_available=(modality != "coronary_angiography"),
            created_by=user.id,
            slice_index=12 if modality != "coronary_angiography" else None,
            foreground_pixels=250 if modality != "coronary_angiography" else None,
            stenosis_pct=42.5 if modality != "coronary_angiography" else None,
            severity_category="experimental" if modality != "coronary_angiography" else None,
            stenosis_measurements=(
                {
                    "assessment_status": "assessable",
                    "overall_severity": "Mild",
                    "overall_percentage_narrowing": 27.5,
                    "measurement_method": "centerline_perpendicular_width_geodesic_reference",
                    "reference_selection": "Nearest same branch-free centerline segment within a geodesic reference window.",
                    "reference_window_px": 40.0,
                    "branch_exclusion_radius_px": 1,
                    "minimum_reference_samples": 5,
                    "classification_reference": "research adaptation",
                    "candidates": [
                        {
                            "candidate_id": "candidate-1",
                            "location": {"bbox_px": {"x": 1, "y": 2, "width": 3, "height": 4}},
                            "assessment_status": "assessable",
                            "reference_diameter_px": 10.0,
                            "minimum_diameter_px": 7.25,
                            "percentage_narrowing": 27.5,
                            "severity": "Mild",
                            "measurement_method": "centerline_perpendicular_width_geodesic_reference",
                            "limitations": [],
                        }
                    ],
                }
                if modality == "coronary_angiography" and include_measurements
                else None
            ),
            mask_path="/tmp/report-test-vessel-mask.png",
            overlay_path="/tmp/report-test-stenosis-mask.png",
        )
        db.add(analysis)
        db.commit()
        db.refresh(analysis)
        return analysis.id


def test_json_report_download_for_xray(client, researcher):
    case = create_case(
        client, researcher, "REPORT-XRAY-001", "coronary_angiography"
    )
    persist_analysis(case["id"], "res@example.com", "coronary_angiography")

    response = client.get(
        f"/api/cases/{case['id']}/report/json",
        headers=researcher,
    )

    assert response.status_code == 200, response.text
    assert "attachment;" in response.headers["content-disposition"]
    assert response.headers["content-disposition"].endswith(
        f'case_report_{case["id"]}.json"'
    )

    report = response.json()
    assert report["case_id"] == case["id"]
    assert report["case_code"] == "REPORT-XRAY-001"
    assert report["patient_code"] == "P-REPORT-XRAY-001"
    assert report["modality"] == "coronary_angiography"
    assert report["analysis_status"] == "success"

    assert report["original_image_url"].endswith("/original")
    assert report["vessel_mask_url"].endswith("/vessel-mask")
    assert report["stenosis_mask_url"].endswith("/stenosis-mask")

    assert report["stenosis_measurement_method"] == "centerline_perpendicular_width_geodesic_reference"
    assert report["stenosis_reference_window_px"] == 40.0
    assert report["stenosis_branch_exclusion_radius_px"] == 1
    assert report["stenosis_minimum_reference_samples"] == 5
    assert report["candidate_percentage_narrowing"] == 27.5

    # X-ray reports must not contain CT geometry fields.
    ct_fields = {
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
    }
    assert ct_fields.isdisjoint(report.keys())

    # Reports must not expose internal storage paths or base64 image data.
    assert not any(key.endswith("_path") for key in report)
    assert not any("base64" in key.lower() for key in report)


def test_csv_report_download(client, researcher):
    case = create_case(
        client, researcher, "REPORT-CSV-001", "coronary_angiography"
    )
    persist_analysis(case["id"], "res@example.com", "coronary_angiography")

    response = client.get(
        f"/api/cases/{case['id']}/report/csv",
        headers=researcher,
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/csv")
    assert f'case_report_{case["id"]}.csv' in response.headers[
        "content-disposition"
    ]

    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert len(rows) == 1

    row = rows[0]
    assert row["case_id"] == str(case["id"])
    assert row["case_code"] == "REPORT-CSV-001"
    assert row["modality"] == "coronary_angiography"
    assert row["analysis_status"] == "success"
    assert row["original_image_url"].endswith("/original")
    assert row["stenosis_measurement_method"] == "centerline_perpendicular_width_geodesic_reference"
    assert row["stenosis_reference_selection"].startswith("Nearest same branch-free")
    assert row["stenosis_reference_window_px"] == "40.0"
    assert row["stenosis_branch_exclusion_radius_px"] == "1"
    assert row["stenosis_minimum_reference_samples"] == "5"

    # CT-only fields remain empty for X-ray.
    assert row["stenosis_pct"] == ""
    assert row["mean_diameter_mm"] == ""


def test_csv_report_leaves_new_metadata_empty_for_historical_analysis(client, researcher):
    case = create_case(client, researcher, "REPORT-CSV-HISTORICAL-001", "coronary_angiography")
    persist_analysis(
        case["id"],
        "res@example.com",
        "coronary_angiography",
        include_measurements=False,
    )

    response = client.get(
        f"/api/cases/{case['id']}/report/csv",
        headers=researcher,
    )

    assert response.status_code == 200, response.text
    row = list(csv.DictReader(io.StringIO(response.text)))[0]
    assert row["stenosis_measurement_method"] == ""
    assert row["stenosis_reference_selection"] == ""
    assert row["stenosis_reference_window_px"] == ""
    assert row["stenosis_branch_exclusion_radius_px"] == ""
    assert row["stenosis_minimum_reference_samples"] == ""


def test_json_report_includes_existing_ct_fields(client, researcher):
    case = create_case(client, researcher, "REPORT-CT-001", "ccta")
    persist_analysis(case["id"], "res@example.com", "ccta")

    response = client.get(
        f"/api/cases/{case['id']}/report/json",
        headers=researcher,
    )

    assert response.status_code == 200, response.text
    report = response.json()

    assert report["modality"] == "ccta"
    assert report["slice_index"] == 12
    assert report["foreground_pixels"] == 250
    assert report["stenosis_pct"] == 42.5
    assert report["severity_category"] == "experimental"

    # X-ray-only download URLs must not appear in CT reports.
    assert "original_image_url" not in report
    assert "vessel_mask_url" not in report
    assert "stenosis_mask_url" not in report


@pytest.mark.parametrize("format_name", ["json", "csv"])
def test_report_returns_404_without_successful_analysis(
    client, researcher, format_name
):
    case = create_case(
        client, researcher, f"REPORT-NO-ANALYSIS-{format_name}", "coronary_angiography"
    )

    response = client.get(
        f"/api/cases/{case['id']}/report/{format_name}",
        headers=researcher,
    )

    assert response.status_code == 404
    assert "successful analysis" in response.text.lower()


@pytest.mark.parametrize("format_name", ["json", "csv"])
def test_report_returns_404_for_missing_case(client, researcher, format_name):
    response = client.get(
        f"/api/cases/99999/report/{format_name}",
        headers=researcher,
    )

    assert response.status_code == 404


@pytest.mark.parametrize("format_name", ["json", "csv"])
def test_report_requires_authentication(client, format_name):
    response = client.get(f"/api/cases/1/report/{format_name}")
    assert response.status_code == 401
