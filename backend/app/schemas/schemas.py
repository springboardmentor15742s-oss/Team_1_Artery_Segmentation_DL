import re
from datetime import date, datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_serializer, field_validator

from app.models.models import CaseStatus, Role


class TimestampJSONModel(BaseModel):
    @field_serializer("*", when_used="json")
    def serialize_utc_datetime(self, value: Any) -> Any:
        """Emit explicit UTC offsets while preserving existing schema fields."""
        if not isinstance(value, datetime):
            return value
        normalized = (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
        return normalized.isoformat().replace("+00:00", "Z")


class ORM(TimestampJSONModel):
    model_config = ConfigDict(from_attributes=True)


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=8)
    role: Role = Role.researcher

    @field_validator("password")
    @classmethod
    def _bcrypt_limit(cls, v: str) -> str:
        if not re.fullmatch(r"(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[^A-Za-z0-9]).{8,}", v):
            raise ValueError(
                "password must be at least 8 characters and include uppercase, lowercase, number, and special character"
            )
        if len(v.encode("utf-8")) > 72:
            raise ValueError("password must be at most 72 bytes")
        return v


class UserOut(ORM):
    id: int
    email: EmailStr
    full_name: str
    role: Role
    is_active: bool


class RoleUpdate(BaseModel):
    role: Role


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class PatientIn(BaseModel):
    patient_code: str = Field(min_length=1, max_length=64)  # pseudonymous ID, e.g. P-0001
    age: int | None = Field(default=None, ge=0, le=130)
    gender: str | None = None
    medical_history: str | None = None
    risk_factors: str | None = None
    clinical_notes: str | None = None


class PatientOut(PatientIn, ORM):
    id: int
    created_at: datetime


class CaseIn(BaseModel):
    case_code: str = Field(min_length=1, max_length=64)
    patient_id: int
    modality: str = "coronary_angiography"
    scan_date: date | None = None
    anatomical_region: str | None = None
    coronary_dominance: str | None = None
    image_quality: str | None = None


class CaseUpdate(BaseModel):
    modality: str | None = None
    scan_date: date | None = None
    anatomical_region: str | None = None
    coronary_dominance: str | None = None
    image_quality: str | None = None


class ImageOut(ORM):
    id: int
    case_id: int
    file_format: str
    size_bytes: int
    original_shape: list[int] | None
    voxel_spacing_mm: list[float] | None
    processed_shape: list[int] | None
    processed_spacing_mm: list[float] | None
    uploaded_at: datetime


class CaseOut(ORM):
    id: int
    case_code: str
    patient_id: int
    modality: str
    scan_date: date | None
    anatomical_region: str | None
    coronary_dominance: str | None
    image_quality: str | None
    status: CaseStatus
    model_version: str | None
    created_at: datetime
    images: list[ImageOut] = []


# ---------------------------------------------------------------------------
# AI Analysis schemas
# ---------------------------------------------------------------------------

class AnalysisRequest(BaseModel):
    image_id: int
    model_name: str = Field(default="attention_unet", pattern="^(attention_unet|unet)$")
    slice_index: int | None = Field(default=None, ge=0)


class AnalysisOut(ORM):
    id: int
    case_id: int
    image_id: int
    model_name: str
    status: str
    slice_index: int | None

    # Timing
    inference_duration_ms: float | None

    # Segmentation
    foreground_pixels: int | None

    # Vessel morphology
    centerline_status: str | None
    centerline_px: int | None
    mean_diameter_px: float | None
    mean_diameter_mm: float | None

    # Stenosis geometry
    mld_px: float | None
    mld_mm: float | None
    reference_diameter_px: float | None
    reference_diameter_mm: float | None
    stenosis_pct: float | None
    severity_category: str | None
    stenosis_measurements: dict[str, Any] | None = None

    # Spatial info
    pixel_spacing_mm: float | None
    physical_spacing_available: bool

    # Metadata
    error_message: str | None
    created_at: datetime

    # Research disclaimer — always present in the response
    disclaimer: str = (
        "RESEARCH PROTOTYPE — NOT FOR CLINICAL USE. "
        "All measurements are geometric estimates from a research model "
        "and have not been validated for diagnostic or therapeutic decisions."
    )


# ---------------------------------------------------------------------------
# X-ray Angiography (ARCADE) Analysis schemas
# ---------------------------------------------------------------------------

class XRayModelOutput(BaseModel):
    """Per-model segmentation output for 2D X-ray angiography."""

    model_name: str = Field(..., description="Canonical model identifier used for inference.")
    task: str = Field(
        ...,
        description="Segmentation task ('vessel_segmentation' or 'stenosis_candidate_segmentation').",
    )
    is_experimental: bool = Field(..., description="Whether this model output is experimental.")
    threshold: float = Field(..., description="Probability threshold applied to generate the binary mask.")
    inference_duration_ms: float = Field(..., description="CPU forward-pass inference time in milliseconds.")
    foreground_pixels_128: int = Field(..., description="Foreground pixel count at 128x128 model resolution.")
    foreground_pixels_native: int = Field(..., description="Foreground pixel count at original image resolution.")
    mask_png_base64: str = Field(
        ...,
        description="Native-resolution binary segmentation mask encoded as a base64 PNG string.",
    )


class XRayAnalysisOut(BaseModel):
    """Structured response for combined ARCADE X-ray vessel and stenosis-candidate inference."""

    modality: str = Field(default="xray", description="Imaging modality ('xray').")
    device: str = Field(..., description="Compute device used for inference (e.g., 'cpu').")
    original_dimensions: dict[str, int] = Field(
        ...,
        description="Original uploaded image dimensions as {'height': H, 'width': W}.",
    )
    model_input_shape: list[int] = Field(
        ...,
        description="Model input spatial dimensions [H, W] used during inference.",
    )
    total_inference_duration_ms: float = Field(
        ...,
        description="Combined inference duration for both models in milliseconds.",
    )
    vessel_segmentation: XRayModelOutput = Field(
        ...,
        description="Primary ARCADE coronary vessel segmentation output.",
    )
    stenosis_candidate: XRayModelOutput = Field(
        ...,
        description="Experimental ARCADE stenosis-candidate segmentation output.",
    )
    stenosis_assessment: dict[str, Any] | None = Field(
        default=None,
        description="Experimental pixel-space candidate measurements; not a clinical severity classifier.",
    )
    disclaimer: str = Field(
        default=(
            "RESEARCH PROTOTYPE — NOT FOR CLINICAL USE. "
            "The stenosis-candidate output is experimental (previously reported weak Dice performance) "
            "and is NOT a clinical diagnosis, validated stenosis detection, or quantitative severity grading."
        ),
        description="Mandatory clinical safety and experimental-status disclaimer.",
    )


class XRayGeometryMetadata(BaseModel):
    """Structured metadata for experimental mask-derived X-ray geometry."""

    geometry_method: str
    mask_shape: list[int]
    centerline_pixels: int
    centerline_components: int
    mask_components: int
    endpoints: int
    branchpoints: int
    branchpoint_interpretation: str
    centerline_status: str
    reference_percentile: float
    aggregate_reference_radius_px: float | None
    narrowing_radius_fraction: float
    min_centerline_pixels: int
    component_profiles: list[dict[str, Any]]
    candidate_pixels: int
    candidate_regions: list[dict[str, Any]]
    explainability_distinction: str
    physical_measurements_available: bool
    disclaimer: str


class XRayExplainOut(TimestampJSONModel):
    """Response for global vessel-segmentation Grad-CAM."""

    modality: str = "xray"
    method: str
    model_name: str
    model_architecture: str
    target_layer: str
    target_type: str
    target_description: str
    normalization: str
    original_dimensions: dict[str, int]
    model_input_shape: list[int]
    explanation_duration_ms: float
    heatmap_png_base64: str
    overlay_png_base64: str
    geometry_status: Literal["success", "unavailable"] = "unavailable"
    geometry_error: str | None = None
    centerline_overlay_png_base64: str | None = None
    candidate_heatmap_png_base64: str | None = None
    candidate_localization_png_base64: str | None = None
    geometry: XRayGeometryMetadata | None = None
    explanation_id: int | None = None
    case_id: int | None = None
    image_id: int | None = None
    created_at: datetime | None = None
    persisted: bool = False
    disclaimer: str = (
        "This attribution map explains the selected vessel-segmentation output. "
        "It is not a diagnosis and does not establish stenosis or clinical causality."
    )


class DatasetSummaryOut(BaseModel):
    dataset_id: str
    task: str
    display_name: str
    splits: list[str]
    image_count: int
    annotation_count: int
    annotation_file_count: int
    dimensions: dict[str, int] | None = None
    quality_warnings: list[str] = Field(default_factory=list)


class DatasetListOut(BaseModel):
    items: list[DatasetSummaryOut]


class DatasetSampleOut(BaseModel):
    sample_id: str
    dataset_id: str
    task: str
    split: str
    file_name: str
    image_id: int | str | None
    width: int | None
    height: int | None
    image_format: str | None
    annotation_count: int
    has_annotations: bool
    annotation_file_available: bool
    categories: list[dict[str, Any]] = Field(default_factory=list)
    annotations: list[dict[str, Any]] | None = None


class DatasetSampleListOut(BaseModel):
    items: list[DatasetSampleOut]
    total: int
    page: int
    page_size: int


class NotificationOut(ORM):
    id: int
    user_id: int
    event_type: str
    title: str
    message: str
    severity: str
    case_id: int | None = None
    image_id: int | None = None
    analysis_id: int | None = None
    xai_explanation_id: int | None = None
    is_read: bool
    created_at: datetime
    read_at: datetime | None = None
    dedupe_key: str | None = None


class NotificationListOut(BaseModel):
    items: list[NotificationOut]
    total: int
    page: int
    page_size: int
    unread_count: int


class NotificationUnreadCountOut(BaseModel):
    unread_count: int


class ReadAllOut(BaseModel):
    updated: int
