import enum
from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import inspect as sqlalchemy_inspect
from sqlalchemy.orm import Mapped, deferred, mapped_column, object_session, relationship
from sqlalchemy.types import TypeDecorator

from app.db.session import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UTCDateTime(TypeDecorator[datetime]):
    """Store UTC datetimes and return timezone-aware UTC values.

    SQLite has no timezone-aware datetime storage and historically stripped the
    UTC offset from this application's values. Existing naive rows therefore
    represent UTC and are normalized to aware UTC when read.
    """

    impl = DateTime
    cache_ok = True

    def load_dialect_impl(self, dialect):
        return dialect.type_descriptor(DateTime(timezone=dialect.name != "sqlite"))

    def process_bind_param(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.astimezone(timezone.utc)
        if dialect.name == "sqlite":
            return value.replace(tzinfo=None)
        return value

    def process_result_value(self, value: datetime | None, dialect):
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class Role(str, enum.Enum):
    clinician = "clinician"
    researcher = "researcher"
    data_scientist = "data_scientist"
    admin = "admin"


class CaseStatus(str, enum.Enum):
    created = "created"
    uploaded = "uploaded"
    preprocessed = "preprocessed"
    analyzed = "analyzed"
    failed = "failed"


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    hashed_password: Mapped[str] = mapped_column(String(255))
    role: Mapped[Role] = mapped_column(Enum(Role, native_enum=False, length=32), default=Role.researcher)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class Patient(Base):
    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # pseudonymous only
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    gender: Mapped[str | None] = mapped_column(String(32), nullable=True)
    medical_history: Mapped[str | None] = mapped_column(Text, nullable=True)
    risk_factors: Mapped[str | None] = mapped_column(Text, nullable=True)
    clinical_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    cases: Mapped[list["Case"]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class Case(Base):
    __tablename__ = "cases"
    id: Mapped[int] = mapped_column(primary_key=True)
    case_code: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    modality: Mapped[str] = mapped_column(String(64), default="coronary_angiography")
    scan_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    anatomical_region: Mapped[str | None] = mapped_column(String(128), nullable=True)
    coronary_dominance: Mapped[str | None] = mapped_column(String(32), nullable=True)
    image_quality: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[CaseStatus] = mapped_column(
        Enum(CaseStatus, native_enum=False, length=32), default=CaseStatus.created
    )
    model_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    patient: Mapped[Patient] = relationship(back_populates="cases")
    images: Mapped[list["Image"]] = relationship(back_populates="case", cascade="all, delete-orphan")
    analyses: Mapped[list["AnalysisResult"]] = relationship(back_populates="case", cascade="all, delete-orphan")


class Image(Base):
    __tablename__ = "images"
    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    storage_key: Mapped[str] = mapped_column(String(64), unique=True)  # folder name under the case
    original_path: Mapped[str] = mapped_column(String(512))
    processed_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    file_format: Mapped[str] = mapped_column(String(16))  # nii | nii.gz | zip
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    original_shape: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [x, y, z] voxels
    voxel_spacing_mm: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [x, y, z]
    processed_shape: Mapped[list | None] = mapped_column(JSON, nullable=True)
    processed_spacing_mm: Mapped[list | None] = mapped_column(JSON, nullable=True)
    uploaded_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    uploaded_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    case: Mapped[Case] = relationship(back_populates="images")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    action: Mapped[str] = mapped_column(String(64))
    resource: Mapped[str] = mapped_column(String(64))
    resource_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    timestamp: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)


class AnalysisResult(Base):
    """Persisted result of a single-slice AI segmentation analysis."""
    __tablename__ = "analysis_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))          # "success" | "failed" | "partial"
    slice_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    inference_duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Storage paths
    mask_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    overlay_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # Segmentation summary
    foreground_pixels: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Vessel morphology (may be absent when no vessel is detected)
    centerline_status: Mapped[str | None] = mapped_column(String(64), nullable=True)
    centerline_px: Mapped[int | None] = mapped_column(Integer, nullable=True)
    mean_diameter_px: Mapped[float | None] = mapped_column(Float, nullable=True)
    mean_diameter_mm: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Stenosis geometry (requires vessel morphology)
    mld_px: Mapped[float | None] = mapped_column(Float, nullable=True)
    mld_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_diameter_px: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_diameter_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    stenosis_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    _stenosis_measurements: Mapped[dict | None] = deferred(
        mapped_column("stenosis_measurements", JSON, nullable=True)
    )

    @property
    def stenosis_measurements(self) -> dict | None:
        """Return measurements while tolerating databases before migration 0005."""
        session = object_session(self)
        if session is None:
            return self._stenosis_measurements
        try:
            columns = sqlalchemy_inspect(session.bind).get_columns("analysis_results")
        except Exception:
            return None
        if not any(column.get("name") == "stenosis_measurements" for column in columns):
            return None
        return self._stenosis_measurements

    @stenosis_measurements.setter
    def stenosis_measurements(self, value: dict | None) -> None:
        self._stenosis_measurements = value

    # Spatial calibration
    pixel_spacing_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    physical_spacing_available: Mapped[bool] = mapped_column(Boolean, default=False)

    # Error info
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))

    # Relationships
    case: Mapped["Case"] = relationship(back_populates="analyses")
    image: Mapped["Image"] = relationship()


class XRayExplanation(Base):
    """Persisted Grad-CAM and mask-geometry explanation for one X-ray image."""

    __tablename__ = "xray_explanations"
    __table_args__ = (UniqueConstraint("case_id", "image_id", name="uq_xray_explanation_case_image"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    case_id: Mapped[int] = mapped_column(ForeignKey("cases.id"), index=True)
    image_id: Mapped[int] = mapped_column(ForeignKey("images.id"), index=True)
    status: Mapped[str] = mapped_column(String(32), default="success")

    method: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(128))
    model_architecture: Mapped[str] = mapped_column(String(128))
    target_layer: Mapped[str] = mapped_column(String(128))
    target_type: Mapped[str] = mapped_column(String(128))
    target_description: Mapped[str] = mapped_column(Text)
    normalization: Mapped[str] = mapped_column(String(128))
    original_dimensions: Mapped[dict] = mapped_column(JSON)
    model_input_shape: Mapped[list] = mapped_column(JSON)
    explanation_duration_ms: Mapped[float] = mapped_column(Float)

    heatmap_path: Mapped[str] = mapped_column(String(512))
    overlay_path: Mapped[str] = mapped_column(String(512))
    centerline_overlay_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    candidate_heatmap_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    candidate_localization_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    geometry_status: Mapped[str] = mapped_column(String(32), default="unavailable")
    geometry_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    geometry_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    disclaimer: Mapped[str] = mapped_column(Text)
    source_sha256: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))

    case: Mapped["Case"] = relationship()
    image: Mapped["Image"] = relationship()


class Notification(Base):
    """Account-scoped event notification."""

    __tablename__ = "notifications"
    __table_args__ = (
        UniqueConstraint("user_id", "dedupe_key", name="uq_notification_user_dedupe"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    event_type: Mapped[str] = mapped_column(String(64), index=True)
    title: Mapped[str] = mapped_column(String(255))
    message: Mapped[str] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(String(16), default="info")
    case_id: Mapped[int | None] = mapped_column(ForeignKey("cases.id"), nullable=True, index=True)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("images.id"), nullable=True, index=True)
    analysis_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_results.id"), nullable=True)
    xai_explanation_id: Mapped[int | None] = mapped_column(ForeignKey("xray_explanations.id"), nullable=True)
    is_read: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, index=True)
    read_at: Mapped[datetime | None] = mapped_column(UTCDateTime(), nullable=True)
    dedupe_key: Mapped[str | None] = mapped_column(String(255), nullable=True)
