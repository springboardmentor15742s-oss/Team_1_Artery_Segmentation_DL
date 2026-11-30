"""
db_models.py — Database Table Definitions
==========================================
This file defines the structure of our database tables using SQLAlchemy.
Each Python class here = one table in the database.
Each class attribute = one column in that table.

Think of this like designing the columns in a spreadsheet:
- Table "users" has columns: id, email, username, hashed_password, role, etc.
- Table "imaging_cases" has columns: id, user_id, image_path, status, etc.

SQLAlchemy will automatically create these tables in SQLite when the app starts.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column, Integer, String, Boolean, DateTime,
    ForeignKey, Text, BigInteger, Date
)
from sqlalchemy.orm import relationship
from app.core.database import Base


class User(Base):
    """
    The 'users' table.
    Stores registered users of the application.

    Key security rules:
    - hashed_password stores ONLY the bcrypt hash, NEVER the real password.
    - email must be unique (no two users can share an email).
    """
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    email = Column(String(255), unique=True, index=True, nullable=False)
    username = Column(String(100), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)  # NEVER plain text!
    role = Column(String(20), default="researcher", nullable=False)
    # Roles: "researcher", "clinician", "admin"
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Relationship: one user can have many imaging cases
    # "cases" lets us do: user.cases to get all their uploaded cases
    cases = relationship("ImagingCase", back_populates="owner", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<User id={self.id} email={self.email} role={self.role}>"


class ImagingCase(Base):
    """
    The 'imaging_cases' table.
    Stores each uploaded medical image case.

    One user (researcher/clinician) can upload many cases.
    Each case belongs to exactly one user.

    Status flow:
    uploaded → processing → analyzed
                         → failed
    """
    __tablename__ = "imaging_cases"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # Foreign key: links this case to the user who uploaded it
    # ON DELETE CASCADE = if the user is deleted, their cases are deleted too
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)

    # Case metadata
    case_name = Column(String(255), nullable=False)
    modality = Column(String(50), default="Retinal Fundus", nullable=False)
    # e.g., "Retinal Fundus", "CT Angiography", "MRI"
    anatomical_region = Column(String(100), default="Retina", nullable=False)
    scan_date = Column(Date, nullable=True)  # When the original scan was taken
    notes = Column(Text, nullable=True)  # Optional researcher notes

    # File storage information
    image_path = Column(String(500), nullable=False)       # Where on disk
    original_filename = Column(String(255), nullable=False) # Original name from upload
    file_size_bytes = Column(BigInteger, nullable=True)     # File size in bytes

    # Analysis status
    status = Column(String(50), default="uploaded", nullable=False)
    # Values: "uploaded", "preprocessing", "ready", "analyzing", "analyzed", "failed"

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )
    updated_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Relationship back to User
    owner = relationship("User", back_populates="cases")

    # Relationship to analysis results (for future milestones)
    analysis_results = relationship(
        "AnalysisResult",
        back_populates="case",
        cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<ImagingCase id={self.id} name={self.case_name} status={self.status}>"


class AnalysisResult(Base):
    """
    The 'analysis_results' table.
    Placeholder for future milestones when we add AI segmentation.

    In Milestone 1, this table exists but will be empty.
    The AI model will populate it in later milestones.
    """
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # Foreign key: which case was analyzed
    case_id = Column(
        Integer,
        ForeignKey("imaging_cases.id", ondelete="CASCADE"),
        nullable=False
    )

    model_version = Column(String(50), nullable=True)
    # e.g., "UNet-v1", "SegNet-v2"

    result_path = Column(String(500), nullable=True)
    # Path to the saved segmentation mask / output image

    analysis_status = Column(String(50), default="pending", nullable=False)
    # Values: "pending", "running", "completed", "failed"

    dice_score = Column(String(20), nullable=True)
    # Segmentation accuracy metric (added in future milestone)

    notes = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False
    )

    # Relationship back to ImagingCase
    case = relationship("ImagingCase", back_populates="analysis_results")

    def __repr__(self):
        return f"<AnalysisResult id={self.id} case_id={self.case_id} status={self.analysis_status}>"
