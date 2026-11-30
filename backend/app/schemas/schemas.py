"""
schemas.py — Request and Response Data Validators
==================================================
Pydantic schemas define the "shape" of data coming in and going out of the API.

Think of schemas like application forms:
- They define exactly which fields are required and what type they must be.
- They automatically validate incoming data and give clear error messages.
- They prevent bad or dangerous data from reaching the database.

For example, if a registration form requires an email, Pydantic checks
that the submitted value is actually a valid email address format.

We have separate schemas for:
1. AUTH — user registration and login
2. CASES — creating and viewing imaging cases
3. UPLOAD — file upload responses
"""

from pydantic import BaseModel, EmailStr, field_validator, ConfigDict
from typing import Optional, List
from datetime import datetime, date
import re


# ============================================================
# AUTH SCHEMAS
# ============================================================

class UserRegister(BaseModel):
    """Data required to create a new account."""
    email: EmailStr                 # Must be a valid email format
    username: str                   # Display name
    password: str                   # Will be hashed before saving
    role: Optional[str] = "researcher"  # Default role

    @field_validator("username")
    @classmethod
    def username_must_be_valid(cls, v: str) -> str:
        """Username: 3-50 chars, letters/numbers/underscores only."""
        v = v.strip()
        if len(v) < 3:
            raise ValueError("Username must be at least 3 characters long.")
        if len(v) > 50:
            raise ValueError("Username must be 50 characters or fewer.")
        if not re.match(r"^[a-zA-Z0-9_]+$", v):
            raise ValueError("Username can only contain letters, numbers, and underscores.")
        return v

    @field_validator("password")
    @classmethod
    def password_must_be_strong(cls, v: str) -> str:
        """Password: minimum 8 characters."""
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        return v

    @field_validator("role")
    @classmethod
    def role_must_be_valid(cls, v: str) -> str:
        """Role must be one of the allowed values."""
        allowed = {"researcher", "clinician", "admin"}
        if v not in allowed:
            raise ValueError(f"Role must be one of: {', '.join(allowed)}")
        return v


class UserLogin(BaseModel):
    """Data required to log in."""
    email: EmailStr
    password: str


class UserResponse(BaseModel):
    """User data returned by the API (NEVER includes the password hash)."""
    id: int
    email: str
    username: str
    role: str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
    # from_attributes=True lets Pydantic read data from SQLAlchemy model objects


class TokenResponse(BaseModel):
    """Returned after a successful login."""
    access_token: str          # The JWT token string
    token_type: str = "bearer" # Always "bearer" for JWT
    user: UserResponse         # Basic info about the logged-in user


# ============================================================
# IMAGING CASE SCHEMAS
# ============================================================

class CaseCreate(BaseModel):
    """Data required to create a new imaging case (before upload)."""
    case_name: str
    modality: Optional[str] = "Retinal Fundus"
    anatomical_region: Optional[str] = "Retina"
    scan_date: Optional[date] = None
    notes: Optional[str] = None

    @field_validator("case_name")
    @classmethod
    def name_must_not_be_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Case name cannot be empty.")
        if len(v) > 255:
            raise ValueError("Case name must be 255 characters or fewer.")
        return v


class CaseResponse(BaseModel):
    """Case data returned by the API."""
    id: int
    user_id: int
    case_name: str
    modality: str
    anatomical_region: str
    scan_date: Optional[date]
    notes: Optional[str]
    image_path: str
    original_filename: str
    file_size_bytes: Optional[int]
    status: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class CaseUpdate(BaseModel):
    """Fields that can be updated on an existing case."""
    case_name: Optional[str] = None
    notes: Optional[str] = None
    status: Optional[str] = None


class CaseListResponse(BaseModel):
    """A paginated list of cases."""
    total: int
    cases: List[CaseResponse]


# ============================================================
# UPLOAD SCHEMAS
# ============================================================

class UploadResponse(BaseModel):
    """Response returned after a successful file upload."""
    message: str
    case_id: int
    filename: str
    file_size_bytes: int
    status: str


# ============================================================
# GENERAL / HEALTH CHECK SCHEMAS
# ============================================================

class HealthResponse(BaseModel):
    """Returned by the /health endpoint to confirm the API is running."""
    status: str
    version: str
    message: str


class ErrorResponse(BaseModel):
    """Standard error response format."""
    detail: str
