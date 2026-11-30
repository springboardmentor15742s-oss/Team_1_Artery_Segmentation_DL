"""
upload.py — Medical Image Upload Router
=========================================
This file handles the image upload workflow:
- POST /api/upload/case  — Upload an image and create a new case

Upload Flow:
1. User selects an image file in the frontend
2. Frontend sends the file + case details to this endpoint
3. Backend validates: file type, file size, form fields
4. Backend generates a safe, unique filename (prevents security issues)
5. Backend saves the file to the uploads/ folder on disk
6. Backend records the case metadata in the database
7. Backend returns success with the new case ID
8. (Optional) Backend runs basic preprocessing in the background

Security measures:
- Only allowed file extensions are accepted
- File size is limited
- User-provided filenames are NEVER used directly (prevents path traversal)
- Files are saved to a controlled directory
- Only the logged-in user can upload (requires JWT)
"""

import os
import uuid
import shutil
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.config import settings
from app.models.db_models import ImagingCase, User
from app.schemas.schemas import CaseResponse, UploadResponse
from app.routers.auth import get_current_user
from app.services.image_service import run_basic_preprocessing

router = APIRouter(prefix="/api/upload", tags=["Image Upload"])


def validate_image_file(file: UploadFile) -> None:
    """
    Check that the uploaded file is an acceptable image type and size.
    Raises HTTPException with a clear message if validation fails.
    """
    # Check file extension
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    allowed = settings.get_allowed_extensions()

    if ext not in allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"File type '{ext}' is not supported. "
                f"Allowed types: {', '.join(allowed)}. "
                "For medical images, please use .tif, .tiff, .png, or .jpg."
            )
        )


def generate_safe_filename(original_filename: str, user_id: int) -> str:
    """
    Generate a unique, safe filename for storing on disk.

    We NEVER use the original filename directly because:
    - It could contain special characters or path separators (security risk)
    - Two users might upload files with the same name

    Format: {user_id}_{uuid4}.{extension}
    Example: 5_a3f2b1c4-8e21-4d5a-9b3f-1234567890ab.tif
    """
    ext = os.path.splitext(original_filename)[1].lower()
    unique_id = str(uuid.uuid4())
    return f"{user_id}_{unique_id}{ext}"


@router.post(
    "/case",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a medical image and create a new case"
)
async def upload_case(
    file: UploadFile = File(..., description="The medical image file to upload"),
    case_name: str = Form(..., description="A name for this case"),
    modality: str = Form("Retinal Fundus", description="Imaging modality"),
    anatomical_region: str = Form("Retina", description="Anatomical region imaged"),
    scan_date: Optional[str] = Form(None, description="Date of scan (YYYY-MM-DD)"),
    notes: Optional[str] = Form(None, description="Additional notes"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Upload a medical image file and create a new imaging case.

    Accepts: .png, .jpg, .jpeg, .tif, .tiff, .gif, .bmp
    Max size: 50 MB (configurable in .env)

    Requires: Valid JWT token in Authorization header
    """
    # 1. Validate the file
    validate_image_file(file)

    # 2. Read the file content to check its size
    file_content = await file.read()
    file_size = len(file_content)

    if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
        max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File is too large. Maximum allowed size is {max_mb:.0f} MB."
        )

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file appears to be empty."
        )

    # 3. Create the upload directory if it doesn't exist
    upload_dir = settings.get_upload_path()
    os.makedirs(upload_dir, exist_ok=True)

    # 4. Generate a safe, unique filename
    safe_filename = generate_safe_filename(file.filename or "image.png", current_user.id)
    file_path = os.path.join(upload_dir, safe_filename)

    # 5. Save the file to disk
    try:
        with open(file_path, "wb") as f:
            f.write(file_content)
    except OSError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not save the file on the server: {str(e)}"
        )

    # 6. Parse scan_date if provided
    parsed_scan_date = None
    if scan_date:
        try:
            parsed_scan_date = date.fromisoformat(scan_date)
        except ValueError:
            pass  # Invalid date format — ignore, it's optional

    # 7. Create the database record
    new_case = ImagingCase(
        user_id=current_user.id,
        case_name=case_name.strip(),
        modality=modality,
        anatomical_region=anatomical_region,
        scan_date=parsed_scan_date,
        notes=notes,
        image_path=file_path,
        original_filename=file.filename or safe_filename,
        file_size_bytes=file_size,
        status="uploaded"
    )

    db.add(new_case)
    db.commit()
    db.refresh(new_case)

    # 8. Run basic preprocessing (saves a processed version, updates status)
    try:
        run_basic_preprocessing(new_case.id, file_path, db)
    except Exception as e:
        # Preprocessing failure should NOT block the upload response
        # The image is uploaded; preprocessing can be retried later
        print(f"[WARNING] Preprocessing failed for case {new_case.id}: {e}")

    return UploadResponse(
        message="Image uploaded successfully.",
        case_id=new_case.id,
        filename=file.filename or safe_filename,
        file_size_bytes=file_size,
        status=new_case.status
    )
