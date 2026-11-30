"""
cases.py — Imaging Cases Router
=================================
This file handles all case management API endpoints:
- GET    /api/cases         — List all cases for the logged-in user
- GET    /api/cases/{id}   — Get a specific case by ID
- PATCH  /api/cases/{id}   — Update a case (name, notes, status)
- DELETE /api/cases/{id}   — Delete a case

Only the user who created a case can view, update, or delete it.
(Admins can be given broader access in future milestones.)
"""

import os
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db_models import ImagingCase, User
from app.schemas.schemas import CaseResponse, CaseUpdate, CaseListResponse
from app.routers.auth import get_current_user

router = APIRouter(prefix="/api/cases", tags=["Case Management"])


@router.get(
    "",
    response_model=CaseListResponse,
    summary="List all imaging cases for the current user"
)
def list_cases(
    skip: int = Query(0, ge=0, description="Number of records to skip (for pagination)"),
    limit: int = Query(20, ge=1, le=100, description="Maximum number of cases to return"),
    status_filter: Optional[str] = Query(None, description="Filter by status"),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns a list of all imaging cases uploaded by the current user.
    Supports pagination with skip/limit and filtering by status.
    """
    query = db.query(ImagingCase).filter(ImagingCase.user_id == current_user.id)

    if status_filter:
        query = query.filter(ImagingCase.status == status_filter)

    total = query.count()
    cases = query.order_by(ImagingCase.created_at.desc()).offset(skip).limit(limit).all()

    return CaseListResponse(total=total, cases=cases)


@router.get(
    "/{case_id}",
    response_model=CaseResponse,
    summary="Get a specific imaging case by ID"
)
def get_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Returns the details of a specific imaging case.
    Users can only access their own cases.
    """
    case = db.query(ImagingCase).filter(
        ImagingCase.id == case_id,
        ImagingCase.user_id == current_user.id
    ).first()

    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID {case_id} was not found or you do not have permission to access it."
        )

    return case


@router.patch(
    "/{case_id}",
    response_model=CaseResponse,
    summary="Update a case's name, notes, or status"
)
def update_case(
    case_id: int,
    updates: CaseUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Update editable fields on an existing case.
    Only the case owner can update it.
    """
    case = db.query(ImagingCase).filter(
        ImagingCase.id == case_id,
        ImagingCase.user_id == current_user.id
    ).first()

    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID {case_id} was not found."
        )

    # Apply only the fields that were provided
    if updates.case_name is not None:
        case.case_name = updates.case_name.strip()
    if updates.notes is not None:
        case.notes = updates.notes
    if updates.status is not None:
        allowed_statuses = {"uploaded", "preprocessing", "ready", "analyzing", "analyzed", "failed"}
        if updates.status not in allowed_statuses:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid status. Allowed values: {', '.join(allowed_statuses)}"
            )
        case.status = updates.status

    db.commit()
    db.refresh(case)
    return case


@router.delete(
    "/{case_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a case and its uploaded image"
)
def delete_case(
    case_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Delete a case from the database and remove its image file from disk.
    This action is permanent.
    """
    case = db.query(ImagingCase).filter(
        ImagingCase.id == case_id,
        ImagingCase.user_id == current_user.id
    ).first()

    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Case with ID {case_id} was not found."
        )

    # Delete the physical image file from disk
    if os.path.exists(case.image_path):
        try:
            os.remove(case.image_path)
        except OSError as e:
            print(f"[WARNING] Could not delete file {case.image_path}: {e}")

    # Delete the database record (cascades to analysis_results)
    db.delete(case)
    db.commit()

    return {"message": f"Case '{case.case_name}' (ID: {case_id}) has been deleted successfully."}
