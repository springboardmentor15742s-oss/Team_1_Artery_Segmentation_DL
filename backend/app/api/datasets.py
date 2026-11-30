from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.api.deps import get_current_user
from app.models.models import User
from app.schemas.schemas import DatasetListOut, DatasetSampleListOut, DatasetSampleOut, DatasetSummaryOut
from app.services.dataset_service import (
    DatasetError,
    annotation_preview,
    image_preview,
    sample_detail,
    samples,
    summaries,
    summary,
)

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _error(exc: DatasetError) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))


@router.get("", response_model=DatasetListOut)
def list_datasets(_: User = Depends(get_current_user)):
    try:
        return {"items": summaries()}
    except DatasetError as exc:
        raise _error(exc) from exc


@router.get("/{dataset_id}/summary", response_model=DatasetSummaryOut)
def get_summary(dataset_id: str, _: User = Depends(get_current_user)):
    try:
        return summary(dataset_id)
    except (DatasetError, StopIteration) as exc:
        raise _error(DatasetError(str(exc))) from exc


@router.get("/{dataset_id}/samples", response_model=DatasetSampleListOut)
def list_samples(
    dataset_id: str,
    split: str | None = Query(default=None),
    search: str | None = Query(default=None, max_length=128),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    _: User = Depends(get_current_user),
):
    try:
        return samples(dataset_id, split=split, search=search, page=page, page_size=page_size)
    except DatasetError as exc:
        raise _error(exc) from exc


@router.get("/{dataset_id}/samples/{sample_id}", response_model=DatasetSampleOut)
def get_sample(dataset_id: str, sample_id: str, _: User = Depends(get_current_user)):
    try:
        return sample_detail(dataset_id, sample_id)
    except DatasetError as exc:
        raise _error(exc) from exc


@router.get("/{dataset_id}/samples/{sample_id}/preview/image")
def get_image_preview(dataset_id: str, sample_id: str, _: User = Depends(get_current_user)):
    try:
        return Response(content=image_preview(dataset_id, sample_id), media_type="image/png")
    except DatasetError as exc:
        raise _error(exc) from exc


@router.get("/{dataset_id}/samples/{sample_id}/preview/annotation")
def get_annotation_preview(dataset_id: str, sample_id: str, _: User = Depends(get_current_user)):
    try:
        return Response(content=annotation_preview(dataset_id, sample_id), media_type="image/png")
    except DatasetError as exc:
        raise _error(exc) from exc
