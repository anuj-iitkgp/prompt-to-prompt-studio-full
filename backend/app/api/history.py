from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.schemas import HistoryItem, HistoryListResponse
from app.services import history_service, storage_service

router = APIRouter(tags=["history"])


def _to_item(record) -> HistoryItem:
    return HistoryItem(
        id=record.id,
        prompt=record.prompt,
        edited_prompt=record.edited_prompt,
        edit_type=record.edit_type,
        seed=record.seed,
        model=record.model,
        guidance_scale=record.guidance_scale,
        num_inference_steps=record.num_inference_steps,
        image_url=storage_service.url_for_path(record.image_path),
        thumbnail_url=storage_service.url_for_path(record.thumbnail_path) if record.thumbnail_path else None,
        created_at=record.created_at,
    )


@router.get("/history", response_model=HistoryListResponse)
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    items, total = history_service.list_records(db, limit=limit, offset=offset)
    return HistoryListResponse(items=[_to_item(r) for r in items], total=total, limit=limit, offset=offset)


@router.delete("/history/{record_id}", status_code=204)
def delete_history_item(record_id: str, db: Session = Depends(get_db)) -> None:
    record = history_service.get_record(db, record_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"No history record with id '{record_id}'.")

    storage_service.delete_image(record.image_path)
    if record.thumbnail_path:
        storage_service.delete_image(record.thumbnail_path)

    history_service.delete_record(db, record_id)
