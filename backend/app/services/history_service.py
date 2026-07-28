"""
app/services/history_service.py

Thin CRUD wrapper around HistoryRecord. Kept separate so `api/history.py`
(and `api/generate.py` / `api/edit.py`, which write a record after each
successful run) never construct SQLAlchemy queries themselves.
"""
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.db_models import HistoryRecord


def create_record(
    db: Session,
    *,
    prompt: str,
    seed: int,
    model: str,
    image_path: str,
    guidance_scale: float,
    num_inference_steps: int,
    edited_prompt: Optional[str] = None,
    edit_type: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    source_upload_path: Optional[str] = None,
    thumbnail_path: Optional[str] = None,
    extra_metadata: Optional[dict] = None,
) -> HistoryRecord:
    record = HistoryRecord(
        prompt=prompt,
        edited_prompt=edited_prompt,
        edit_type=edit_type,
        negative_prompt=negative_prompt,
        seed=seed,
        model=model,
        image_path=image_path,
        thumbnail_path=thumbnail_path,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        source_upload_path=source_upload_path,
        extra_metadata=extra_metadata,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_records(db: Session, limit: int = 20, offset: int = 0) -> tuple[list[HistoryRecord], int]:
    total = db.scalar(select(func.count()).select_from(HistoryRecord)) or 0
    items = (
        db.execute(
            select(HistoryRecord).order_by(HistoryRecord.created_at.desc()).limit(limit).offset(offset)
        )
        .scalars()
        .all()
    )
    return list(items), total


def get_record(db: Session, record_id: str) -> Optional[HistoryRecord]:
    return db.get(HistoryRecord, record_id)


def delete_record(db: Session, record_id: str) -> bool:
    record = db.get(HistoryRecord, record_id)
    if record is None:
        return False
    db.delete(record)
    db.commit()
    return True
