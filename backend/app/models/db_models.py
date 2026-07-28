"""
app/models/db_models.py

One table (`history`) covers both plain generations and Prompt-to-Prompt
edits: a plain generation just has `edited_prompt = NULL` and
`edit_type = NULL`. Keeping them in one table (instead of two) is what
lets /history and /gallery return a single unified, chronologically
sortable feed.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.models.database import Base


def _uuid() -> str:
    return uuid.uuid4().hex


class HistoryRecord(Base):
    __tablename__ = "history"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)

    # Core prompt-to-prompt fields (explicitly requested):
    prompt: Mapped[str] = mapped_column(String, nullable=False)
    edited_prompt: Mapped[str | None] = mapped_column(String, nullable=True)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    model: Mapped[str] = mapped_column(String, nullable=False)
    image_path: Mapped[str] = mapped_column(String, nullable=False)

    # Extra fields needed to make /history and the Gallery actually useful:
    edit_type: Mapped[str | None] = mapped_column(String, nullable=True)  # replace|refine|reweight|None
    negative_prompt: Mapped[str | None] = mapped_column(String, nullable=True)
    guidance_scale: Mapped[float] = mapped_column(Float, nullable=False)
    num_inference_steps: Mapped[int] = mapped_column(Integer, nullable=False)
    source_upload_path: Mapped[str | None] = mapped_column(String, nullable=True)
    thumbnail_path: Mapped[str | None] = mapped_column(String, nullable=True)
    extra_metadata: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
