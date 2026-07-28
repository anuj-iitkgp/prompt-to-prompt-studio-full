"""
app/services/storage_service.py

Filesystem storage for generated + uploaded images. Deliberately dumb:
it knows nothing about prompts, models, or the DB - just "save this
PIL.Image, give me back a path and a URL". `history_service.py` and
`editor_service.py` compose this with DB writes / inference.
"""
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from PIL import Image

from app.config import get_settings

settings = get_settings()

THUMBNAIL_SIZE = (256, 256)


@dataclass
class SavedImage:
    id: str
    path: Path
    url: str
    width: int
    height: int


def _new_id() -> str:
    return uuid.uuid4().hex


def _url_for(relative_path: str) -> str:
    # Served by FastAPI's StaticFiles mount at /static (see app/main.py).
    return f"/static/{relative_path}"


def url_for_path(absolute_or_relative_path: str) -> str:
    """Converts a filesystem path (as stored in HistoryRecord.image_path)
    back into a `/static/...` URL. Used by /history, since the DB stores
    real paths (so the app still works if STORAGE_DIR moves) but the API
    response needs a browser-servable URL.
    """
    path = Path(absolute_or_relative_path)
    try:
        relative = path.resolve().relative_to(settings.STORAGE_DIR.resolve())
    except ValueError:
        # Already relative to STORAGE_DIR, or somehow outside it - fall
        # back to just the filename rather than raising.
        relative = path.name
    return _url_for(str(relative))


def save_generated_image(image: Image.Image, prefix: str = "gen") -> Tuple[SavedImage, SavedImage]:
    """Saves a full-size image plus a thumbnail. Returns (full, thumb)."""
    image_id = _new_id()
    filename = f"{prefix}_{image_id}.png"
    thumb_filename = f"{prefix}_{image_id}_thumb.png"

    full_path = settings.generated_dir / filename
    thumb_path = settings.generated_dir / thumb_filename

    image.save(full_path, format="PNG")

    thumb = image.copy()
    thumb.thumbnail(THUMBNAIL_SIZE)
    thumb.save(thumb_path, format="PNG")

    rel_dir = settings.GENERATED_DIR_NAME
    full = SavedImage(
        id=image_id, path=full_path, url=_url_for(f"{rel_dir}/{filename}"),
        width=image.width, height=image.height,
    )
    thumbnail = SavedImage(
        id=image_id, path=thumb_path, url=_url_for(f"{rel_dir}/{thumb_filename}"),
        width=thumb.width, height=thumb.height,
    )
    return full, thumbnail


def save_uploaded_image(image: Image.Image, original_filename: str) -> SavedImage:
    upload_id = _new_id()
    suffix = Path(original_filename).suffix.lower() or ".png"
    if suffix not in (".png", ".jpg", ".jpeg", ".webp"):
        suffix = ".png"
    filename = f"upload_{upload_id}{suffix}"
    path = settings.uploads_dir / filename

    # Normalize to RGB PNG on disk regardless of input mode/format, so
    # downstream code (VAE encode, thumbnailing) never has to special-case
    # palette/CMYK/RGBA uploads.
    image.convert("RGB").save(path, format="PNG" if suffix == ".png" else image.format or "PNG")

    rel_dir = settings.UPLOADS_DIR_NAME
    return SavedImage(
        id=upload_id, path=path, url=_url_for(f"{rel_dir}/{filename}"),
        width=image.width, height=image.height,
    )


def delete_image(path: str) -> None:
    p = Path(path)
    if p.exists() and p.is_file():
        p.unlink()
