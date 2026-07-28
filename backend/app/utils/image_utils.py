"""
app/utils/image_utils.py
"""
import io

from fastapi import HTTPException, UploadFile
from PIL import Image

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


async def read_upload_as_image(file: UploadFile) -> Image.Image:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 15MB).")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {exc}") from exc
    return image.convert("RGB")


def round_to_multiple_of_8(value: int) -> int:
    """Stable Diffusion's VAE downsamples by 8x; height/width must be
    multiples of 8 or `latent2image` will silently misalign - this
    normalizes uploaded image sizes before they hit the pipeline.
    """
    return max(8, (value // 8) * 8)
