from fastapi import APIRouter, UploadFile

from app.models.schemas import UploadResponse
from app.services import storage_service
from app.utils.image_utils import read_upload_as_image

router = APIRouter(tags=["upload"])


@router.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile) -> UploadResponse:
    image = await read_upload_as_image(file)
    saved = storage_service.save_uploaded_image(image, original_filename=file.filename or "upload.png")
    return UploadResponse(upload_id=saved.id, url=saved.url, width=saved.width, height=saved.height)
