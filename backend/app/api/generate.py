from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.schemas import GenerateRequest, GenerateResponse, ImageOut
from app.services import editor_service, history_service, storage_service

router = APIRouter(tags=["generate"])


@router.post("/generate", response_model=GenerateResponse)
def generate(payload: GenerateRequest, db: Session = Depends(get_db)) -> GenerateResponse:
    try:
        editor = editor_service.get_editor(payload.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    result = editor.generate(
        prompt=payload.prompt,
        negative_prompt=payload.negative_prompt,
        seed=payload.seed,
        num_inference_steps=payload.num_inference_steps,
        guidance_scale=payload.guidance_scale,
        store_attention=payload.store_attention,
    )

    image = result.images[0]
    full, thumb = storage_service.save_generated_image(image, prefix="gen")
    latent_id = editor_service.cache_latent(result.latent)

    record = history_service.create_record(
        db,
        prompt=payload.prompt,
        negative_prompt=payload.negative_prompt,
        seed=result.seed,
        model=editor.model_id,
        image_path=str(full.path),
        thumbnail_path=str(thumb.path),
        guidance_scale=payload.guidance_scale,
        num_inference_steps=payload.num_inference_steps,
    )

    return GenerateResponse(
        id=record.id,
        image=ImageOut(url=full.url, width=full.width, height=full.height),
        seed=result.seed,
        model=editor.model_id,
        latent_id=latent_id,
        prompt=payload.prompt,
        created_at=record.created_at,
    )
