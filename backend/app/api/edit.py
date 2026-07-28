from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.models.database import get_db
from app.models.schemas import EditRequest, EditResponse, ImageOut
from app.services import editor_service, history_service, storage_service

router = APIRouter(tags=["edit"])


@router.post("/edit", response_model=EditResponse)
def edit(payload: EditRequest, db: Session = Depends(get_db)) -> EditResponse:
    try:
        editor = editor_service.get_editor(payload.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_latent = None
    if payload.source_latent_id:
        source_latent = editor_service.get_cached_latent(payload.source_latent_id)
        if source_latent is None:
            raise HTTPException(
                status_code=404,
                detail=f"No cached latent found for source_latent_id='{payload.source_latent_id}' "
                "(it may have expired, or /generate was never called with this id).",
            )

    try:
        result = editor.edit(
            prompts=[payload.prompt, payload.edited_prompt],
            edit_type=payload.edit_type,
            num_inference_steps=payload.num_inference_steps,
            guidance_scale=payload.guidance_scale,
            cross_replace_steps=payload.cross_replace_steps,
            self_replace_steps=payload.self_replace_steps,
            blend_words=payload.blend_words,
            blend_threshold=payload.blend_threshold,
            equalizer_words=payload.equalizer_words,
            equalizer_values=payload.equalizer_values,
            seed=payload.seed,
            latent=source_latent,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # `editor.edit` runs the batch [original, edited] together, so
    # result.images[0] is the reconstructed original and [1] is the edit -
    # both are returned so the frontend's before/after slider has a
    # matched pair generated from the *same* attention run.
    original_image, edited_image = result.images[0], result.images[1]

    edited_full, edited_thumb = storage_service.save_generated_image(edited_image, prefix="edit")
    original_full, _ = storage_service.save_generated_image(original_image, prefix="edit_src")
    latent_id = editor_service.cache_latent(result.latent)

    record = history_service.create_record(
        db,
        prompt=payload.prompt,
        edited_prompt=payload.edited_prompt,
        edit_type=payload.edit_type,
        seed=result.seed,
        model=editor.model_id,
        image_path=str(edited_full.path),
        thumbnail_path=str(edited_thumb.path),
        guidance_scale=payload.guidance_scale,
        num_inference_steps=payload.num_inference_steps,
        extra_metadata={
            "cross_replace_steps": payload.cross_replace_steps,
            "self_replace_steps": payload.self_replace_steps,
            "blend_words": payload.blend_words,
            "equalizer_words": payload.equalizer_words,
            "equalizer_values": payload.equalizer_values,
            "original_image_url": original_full.url,
        },
    )

    return EditResponse(
        id=record.id,
        image=ImageOut(url=edited_full.url, width=edited_full.width, height=edited_full.height),
        original_image=ImageOut(url=original_full.url, width=original_full.width, height=original_full.height),
        seed=result.seed,
        model=editor.model_id,
        latent_id=latent_id,
        prompt=payload.prompt,
        edited_prompt=payload.edited_prompt,
        edit_type=payload.edit_type,
        created_at=record.created_at,
    )
