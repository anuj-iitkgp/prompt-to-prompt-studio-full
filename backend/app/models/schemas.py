"""
app/models/schemas.py

Pydantic request/response models. Kept separate from db_models.py
(SQLAlchemy) on purpose - API contracts and DB schema are allowed to
diverge (e.g. we never accept `id`/`created_at` as input) and coupling
them makes future migrations (e.g. adding a column) accidentally break
the public API.
"""
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, Field, model_validator


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: Optional[str] = Field(default=None, max_length=2000)
    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=30.0)
    num_inference_steps: int = Field(default=50, ge=1, le=150)
    model: Optional[str] = None
    store_attention: bool = False


class EditRequest(BaseModel):
    """Prompt-to-Prompt edit. `prompt` is the original, `edited_prompt` is
    the target - mirrors the "red sports car" -> "blue sports car" example.
    """

    prompt: str = Field(..., min_length=1, max_length=2000)
    edited_prompt: str = Field(..., min_length=1, max_length=2000)
    edit_type: str = Field(default="replace", pattern="^(replace|refine|reweight)$")

    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)
    guidance_scale: float = Field(default=7.5, ge=1.0, le=30.0)
    num_inference_steps: int = Field(default=50, ge=1, le=150)
    model: Optional[str] = None

    cross_replace_steps: Union[float, Dict[str, Tuple[float, float]]] = 0.8
    self_replace_steps: float = Field(default=0.4, ge=0.0, le=1.0)

    # Local Blend (restrict the edit to specific words/regions)
    blend_words: Optional[List[List[str]]] = None
    blend_threshold: float = Field(default=0.3, ge=0.0, le=1.0)

    # Attention Re-weighting (only used when edit_type == "reweight")
    equalizer_words: Optional[List[str]] = None
    equalizer_values: Optional[List[float]] = None

    # Optional: reuse a previous generation's starting latent (from
    # /generate's response `latent_id`) so the edit shares the same
    # underlying image structure, as in the notebook's `latent=x_t`.
    source_latent_id: Optional[str] = None

    @model_validator(mode="after")
    def _check_reweight_fields(self) -> "EditRequest":
        if self.edit_type == "reweight" and (not self.equalizer_words or not self.equalizer_values):
            raise ValueError("edit_type='reweight' requires equalizer_words and equalizer_values.")
        return self


class ImageOut(BaseModel):
    url: str
    width: int
    height: int


class GenerateResponse(BaseModel):
    id: str
    image: ImageOut
    seed: int
    model: str
    latent_id: str
    prompt: str
    created_at: datetime


class EditResponse(BaseModel):
    id: str
    image: ImageOut
    original_image: Optional[ImageOut] = None
    seed: int
    model: str
    latent_id: str
    prompt: str
    edited_prompt: str
    edit_type: str
    created_at: datetime


class UploadResponse(BaseModel):
    upload_id: str
    url: str
    width: int
    height: int


class HistoryItem(BaseModel):
    id: str
    prompt: str
    edited_prompt: Optional[str]
    edit_type: Optional[str]
    seed: int
    model: str
    guidance_scale: float
    num_inference_steps: int
    image_url: str
    thumbnail_url: Optional[str]
    created_at: datetime

    model_config = {"from_attributes": True}


class HistoryListResponse(BaseModel):
    items: List[HistoryItem]
    total: int
    limit: int
    offset: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_id: Optional[str]
    device: Optional[str]
    version: str
