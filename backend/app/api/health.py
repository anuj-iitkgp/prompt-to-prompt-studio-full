from fastapi import APIRouter

from app.config import get_settings
from app.models.schemas import HealthResponse
from app.services import editor_service

router = APIRouter(tags=["health"])
settings = get_settings()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=editor_service.is_loaded(),
        model_id=editor_service.current_model_id(),
        device=editor_service.current_device(),
        version=settings.APP_VERSION,
    )
