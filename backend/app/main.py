"""
app/main.py

FastAPI entrypoint. Deliberately thin: it wires config -> DB -> routers
and does nothing else. All business logic lives in app/services/, all
request/response validation in app/models/schemas.py, all routes in
app/api/.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import edit, generate, health, history, upload
from app.config import get_settings
from app.models.database import init_db
from app.services import editor_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("prompt_to_prompt_api")

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    init_db()
    logger.info("Database initialized at %s", settings.DATABASE_URL)

    if settings.LOAD_MODEL_ON_STARTUP:
        logger.info("Loading model '%s' ...", settings.DEFAULT_MODEL_ID)
        editor_service.load(settings.DEFAULT_MODEL_ID)
        logger.info("Model loaded on device: %s", editor_service.current_device())
    else:
        logger.info("LOAD_MODEL_ON_STARTUP=False - model will load lazily on first request.")

    yield
    # (no teardown needed: no external connections to close beyond what
    # SQLAlchemy's engine/session already manage per-request)


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(settings.STORAGE_DIR)), name="static")

app.include_router(health.router)
app.include_router(generate.router)
app.include_router(edit.router)
app.include_router(upload.router)
app.include_router(history.router)
