"""
app/config.py

Central, env-driven configuration. Every path/setting that differs between
local dev, Docker, and prod (DB URL, storage dir, model id, CORS origins)
lives here so nothing is hardcoded deeper in the app.
"""
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- App metadata ---
    APP_NAME: str = "Prompt-to-Prompt Studio API"
    APP_VERSION: str = "0.1.0"
    ENV: str = "development"  # development | production
    DEBUG: bool = True

    # --- CORS ---
    CORS_ORIGINS: List[str] = ["http://localhost:3000"]

    # --- Storage (generated images, uploads) ---
    STORAGE_DIR: Path = Path("storage")
    GENERATED_DIR_NAME: str = "generated"
    UPLOADS_DIR_NAME: str = "uploads"

    # --- Database ---
    # SQLite by default; swap DATABASE_URL to a postgres:// DSN to migrate.
    # The service/model layer uses SQLAlchemy's ORM only (no SQLite-specific
    # SQL), so that swap requires no code changes - see models/database.py.
    DATABASE_URL: str = "sqlite:///./storage/app.db"

    # --- Diffusion model / inference ---
    DEFAULT_MODEL_ID: str = "CompVis/stable-diffusion-v1-4"
    ALLOWED_MODEL_IDS: List[str] = [
        "CompVis/stable-diffusion-v1-4",
        "runwayml/stable-diffusion-v1-5",
        "stabilityai/stable-diffusion-2-1-base",
    ]
    HF_TOKEN: Optional[str] = None
    DEVICE: Optional[str] = None  # None => auto-detect cuda/mps/cpu
    LOW_RESOURCE: bool = False
    MAX_INFERENCE_STEPS: int = 100
    DEFAULT_INFERENCE_STEPS: int = 50
    DEFAULT_GUIDANCE_SCALE: float = 7.5

    # Whether to actually load a model at process startup. Set to False for
    # running the API against endpoints that don't need it (e.g. local UI
    # dev, or CI) without needing a GPU / network access to the HF Hub.
    LOAD_MODEL_ON_STARTUP: bool = True

    @property
    def generated_dir(self) -> Path:
        return self.STORAGE_DIR / self.GENERATED_DIR_NAME

    @property
    def uploads_dir(self) -> Path:
        return self.STORAGE_DIR / self.UPLOADS_DIR_NAME

    def ensure_dirs(self) -> None:
        self.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        self.generated_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
