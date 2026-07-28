"""
app/services/editor_service.py

Owns the one expensive resource in this app: the loaded Stable Diffusion
pipeline. FastAPI's lifespan hook (see app/main.py) calls `load()` once at
startup; every request goes through `get_editor_service()` to reuse it -
we deliberately never construct a new `PromptToPromptEditor` per-request,
since that would reload multi-GB weights on every call.

Also holds a small in-memory cache mapping `latent_id -> starting latent
tensor`, so a client can call /generate, then /edit with
`source_latent_id` to edit that exact image - mirroring the notebook
pattern of passing `latent=x_t` from one `run_and_display` call into the
next. This cache is intentionally process-local and unbounded-but-capped
(see MAX_CACHED_LATENTS); a multi-worker/production deployment should
swap this for Redis (same interface, see the `LatentCache` protocol
below) - noted in the README's Future Improvements.
"""
import threading
import uuid
from collections import OrderedDict
from typing import Optional

import torch

from app.config import get_settings
from prompt_to_prompt import PromptToPromptEditor

settings = get_settings()

MAX_CACHED_LATENTS = 200

_lock = threading.Lock()
_editor: Optional[PromptToPromptEditor] = None
_current_model_id: Optional[str] = None
_latent_cache: "OrderedDict[str, torch.Tensor]" = OrderedDict()


class ModelNotLoadedError(RuntimeError):
    pass


def load(model_id: Optional[str] = None) -> PromptToPromptEditor:
    """Loads (or reloads, if a different model_id is requested) the
    editor. Called once from the FastAPI lifespan hook; also callable
    on-demand if a request asks for a model that isn't currently loaded.
    """
    global _editor, _current_model_id
    model_id = model_id or settings.DEFAULT_MODEL_ID

    with _lock:
        if _editor is not None and _current_model_id == model_id:
            return _editor
        _editor = PromptToPromptEditor(
            model_id=model_id,
            device=settings.DEVICE,
            low_resource=settings.LOW_RESOURCE,
            hf_token=settings.HF_TOKEN,
        )
        _current_model_id = model_id
        return _editor


def is_loaded() -> bool:
    return _editor is not None


def current_model_id() -> Optional[str]:
    return _current_model_id


def current_device() -> Optional[str]:
    return str(_editor.device) if _editor is not None else None


def get_editor(requested_model_id: Optional[str] = None) -> PromptToPromptEditor:
    """Dependency used by API routes. Lazily loads on first use if the app
    was started with LOAD_MODEL_ON_STARTUP=False, and swaps models if the
    request asks for a different (allowed) one than what's currently loaded.
    """
    model_id = requested_model_id or settings.DEFAULT_MODEL_ID
    if model_id not in settings.ALLOWED_MODEL_IDS:
        raise ValueError(
            f"Model '{model_id}' is not in ALLOWED_MODEL_IDS: {settings.ALLOWED_MODEL_IDS}"
        )
    if _editor is None or _current_model_id != model_id:
        return load(model_id)
    return _editor


def cache_latent(latent: torch.Tensor) -> str:
    latent_id = uuid.uuid4().hex
    with _lock:
        _latent_cache[latent_id] = latent.detach().cpu()
        while len(_latent_cache) > MAX_CACHED_LATENTS:
            _latent_cache.popitem(last=False)  # evict oldest
    return latent_id


def get_cached_latent(latent_id: str) -> Optional[torch.Tensor]:
    return _latent_cache.get(latent_id)
