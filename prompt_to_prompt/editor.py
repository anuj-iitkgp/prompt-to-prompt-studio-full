# prompt_to_prompt/editor.py
#
# NOT part of the original Google notebook. This is new glue code whose job
# is to be the single entry point the FastAPI backend calls into, so that
# `api/` and `services/` never have to know about AttentionStore vs.
# AttentionReplace vs. AttentionRefine vs. AttentionReweight, scheduler
# quirks, or device/dtype handling - they just call `.generate(...)` or
# `.edit(...)`.
#
# Every actual editing decision (which controller class to instantiate, what
# cross_replace_steps/self_replace_steps mean) is delegated straight to
# `attention.py` / `pipeline.py`, which are the unmodified-in-spirit ports
# of the original algorithm.

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

from . import pipeline as ptp_pipeline
from .attention import (
    AttentionControlEdit,
    AttentionRefine,
    AttentionReplace,
    AttentionReweight,
    AttentionStore,
    EmptyControl,
    LocalBlend,
    get_equalizer,
)
from .utils import numpy_to_pil

DEFAULT_MODEL_ID = "CompVis/stable-diffusion-v1-4"


@dataclass
class GenerationResult:
    images: List[Image.Image]
    latent: torch.Tensor
    seed: int
    controller: object = field(repr=False)


class PromptToPromptEditor:
    """Loads a Stable Diffusion pipeline once and runs the original
    Prompt-to-Prompt algorithm against it.

    Usage:
        editor = PromptToPromptEditor(model_id="CompVis/stable-diffusion-v1-4")
        gen = editor.generate("a photo of a house on a mountain", seed=8888)
        edit = editor.edit(
            prompts=["a photo of a house on a mountain",
                     "a photo of a house on a mountain at winter"],
            edit_type="refine",
            cross_replace_steps=0.8,
            self_replace_steps=0.4,
            latent=gen.latent,
        )
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        low_resource: bool = False,
        hf_token: Optional[str] = None,
    ):
        self.device = ptp_pipeline.resolve_device(device)
        self.dtype = ptp_pipeline.resolve_dtype(self.device)
        self.low_resource = low_resource
        self.model_id = model_id

        # `use_auth_token` -> `token`: HF renamed this kwarg; `use_auth_token`
        # is deprecated (and removed in current huggingface_hub) in favor of
        # `token`, which also transparently accepts `True` to mean "use the
        # locally cached `huggingface-cli login` token".
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            token=hf_token,
            safety_checker=None,  # left togglable at the service layer instead of hardcoded off
        ).to(self.device)
        self.tokenizer = self.pipe.tokenizer

    # ------------------------------------------------------------------
    # Plain (non-edited) generation - equivalent to `run_and_display` with
    # an `EmptyControl` / `AttentionStore`.
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        store_attention: bool = False,
        latent: Optional[torch.Tensor] = None,
    ) -> GenerationResult:
        seed = seed if seed is not None else torch.seed() % (2 ** 32)
        generator = torch.Generator().manual_seed(seed)

        prompts = [prompt]
        controller = AttentionStore(low_resource=self.low_resource) if store_attention else EmptyControl()

        images, x_t = ptp_pipeline.text2image_ldm_stable(
            self.pipe,
            prompts,
            controller,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            latent=latent,
            low_resource=self.low_resource,
        )
        return GenerationResult(
            images=numpy_to_pil(images), latent=x_t, seed=seed, controller=controller
        )

    # ------------------------------------------------------------------
    # Prompt-to-Prompt editing - builds the right AttentionControlEdit
    # subclass from `edit_type`, exactly matching what each notebook
    # section did by hand.
    # ------------------------------------------------------------------
    def edit(
        self,
        prompts: List[str],
        edit_type: str = "replace",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        cross_replace_steps: Union[float, Dict[str, Tuple[float, float]]] = 0.8,
        self_replace_steps: float = 0.4,
        blend_words: Optional[List[List[str]]] = None,
        blend_threshold: float = 0.3,
        equalizer_words: Optional[List[str]] = None,
        equalizer_values: Optional[List[float]] = None,
        seed: Optional[int] = None,
        latent: Optional[torch.Tensor] = None,
    ) -> GenerationResult:
        """`edit_type` in {"replace", "refine", "reweight"}, matching the
        notebook's `AttentionReplace` / `AttentionRefine` / `AttentionReweight`
        sections respectively.
        """
        if len(prompts) < 2:
            raise ValueError(
                "Prompt-to-Prompt editing needs at least 2 prompts: "
                "[original_prompt, edited_prompt]."
            )

        seed = seed if seed is not None else torch.seed() % (2 ** 32)
        generator = torch.Generator().manual_seed(seed)

        local_blend = None
        if blend_words:
            local_blend = LocalBlend(
                prompts, blend_words, tokenizer=self.tokenizer, device=self.device, threshold=blend_threshold
            )

        controller: AttentionControlEdit
        if edit_type == "replace":
            controller = AttentionReplace(
                prompts, num_inference_steps, cross_replace_steps, self_replace_steps,
                tokenizer=self.tokenizer, device=self.device, local_blend=local_blend,
                low_resource=self.low_resource,
            )
        elif edit_type == "refine":
            controller = AttentionRefine(
                prompts, num_inference_steps, cross_replace_steps, self_replace_steps,
                tokenizer=self.tokenizer, device=self.device, local_blend=local_blend,
                low_resource=self.low_resource,
            )
        elif edit_type == "reweight":
            if not equalizer_words or not equalizer_values:
                raise ValueError("edit_type='reweight' requires equalizer_words and equalizer_values.")
            equalizer = get_equalizer(prompts[1], tuple(equalizer_words), tuple(equalizer_values), self.tokenizer)
            controller = AttentionReweight(
                prompts, num_inference_steps, cross_replace_steps, self_replace_steps,
                equalizer=equalizer, tokenizer=self.tokenizer, device=self.device,
                local_blend=local_blend, low_resource=self.low_resource,
            )
        else:
            raise ValueError(f"Unknown edit_type '{edit_type}'; expected replace/refine/reweight.")

        images, x_t = ptp_pipeline.text2image_ldm_stable(
            self.pipe,
            prompts,
            controller,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            latent=latent,
            low_resource=self.low_resource,
        )
        return GenerationResult(
            images=numpy_to_pil(images), latent=x_t, seed=seed, controller=controller
        )
