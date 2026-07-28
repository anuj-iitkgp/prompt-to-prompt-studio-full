# prompt_to_prompt/pipeline.py
#
# Ported from the original Google prompt-to-prompt `ptp_utils.py`
# (diffusion_step, latent2image, init_latent, text2image_ldm_stable,
# register_attention_control). Apache 2.0, Copyright 2022 Google LLC.
#
# See the module docstring notes inline for exactly what had to change to
# run on current diffusers/torch and why. The generation math itself -
# classifier-free guidance combination, the 0.18215 VAE scaling factor,
# the latent init, the per-step scheduler call - is untouched.

from typing import List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """The original notebook hardcoded `cuda:0` (or fell back to cpu). We
    add Apple Silicon (MPS) detection since that's a common local-dev target
    that didn't exist as a PyTorch backend when prompt-to-prompt was written.
    """
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(device: torch.device) -> torch.dtype:
    """fp16 on CUDA for speed/memory; fp32 everywhere else. MPS fp16 support
    for diffusion models is still flaky enough (as of current torch/diffusers)
    that fp32 is the safer default there.
    """
    if device.type == "cuda":
        return torch.float16
    return torch.float32


class _DummyController:
    """Same fallback as the original `register_attention_control`: used
    when no AttentionControl is supplied, so the U-Net still runs normally.
    """

    def __call__(self, attn, is_cross, place_in_unet):
        return attn

    def __init__(self):
        self.num_att_layers = 0


class P2PAttnProcessor:
    """Replaces the original notebook's monkey-patched `ca_forward` closure.

    WHY: the original repo patches `forward` directly onto instances of a
    `CrossAttention` module (`net_.forward = ca_forward(net_, place_in_unet)`).
    That class and pattern no longer exist in current diffusers - attention
    computation was refactored behind an `AttnProcessor` interface that
    `Attention.forward` delegates to via `attn.processor(attn, hidden_states, ...)`.

    This processor reproduces the exact same math as the original
    `ca_forward.forward`:
        q = to_q(x); k/v = to_k/to_v(context or x)
        reshape heads into batch dim
        sim = q @ k^T * scale
        attn = softmax(sim)
        attn = controller(attn, is_cross, place_in_unet)   <-- the P2P hook
        out = attn @ v
        reshape heads back, apply to_out
    `attn.get_attention_scores(...)` (a stable diffusers Attention API) is
    used to compute the scaled, softmaxed scores instead of reimplementing
    einsum by hand, since diffusers may apply an attention_mask/upcast
    internally - reimplementing that by hand would be the kind of "silent
    behavior drift" we specifically want to avoid.
    """

    def __init__(self, controller, place_in_unet: str):
        self.controller = controller
        self.place_in_unet = place_in_unet

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
        is_cross = encoder_hidden_states is not None

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        query = attn.to_q(hidden_states)
        context = encoder_hidden_states if is_cross else hidden_states
        if is_cross and attn.norm_cross:
            context = attn.norm_encoder_hidden_states(context)
        key = attn.to_k(context)
        value = attn.to_v(context)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = attn.get_attention_scores(query, key, attention_mask)

        # --- this is the actual Prompt-to-Prompt hook, unchanged in spirit
        # from `attn = controller(attn, is_cross, place_in_unet)` ---
        attention_probs = self.controller(attention_probs, is_cross, self.place_in_unet)

        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)  # dropout
        return hidden_states


def register_attention_control(model, controller) -> None:
    """Modern-diffusers equivalent of the original `register_attention_control`.

    Same recursive walk over `model.unet`'s down/mid/up blocks, same
    `place_in_unet` bookkeeping, same `controller.num_att_layers` count at
    the end - just installed via `set_attn_processor` instead of monkey
    patching `.forward`.
    """
    if controller is None:
        controller = _DummyController()

    attn_procs = {}
    cross_att_count = 0
    for name in model.unet.attn_processors.keys():
        if name.startswith("mid_block"):
            place_in_unet = "mid"
        elif name.startswith("up_blocks"):
            place_in_unet = "up"
        elif name.startswith("down_blocks"):
            place_in_unet = "down"
        else:
            place_in_unet = "mid"
        attn_procs[name] = P2PAttnProcessor(controller, place_in_unet)
        cross_att_count += 1

    model.unet.set_attn_processor(attn_procs)
    controller.num_att_layers = cross_att_count


def diffusion_step(model, controller, latents, context, t, guidance_scale, low_resource=False):
    """Unchanged math from the original `ptp_utils.diffusion_step`."""
    if low_resource:
        noise_pred_uncond = model.unet(latents, t, encoder_hidden_states=context[0]).sample
        noise_prediction_text = model.unet(latents, t, encoder_hidden_states=context[1]).sample
    else:
        latents_input = torch.cat([latents] * 2)
        noise_pred = model.unet(latents_input, t, encoder_hidden_states=context).sample
        noise_pred_uncond, noise_prediction_text = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_prediction_text - noise_pred_uncond)
    latents = model.scheduler.step(noise_pred, t, latents).prev_sample
    latents = controller.step_callback(latents)
    return latents


def latent2image(vae, latents):
    """Unchanged from the original (same 1/0.18215 scaling factor)."""
    latents = 1 / 0.18215 * latents
    image = vae.decode(latents).sample
    image = (image / 2 + 0.5).clamp(0, 1)
    image = image.cpu().permute(0, 2, 3, 1).float().numpy()
    image = (image * 255).astype(np.uint8)
    return image


def init_latent(latent, model, height, width, generator, batch_size):
    """Unchanged from the original, except `unet.in_channels` ->
    `unet.config.in_channels` (moved into the HF config object)."""
    in_channels = model.unet.config.in_channels
    if latent is None:
        latent = torch.randn(
            (1, in_channels, height // 8, width // 8),
            generator=generator,
        )
    latents = latent.expand(batch_size, in_channels, height // 8, width // 8).to(model.device)
    return latent, latents


@torch.no_grad()
def text2image_ldm_stable(
    model,
    prompt: List[str],
    controller,
    num_inference_steps: int = 50,
    guidance_scale: float = 7.5,
    generator: Optional[torch.Generator] = None,
    latent: Optional[torch.FloatTensor] = None,
    low_resource: bool = False,
    height: int = 512,
    width: int = 512,
):
    """Ported from `text2image_ldm_stable`.

    Changes vs. the original:
      - `model.scheduler.set_timesteps(num_inference_steps, offset=1)` ->
        `set_timesteps(num_inference_steps)`. The `offset` kwarg was removed
        from diffusers schedulers; the equivalent behavior is now controlled
        by the scheduler's own `steps_offset` config value (set when the
        scheduler is constructed/loaded), so passing it here would raise
        a TypeError on current diffusers.
      - dict-style `['sample']` output access -> `.sample` attribute access,
        matching current diffusers output dataclasses.
      - tqdm.notebook -> tqdm.auto (this runs in a server process, not Jupyter).
    """
    register_attention_control(model, controller)
    batch_size = len(prompt)

    text_input = model.tokenizer(
        prompt,
        padding="max_length",
        max_length=model.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    text_embeddings = model.text_encoder(text_input.input_ids.to(model.device))[0]
    max_length = text_input.input_ids.shape[-1]
    uncond_input = model.tokenizer(
        [""] * batch_size, padding="max_length", max_length=max_length, return_tensors="pt"
    )
    uncond_embeddings = model.text_encoder(uncond_input.input_ids.to(model.device))[0]

    context = [uncond_embeddings, text_embeddings]
    if not low_resource:
        context = torch.cat(context)

    latent, latents = init_latent(latent, model, height, width, generator, batch_size)
    latents = latents.to(model.unet.dtype)
    if isinstance(context, list):
        context = [c.to(model.unet.dtype) for c in context]
    else:
        context = context.to(model.unet.dtype)

    model.scheduler.set_timesteps(num_inference_steps)
    for t in tqdm(model.scheduler.timesteps):
        latents = diffusion_step(model, controller, latents, context, t, guidance_scale, low_resource)

    image = latent2image(model.vae, latents)
    return image, latent
