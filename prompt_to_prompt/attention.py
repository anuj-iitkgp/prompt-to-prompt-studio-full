# prompt_to_prompt/attention.py
#
# Ported from `prompt-to-prompt_stable.ipynb` (Google, Apache 2.0).
#
# WHY THIS FILE EXISTS / WHAT CHANGED
# ------------------------------------
# The original notebook defines these classes inline, in a cell that reads
# `tokenizer`, `device`, `MAX_NUM_WORDS`, and `LOW_RESOURCE` as *notebook
# globals* set in an earlier cell. That's fine for a single interactive
# session with one model loaded once, but it's incompatible with a web
# server that may serve many concurrent requests, possibly against
# different pipelines/devices.
#
# Every class below therefore takes `device`, `tokenizer`, `max_num_words`
# and `low_resource` as explicit constructor/attribute arguments instead of
# closing over module-level globals. Beyond that, the control-flow and
# math in every method (`forward`, `step_callback`, `between_steps`,
# `replace_cross_attention`, `replace_self_attention`, `get_equalizer`,
# ...) is UNCHANGED from the original - this is the actual Prompt-to-Prompt
# algorithm and it is not touched.

import abc
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as nnf

from . import seq_aligner as seq_aligner  # re-exported original file, see seq_aligner.py
from .tokenizer import get_time_words_attention_alpha, get_word_inds

DEFAULT_MAX_NUM_WORDS = 77


class LocalBlend:
    """Unchanged logic from the original notebook's `LocalBlend`."""

    def __call__(self, x_t, attention_store):
        k = 1
        maps = attention_store["down_cross"][2:4] + attention_store["up_cross"][:3]
        maps = [
            item.reshape(self.alpha_layers.shape[0], -1, 1, 16, 16, self.max_num_words)
            for item in maps
        ]
        maps = torch.cat(maps, dim=1)
        maps = (maps * self.alpha_layers).sum(-1).mean(1)
        mask = nnf.max_pool2d(maps, (k * 2 + 1, k * 2 + 1), (1, 1), padding=(k, k))
        mask = nnf.interpolate(mask, size=(x_t.shape[2:]))
        mask = mask / mask.max(2, keepdims=True)[0].max(3, keepdims=True)[0]
        mask = mask.gt(self.threshold)
        mask = (mask[:1] + mask[1:]).float()
        x_t = x_t[:1] + mask * (x_t - x_t[:1])
        return x_t

    def __init__(
        self,
        prompts: List[str],
        words: List[List[str]],
        tokenizer,
        device: torch.device,
        threshold: float = 0.3,
        max_num_words: int = DEFAULT_MAX_NUM_WORDS,
    ):
        self.max_num_words = max_num_words
        alpha_layers = torch.zeros(len(prompts), 1, 1, 1, 1, max_num_words)
        for i, (prompt, words_) in enumerate(zip(prompts, words)):
            if isinstance(words_, str):
                words_ = [words_]
            for word in words_:
                ind = get_word_inds(prompt, word, tokenizer)
                alpha_layers[i, :, :, :, :, ind] = 1
        self.alpha_layers = alpha_layers.to(device)
        self.threshold = threshold


class AttentionControl(abc.ABC):
    """Unchanged logic from the original notebook's `AttentionControl`."""

    def step_callback(self, x_t):
        return x_t

    def between_steps(self):
        return

    @property
    def num_uncond_att_layers(self):
        return self.num_att_layers if self.low_resource else 0

    @abc.abstractmethod
    def forward(self, attn, is_cross: bool, place_in_unet: str):
        raise NotImplementedError

    def __call__(self, attn, is_cross: bool, place_in_unet: str):
        if self.cur_att_layer >= self.num_uncond_att_layers:
            if self.low_resource:
                attn = self.forward(attn, is_cross, place_in_unet)
            else:
                h = attn.shape[0]
                attn[h // 2 :] = self.forward(attn[h // 2 :], is_cross, place_in_unet)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers + self.num_uncond_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
            self.between_steps()
        return attn

    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0

    def __init__(self, low_resource: bool = False):
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0
        self.low_resource = low_resource


class EmptyControl(AttentionControl):
    def forward(self, attn, is_cross: bool, place_in_unet: str):
        return attn


class AttentionStore(AttentionControl):
    """Unchanged logic from the original notebook's `AttentionStore`."""

    @staticmethod
    def get_empty_store():
        return {
            "down_cross": [], "mid_cross": [], "up_cross": [],
            "down_self": [], "mid_self": [], "up_self": [],
        }

    def forward(self, attn, is_cross: bool, place_in_unet: str):
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        if attn.shape[1] <= 32 ** 2:  # avoid memory overhead
            self.step_store[key].append(attn)
        return attn

    def between_steps(self):
        if len(self.attention_store) == 0:
            self.attention_store = self.step_store
        else:
            for key in self.attention_store:
                for i in range(len(self.attention_store[key])):
                    self.attention_store[key][i] += self.step_store[key][i]
        self.step_store = self.get_empty_store()

    def get_average_attention(self):
        average_attention = {
            key: [item / self.cur_step for item in self.attention_store[key]]
            for key in self.attention_store
        }
        return average_attention

    def reset(self):
        super().reset()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

    def __init__(self, low_resource: bool = False):
        super().__init__(low_resource=low_resource)
        self.step_store = self.get_empty_store()
        self.attention_store = {}


class AttentionControlEdit(AttentionStore, abc.ABC):
    """Unchanged logic from the original notebook's `AttentionControlEdit`."""

    def step_callback(self, x_t):
        if self.local_blend is not None:
            x_t = self.local_blend(x_t, self.attention_store)
        return x_t

    def replace_self_attention(self, attn_base, att_replace):
        if att_replace.shape[2] <= 16 ** 2:
            return attn_base.unsqueeze(0).expand(att_replace.shape[0], *attn_base.shape)
        else:
            return att_replace

    @abc.abstractmethod
    def replace_cross_attention(self, attn_base, att_replace):
        raise NotImplementedError

    def forward(self, attn, is_cross: bool, place_in_unet: str):
        super().forward(attn, is_cross, place_in_unet)
        if is_cross or (self.num_self_replace[0] <= self.cur_step < self.num_self_replace[1]):
            h = attn.shape[0] // self.batch_size
            attn = attn.reshape(self.batch_size, h, *attn.shape[1:])
            attn_base, attn_repalce = attn[0], attn[1:]
            if is_cross:
                alpha_words = self.cross_replace_alpha[self.cur_step]
                attn_repalce_new = (
                    self.replace_cross_attention(attn_base, attn_repalce) * alpha_words
                    + (1 - alpha_words) * attn_repalce
                )
                attn[1:] = attn_repalce_new
            else:
                attn[1:] = self.replace_self_attention(attn_base, attn_repalce)
            attn = attn.reshape(self.batch_size * h, *attn.shape[2:])
        return attn

    def __init__(
        self,
        prompts: List[str],
        num_steps: int,
        cross_replace_steps: Union[float, Tuple[float, float], Dict[str, Tuple[float, float]]],
        self_replace_steps: Union[float, Tuple[float, float]],
        local_blend: Optional[LocalBlend],
        tokenizer,
        device: torch.device,
        low_resource: bool = False,
    ):
        super().__init__(low_resource=low_resource)
        self.batch_size = len(prompts)
        self.cross_replace_alpha = get_time_words_attention_alpha(
            prompts, num_steps, cross_replace_steps, tokenizer
        ).to(device)
        if isinstance(self_replace_steps, float):
            self_replace_steps = 0, self_replace_steps
        self.num_self_replace = int(num_steps * self_replace_steps[0]), int(num_steps * self_replace_steps[1])
        self.local_blend = local_blend


class AttentionReplace(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        return torch.einsum("hpw,bwn->bhpn", attn_base, self.mapper)

    def __init__(
        self,
        prompts: List[str],
        num_steps: int,
        cross_replace_steps: float,
        self_replace_steps: float,
        tokenizer,
        device: torch.device,
        local_blend: Optional[LocalBlend] = None,
        low_resource: bool = False,
    ):
        super().__init__(
            prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend,
            tokenizer=tokenizer, device=device, low_resource=low_resource,
        )
        self.mapper = seq_aligner.get_replacement_mapper(prompts, tokenizer).to(device)


class AttentionRefine(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        attn_base_replace = attn_base[:, :, self.mapper].permute(2, 0, 1, 3)
        attn_replace = attn_base_replace * self.alphas + att_replace * (1 - self.alphas)
        return attn_replace

    def __init__(
        self,
        prompts: List[str],
        num_steps: int,
        cross_replace_steps: float,
        self_replace_steps: float,
        tokenizer,
        device: torch.device,
        local_blend: Optional[LocalBlend] = None,
        low_resource: bool = False,
    ):
        super().__init__(
            prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend,
            tokenizer=tokenizer, device=device, low_resource=low_resource,
        )
        self.mapper, alphas = seq_aligner.get_refinement_mapper(prompts, tokenizer)
        self.mapper, alphas = self.mapper.to(device), alphas.to(device)
        self.alphas = alphas.reshape(alphas.shape[0], 1, 1, alphas.shape[1])


class AttentionReweight(AttentionControlEdit):
    def replace_cross_attention(self, attn_base, att_replace):
        if self.prev_controller is not None:
            attn_base = self.prev_controller.replace_cross_attention(attn_base, att_replace)
        attn_replace = attn_base[None, :, :, :] * self.equalizer[:, None, None, :]
        return attn_replace

    def __init__(
        self,
        prompts: List[str],
        num_steps: int,
        cross_replace_steps: float,
        self_replace_steps: float,
        equalizer: torch.Tensor,
        tokenizer,
        device: torch.device,
        local_blend: Optional[LocalBlend] = None,
        controller: Optional[AttentionControlEdit] = None,
        low_resource: bool = False,
    ):
        super().__init__(
            prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend,
            tokenizer=tokenizer, device=device, low_resource=low_resource,
        )
        self.equalizer = equalizer.to(device)
        self.prev_controller = controller


def get_equalizer(
    text: str,
    word_select: Union[int, Tuple[int, ...], str, Tuple[str, ...]],
    values: Union[List[float], Tuple[float, ...]],
    tokenizer,
    max_num_words: int = DEFAULT_MAX_NUM_WORDS,
) -> torch.Tensor:
    """Unchanged logic from the original notebook's `get_equalizer`."""
    if isinstance(word_select, (int, str)):
        word_select = (word_select,)
    equalizer = torch.ones(len(values), max_num_words)
    values = torch.tensor(values, dtype=torch.float32)
    for word in word_select:
        inds = get_word_inds(text, word, tokenizer)
        equalizer[:, inds] = values
    return equalizer
