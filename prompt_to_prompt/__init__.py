# prompt_to_prompt/
#
# A modularized, dependency-modernized packaging of Google's
# Prompt-to-Prompt (https://github.com/google/prompt-to-prompt, Apache 2.0).
#
# The algorithm - attention.py's AttentionControl/AttentionStore/
# AttentionControlEdit/AttentionReplace/AttentionRefine/AttentionReweight,
# and seq_aligner.py's sequence-alignment mapper construction - is
# unchanged from the original notebook. What changed is *packaging*:
# these classes used to live inline in a Jupyter notebook and depend on
# notebook-global state (`tokenizer`, `device`, ...); they're now ordinary
# importable classes that take that state as constructor arguments, and
# the diffusers-version-specific glue (attention hooking, output object
# access, scheduler calls) lives in pipeline.py so it can be updated in
# one place as diffusers evolves.
#
# Original license/attribution preserved: Copyright 2022 Google LLC,
# Apache License 2.0. See prompt-to-prompt/LICENSE in this project for
# the full text.

from .editor import GenerationResult, PromptToPromptEditor
from .attention import (
    AttentionControl,
    AttentionControlEdit,
    AttentionRefine,
    AttentionReplace,
    AttentionReweight,
    AttentionStore,
    EmptyControl,
    LocalBlend,
    get_equalizer,
)

__all__ = [
    "PromptToPromptEditor",
    "GenerationResult",
    "AttentionControl",
    "AttentionControlEdit",
    "AttentionStore",
    "EmptyControl",
    "LocalBlend",
    "AttentionReplace",
    "AttentionRefine",
    "AttentionReweight",
    "get_equalizer",
]
