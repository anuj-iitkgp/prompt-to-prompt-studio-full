# Attribution

This package is a modularized, dependency-modernized wrapper around
Google's **Prompt-to-Prompt** research code:

- Original repository: https://github.com/google/prompt-to-prompt
- Original paper: "Prompt-to-Prompt Image Editing with Cross Attention
  Control" (Hertz et al., 2022)
- License: Apache License 2.0 (see `LICENSE` in this directory)
- Copyright 2022 Google LLC

`attention.py` and `tokenizer.py` are direct ports of the classes and
functions originally defined inline in
`prompt-to-prompt_stable.ipynb` and `ptp_utils.py`. `seq_aligner.py` is
copied verbatim (byte-identical, verified via `diff`). Only packaging
(explicit constructor args instead of notebook globals) changed - the
editing algorithm itself is untouched.

`pipeline.py` reimplements `ptp_utils.py`'s diffusion loop and attention
registration against the current `diffusers` `AttnProcessor` API, since
the original's `CrossAttention.forward` monkey-patch target no longer
exists upstream. The math (guidance formula, VAE scaling, attention hook
point) is unchanged; only the mechanism used to install the hook changed.

`editor.py` is new orchestration code, not present in the original
repository, whose sole purpose is giving the FastAPI backend a stable,
simple entry point.
