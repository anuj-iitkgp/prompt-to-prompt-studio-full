# prompt_to_prompt/utils.py
#
# Ported from ptp_utils.py's `text_under_image` and `view_images`.
# Apache 2.0, Copyright 2022 Google LLC.
#
# WHAT CHANGED AND WHY
# ---------------------
# `text_under_image` used `cv2.putText`, and `view_images` ended with
# `IPython.display.display(pil_img)`. Both assume an interactive Jupyter
# session:
#   - `IPython.display.display` is a no-op (or raises, depending on version)
#     outside a running IPython kernel - unusable from a FastAPI worker.
#   - `cv2` (opencv-python) is a large native dependency pulled in solely
#     to draw a text caption under an attention-map thumbnail.
# Both are replaced with pure-Pillow equivalents that produce the same
# layout (white text strip under the image, image grid with white
# gutters) and *return* a PIL.Image instead of trying to display it, so
# the FastAPI layer can decide what to do with it (save to disk, stream
# as PNG bytes, etc).

from typing import List, Sequence, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def text_under_image(
    image: np.ndarray, text: str, text_color: Sequence[int] = (0, 0, 0)
) -> np.ndarray:
    h, w, c = image.shape
    offset = int(h * 0.2)
    img = np.ones((h + offset, w, c), dtype=np.uint8) * 255
    img[:h] = image

    pil_img = Image.fromarray(img)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    bbox = draw.textbbox((0, 0), text, font=font) if font else (0, 0, len(text) * 6, 11)
    text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    text_x, text_y = (w - text_w) // 2, h + (offset - text_h) // 2
    draw.text((text_x, text_y), text, fill=tuple(text_color), font=font)
    return np.array(pil_img)


def view_images(
    images: Union[np.ndarray, List[np.ndarray]], num_rows: int = 1, offset_ratio: float = 0.02
) -> Image.Image:
    """Same grid-layout logic as the original `view_images`, but returns the
    composed PIL.Image instead of calling `IPython.display.display` on it.
    """
    if isinstance(images, list):
        num_empty = len(images) % num_rows
    elif images.ndim == 4:
        num_empty = images.shape[0] % num_rows
    else:
        images = [images]
        num_empty = 0

    empty_images = np.ones(images[0].shape, dtype=np.uint8) * 255
    images = [image.astype(np.uint8) for image in images] + [empty_images] * num_empty
    num_items = len(images)

    h, w, c = images[0].shape
    offset = int(h * offset_ratio)
    num_cols = num_items // num_rows
    image_ = np.ones(
        (h * num_rows + offset * (num_rows - 1), w * num_cols + offset * (num_cols - 1), 3),
        dtype=np.uint8,
    ) * 255
    for i in range(num_rows):
        for j in range(num_cols):
            image_[
                i * (h + offset): i * (h + offset) + h,
                j * (w + offset): j * (w + offset) + w,
            ] = images[i * num_cols + j]

    return Image.fromarray(image_)


def numpy_to_pil(images: np.ndarray) -> List[Image.Image]:
    """Small helper (not in the original) for converting a batch produced by
    `pipeline.latent2image` into a list of PIL images the API layer can
    serialize to PNG/JPEG.
    """
    if images.ndim == 3:
        images = images[None, ...]
    return [Image.fromarray(img) for img in images]
