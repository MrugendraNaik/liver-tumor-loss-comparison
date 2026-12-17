"""Slice rasterisation for the viewer and the PDF report.

The CT greyscale and the segmentation overlay are served as two separate PNGs.
That split lets the browser change overlay opacity or toggle it off instantly
from cache, and only refetch when the window/level actually changes.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from . import config


def orient_for_display(plane: np.ndarray) -> np.ndarray:
    """Map an (X, Y) RAS plane to a radiological-convention raster.

    Input axes are X = left->right and Y = posterior->anterior. Transposing
    puts anterior/posterior on rows, `flipud` places anterior at the top, and
    `fliplr` puts the patient's left on the viewer's right.
    """
    return np.fliplr(np.flipud(plane.T))


def slice_count(volume: np.ndarray) -> int:
    return int(volume.shape[2])


def _window(plane: np.ndarray, window_center: float, window_width: float) -> np.ndarray:
    width = max(float(window_width), 1.0)
    low = float(window_center) - width / 2.0
    normalised = (plane.astype(np.float32) - low) / width
    return np.clip(normalised, 0.0, 1.0, out=normalised)


def render_ct_slice(
    volume: np.ndarray,
    index: int,
    window_center: float,
    window_width: float,
) -> bytes:
    """8-bit greyscale PNG of one axial slice at the requested CT window."""
    index = int(np.clip(index, 0, volume.shape[2] - 1))
    normalised = _window(volume[:, :, index], window_center, window_width)
    image = Image.fromarray(orient_for_display((normalised * 255.0).astype(np.uint8)), mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def render_mask_slice(prediction: np.ndarray, index: int, outline: bool = False) -> bytes:
    """Transparent RGBA PNG carrying the liver and tumour overlay."""
    index = int(np.clip(index, 0, prediction.shape[2] - 1))
    plane = orient_for_display(prediction[:, :, index])

    rgba = np.zeros((*plane.shape, 4), dtype=np.uint8)
    for label, colour in config.CLASS_COLORS.items():
        mask = plane == label
        if not mask.any():
            continue
        if outline:
            mask = mask & ~_erode(mask)
        rgba[mask, 0] = colour[0]
        rgba[mask, 1] = colour[1]
        rgba[mask, 2] = colour[2]
        rgba[mask, 3] = 255

    image = Image.fromarray(rgba, mode="RGBA")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _erode(mask: np.ndarray) -> np.ndarray:
    """4-neighbour binary erosion, used to reduce a region to its outline."""
    eroded = mask.copy()
    eroded[1:, :] &= mask[:-1, :]
    eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]
    eroded[:, :-1] &= mask[:, 1:]
    return eroded


def composite_slice(
    volume: np.ndarray,
    prediction: np.ndarray,
    index: int,
    window_center: float,
    window_width: float,
    opacity: float = 0.45,
    max_size: int | None = None,
) -> Image.Image:
    """Flattened CT + overlay image, used for the figures in the PDF report."""
    index = int(np.clip(index, 0, volume.shape[2] - 1))
    grey = orient_for_display(_window(volume[:, :, index], window_center, window_width))

    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    labels = orient_for_display(prediction[:, :, index])
    for label, colour in config.CLASS_COLORS.items():
        mask = labels == label
        if not mask.any():
            continue
        tint = np.array(colour, dtype=np.float32) / 255.0
        rgb[mask] = rgb[mask] * (1.0 - opacity) + tint * opacity

    image = Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")
    if max_size:
        image.thumbnail((max_size, max_size), Image.LANCZOS)
    return image
