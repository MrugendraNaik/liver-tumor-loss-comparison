"""The full CT -> segmentation pipeline, plus the k-fold agreement statistics.

Preprocessing and inference follow the paper:

    canonical RAS -> resample to 1.5 x 1.5 x 1.0 mm -> window [-200, 200] HU
    into [0, 1] -> crop to the foreground -> 160 x 160 x 96 sliding window with
    each of the five fold networks -> average the softmax probabilities ->
    undo the crop, interpolate the probabilities back to the original grid,
    argmax -> keep the largest connected liver + tumor component.

Every step is inverted explicitly rather than through MONAI's transform
inversion, because the mask has to land back on the *original* array grid for
the volume measurements to be in the patient's real millimetres.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference
from scipy import ndimage

from . import config
from .model import FoldEnsemble

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


@dataclass
class InferenceResult:
    volume_hu: np.ndarray
    prediction: np.ndarray
    spacing_mm: tuple[float, float, float]
    original_shape: tuple[int, int, int]
    intensity_range: tuple[float, float]
    fold_agreement: dict = field(default_factory=dict)
    fold_predictions: list[dict] = field(default_factory=list)
    mean_confidence: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    inference_mode: str = config.INFERENCE_MODE
    folds_used: list[str] = field(default_factory=list)


def _noop(stage: str, fraction: float) -> None:  # pragma: no cover - default
    return None


def _interpolate(tensor: torch.Tensor, size: tuple[int, ...], mode: str) -> torch.Tensor:
    """Resize, retrying on the CPU if the GPU cannot hold the result."""
    kwargs: dict = {"size": size, "mode": mode}
    if mode in ("trilinear", "bilinear", "linear"):
        kwargs["align_corners"] = False
    try:
        return F.interpolate(tensor, **kwargs)
    except torch.cuda.OutOfMemoryError:
        logger.warning("Falling back to CPU for resize to %s", size)
        torch.cuda.empty_cache()
        return F.interpolate(tensor.cpu(), **kwargs)


def _looks_preprocessed(volume: np.ndarray) -> bool:
    """True when the array is already in the network's [0, 1] input space.

    A volume that has already been through preprocessing (values in [0, 1])
    would be flattened to a near-uniform grey by a second windowing, so that
    case is detected and the windowing step is skipped.
    """
    finite = volume[np.isfinite(volume)]
    if finite.size == 0:
        return False
    return float(finite.min()) >= -0.01 and float(finite.max()) <= 1.01


def _foreground_bounds(volume: np.ndarray) -> tuple[slice, slice, slice]:
    """Bounding box of non-zero intensity, matching CropForeground's default."""
    mask = volume > 0
    if not mask.any():
        return tuple(slice(0, dim) for dim in volume.shape)  # type: ignore[return-value]
    bounds = []
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        present = np.flatnonzero(mask.any(axis=other))
        bounds.append(slice(int(present[0]), int(present[-1]) + 1))
    return tuple(bounds)  # type: ignore[return-value]


def _predict_logits(network: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
    """Sliding-window logits of one fold network, with the paper's settings."""
    amp = config.USE_AMP and image.device.type == "cuda"
    with torch.autocast(device_type=image.device.type, enabled=amp):
        return sliding_window_inference(
            inputs=image,
            roi_size=config.SW_ROI_SIZE,
            sw_batch_size=config.SW_BATCH_SIZE,
            predictor=network,
            overlap=config.SW_OVERLAP,
            mode=config.SW_BLEND_MODE,
            # Stitch on the CPU: the probability buffer for a full abdominal CT
            # is larger than the spare VRAM on a 6 GB card.
            device=torch.device("cpu"),
        )


def _largest_component(labels: np.ndarray) -> np.ndarray:
    """Keep the largest 26-connected liver + tumor component (as in the paper)."""
    foreground = labels > 0
    if not foreground.any():
        return labels
    components, count = ndimage.label(foreground, structure=np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return labels
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    return np.where(components == int(sizes.argmax()), labels, 0).astype(np.uint8)


def _restore_labels(
    probabilities: torch.Tensor,
    crop: tuple[slice, slice, slice],
    resampled_shape: tuple[int, ...],
    original_shape: tuple[int, ...],
) -> np.ndarray:
    """Averaged probabilities on the cropped grid -> labels on the original grid.

    As in the paper, the probabilities (not the labels) are interpolated back
    trilinearly and only then turned into labels. One class at a time keeps the
    memory use to about two copies of the scan.
    """
    best_value: torch.Tensor | None = None
    best_label: torch.Tensor | None = None
    for cls in range(probabilities.shape[1]):
        fill = 1.0 if cls == config.CLASS_BACKGROUND else 0.0   # outside the crop = background
        channel = torch.full((1, 1, *resampled_shape), fill, dtype=torch.float32)
        channel[:, :, crop[0], crop[1], crop[2]] = probabilities[:, cls : cls + 1].float().cpu()
        if tuple(resampled_shape) != tuple(original_shape):
            channel = _interpolate(channel, original_shape, "trilinear").cpu()
        channel = channel[0, 0]
        if best_value is None:
            best_value = channel
            best_label = torch.zeros(channel.shape, dtype=torch.uint8)
        else:
            better = channel > best_value
            best_label[better] = cls
            best_value = torch.maximum(best_value, channel)
        del channel
    assert best_label is not None
    return best_label.numpy()


def _dice(a: np.ndarray, b: np.ndarray, label: int) -> float | None:
    am, bm = a == label, b == label
    denom = int(am.sum()) + int(bm.sum())
    if denom == 0:
        return None
    return float(2.0 * np.logical_and(am, bm).sum() / denom)


def _fold_agreement(fold_labels: list[np.ndarray]) -> dict:
    """Mean pairwise Dice between the folds.

    This is the honest uncertainty signal in a k-fold setup: where five
    independently trained networks draw the same boundary, the boundary is
    trustworthy; where they disagree, it is not.
    """
    result: dict[str, float | None] = {}
    for label, name in ((config.CLASS_LIVER, "liver"), (config.CLASS_TUMOR, "tumor")):
        scores = [
            score
            for i in range(len(fold_labels))
            for j in range(i + 1, len(fold_labels))
            if (score := _dice(fold_labels[i], fold_labels[j], label)) is not None
        ]
        result[name] = round(float(np.mean(scores)), 4) if scores else None
    return result


def run_inference(
    volume_path: Path,
    ensemble: FoldEnsemble,
    progress: ProgressCallback = _noop,
) -> InferenceResult:
    started = time.perf_counter()
    warnings: list[str] = []

    progress("Reading NIfTI volume", 0.02)
    image_nifti = nib.as_closest_canonical(nib.load(str(volume_path)))
    raw = np.asarray(image_nifti.dataobj, dtype=np.float32)
    if raw.ndim == 4 and raw.shape[3] == 1:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError(f"Expected a 3-D volume, got shape {raw.shape}")
    raw = np.nan_to_num(raw, nan=float(config.HU_MIN), posinf=3000.0, neginf=-1000.0)

    original_shape = raw.shape
    spacing = tuple(float(z) for z in image_nifti.header.get_zooms()[:3])
    intensity_range = (float(raw.min()), float(raw.max()))

    preprocessed_input = _looks_preprocessed(raw)
    if preprocessed_input:
        warnings.append(
            "Input intensities are already in the [0, 1] model space, so HU "
            "windowing was skipped."
        )
        if all(abs(s - 1.0) < 1e-3 for s in spacing):
            spacing = config.TARGET_SPACING
            warnings.append(
                "The file carries no real voxel spacing; measurements assume the "
                f"training spacing of {config.TARGET_SPACING} mm and are approximate."
            )

    device = ensemble.device

    with ensemble.lock:
        progress("Resampling to model spacing", 0.08)
        volume_t = torch.from_numpy(np.ascontiguousarray(raw))[None, None]
        try:
            volume_t = volume_t.to(device)
        except torch.cuda.OutOfMemoryError:  # pragma: no cover - very large input
            torch.cuda.empty_cache()

        if preprocessed_input:
            # Already resampled and already scaled; feed it through untouched.
            resampled_shape = original_shape
            scaled = volume_t
        else:
            zoom = [spacing[axis] / config.TARGET_SPACING[axis] for axis in range(3)]
            resampled_shape = tuple(
                max(int(round(original_shape[axis] * zoom[axis])), 1) for axis in range(3)
            )
            volume_t = _interpolate(volume_t, resampled_shape, "trilinear")
            scaled = (volume_t - config.HU_MIN) / (config.HU_MAX - config.HU_MIN)
            scaled = scaled.clamp_(0.0, 1.0)

        progress("Cropping to the abdomen", 0.14)
        crop = _foreground_bounds(scaled[0, 0].detach().cpu().numpy())
        cropped = scaled[:, :, crop[0], crop[1], crop[2]].contiguous()
        del scaled, volume_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if cropped.device != device:
            try:
                cropped = cropped.to(device)
            except torch.cuda.OutOfMemoryError:  # pragma: no cover
                torch.cuda.empty_cache()

        cropped_shape = tuple(cropped.shape[2:])
        logger.info(
            "volume %s -> resampled %s -> cropped %s",
            original_shape,
            resampled_shape,
            cropped_shape,
        )

        # -- ensemble ------------------------------------------------------
        accumulated: torch.Tensor | None = None
        fold_labels: list[np.ndarray] = []
        fold_summaries: list[dict] = []
        folds_used: list[str] = []

        for position, fold in enumerate(ensemble.folds):
            progress(
                f"Running {fold.name.replace('_', ' ')} ({position + 1}/{len(ensemble.folds)})",
                0.18 + 0.62 * position / max(len(ensemble.folds), 1),
            )
            with torch.no_grad():
                logits = _predict_logits(fold.network, cropped)
                probabilities = torch.softmax(logits.float(), dim=1)
            del logits

            accumulated = (
                probabilities.clone()
                if accumulated is None
                else accumulated.add_(probabilities)
            )
            labels = probabilities.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()
            fold_labels.append(labels)
            fold_summaries.append(
                {
                    "fold": fold.name,
                    "mean_dice": fold.mean_dice,
                    "tumor_voxels": int((labels == config.CLASS_TUMOR).sum()),
                    "liver_voxels": int((labels == config.CLASS_LIVER).sum()),
                }
            )
            folds_used.append(fold.name)
            del probabilities
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert accumulated is not None
        accumulated /= len(ensemble.folds)

        progress("Combining fold predictions", 0.84)
        confidence_map, ensemble_labels = accumulated.max(dim=1)
        ensemble_labels_np = ensemble_labels[0].to(torch.uint8).cpu().numpy()
        confidence_np = confidence_map[0].float().cpu().numpy()
        del confidence_map, ensemble_labels

        mean_confidence: dict[str, float | None] = {}
        for label, name in ((config.CLASS_LIVER, "liver"), (config.CLASS_TUMOR, "tumor")):
            region = ensemble_labels_np == label
            mean_confidence[name] = (
                round(float(confidence_np[region].mean()), 4) if region.any() else None
            )
        del confidence_np

        progress("Restoring original geometry", 0.90)
        # The network only ever saw the cropped, resampled grid. Undo both so
        # the mask indexes the same voxels as the CT the clinician scrolls.
        prediction = _restore_labels(accumulated, crop, resampled_shape, original_shape)
        del accumulated, cropped
        if config.APPLY_LCC:
            progress("Removing disconnected predictions", 0.92)
            prediction = _largest_component(prediction)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    progress("Measuring fold agreement", 0.94)
    agreement = _fold_agreement(fold_labels)

    if preprocessed_input:
        # The stored volume is what the viewer windows and what the report
        # prints. Casting [0, 1] floats straight to int16 would collapse the
        # image to two grey levels, so the training normalisation is undone to
        # put the display copy back on a Hounsfield-like scale.
        display = raw * (config.HU_MAX - config.HU_MIN) + config.HU_MIN
        warnings.append(
            "Display intensities were mapped back to "
            f"[{config.HU_MIN:.0f}, {config.HU_MAX:.0f}] HU from the normalised input; "
            "they approximate the original scan rather than reproduce it."
        )
    else:
        display = raw
    volume_hu = np.clip(display, -32768, 32767).astype(np.int16)

    return InferenceResult(
        volume_hu=volume_hu,
        prediction=prediction,
        spacing_mm=spacing,
        original_shape=original_shape,
        intensity_range=intensity_range,
        fold_agreement=agreement,
        fold_predictions=fold_summaries,
        mean_confidence=mean_confidence,
        warnings=warnings,
        duration_s=round(time.perf_counter() - started, 2),
        inference_mode=config.INFERENCE_MODE,
        folds_used=folds_used,
    )
