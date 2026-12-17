"""Turns a voxel label map into the numbers a clinician actually reads.

Volumes are reported in millilitres (1 mL == 1 cm3 == 1000 mm3). Lesion long
axis follows the RECIST convention: the longest in-plane distance measured on
the axial cross-section where the lesion is widest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage

from . import config

# 26-connectivity: voxels touching at a corner belong to the same lesion.
_CONNECTIVITY = np.ones((3, 3, 3), dtype=np.uint8)


@dataclass
class Lesion:
    id: int
    volume_ml: float
    long_axis_mm: float
    short_axis_mm: float
    centroid_voxel: list[int]
    slice_range: list[int]
    largest_slice: int
    location: str


@dataclass
class Findings:
    liver_parenchyma_ml: float
    tumor_volume_ml: float
    total_liver_ml: float
    tumor_burden_pct: float
    lesion_count: int
    largest_lesion_ml: float
    largest_lesion_long_axis_mm: float
    tumor_detected: bool
    severity: str
    severity_rationale: str
    voxel_volume_mm3: float
    lesions: list[Lesion] = field(default_factory=list)
    tumor_slice_indices: list[int] = field(default_factory=list)
    liver_slice_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _axis_lengths_mm(points_mm: np.ndarray) -> tuple[float, float]:
    """Longest chord through a 2-D point set, and the width perpendicular to it.

    The convex hull is used when available so the pairwise distance search runs
    over a handful of vertices rather than every voxel in the cross-section.
    """
    if len(points_mm) == 1:
        return 0.0, 0.0

    hull_points = points_mm
    if len(points_mm) >= 3:
        try:
            from scipy.spatial import ConvexHull

            hull = ConvexHull(points_mm)
            hull_points = points_mm[hull.vertices]
        except Exception:
            # Degenerate (collinear) cross-sections raise inside Qhull; the
            # full point set is small in that case anyway.
            hull_points = points_mm

    deltas = hull_points[:, None, :] - hull_points[None, :, :]
    distances = np.sqrt((deltas**2).sum(-1))
    flat_index = int(np.argmax(distances))
    long_axis = float(distances.flat[flat_index])
    if long_axis == 0.0:
        return 0.0, 0.0

    i, j = np.unravel_index(flat_index, distances.shape)
    axis = (hull_points[j] - hull_points[i]) / long_axis
    normal = np.array([-axis[1], axis[0]])
    projections = hull_points @ normal
    return long_axis, float(projections.max() - projections.min())


def _describe_location(centroid: np.ndarray, shape: tuple[int, int, int]) -> str:
    """Coarse anatomical hint from position within the volume.

    Deliberately vague: the array is in RAS order, so left/right and
    superior/inferior are reliable, but true Couinaud segments are not
    recoverable from a binary mask.
    """
    x, y, z = centroid
    lobe = "right lobe" if x < shape[0] / 2 else "left lobe"
    height = "superior" if z > shape[2] * 0.6 else "inferior" if z < shape[2] * 0.4 else "mid"
    depth = "anterior" if y > shape[1] / 2 else "posterior"
    return f"{lobe}, {height} {depth}"


def _grade(tumor_burden_pct: float, lesion_count: int, largest_ml: float) -> tuple[str, str]:
    """Heuristic triage band. Not a diagnosis - see the report disclaimer."""
    if lesion_count == 0:
        return "none", "No tumour voxels were segmented."
    if tumor_burden_pct < 1.0 and largest_ml < 5.0:
        return "low", (
            f"Tumour burden {tumor_burden_pct:.2f}% of liver volume, "
            f"largest lesion {largest_ml:.1f} mL."
        )
    if tumor_burden_pct < 10.0:
        return "moderate", f"Tumour burden {tumor_burden_pct:.2f}% across {lesion_count} lesion(s)."
    return "high", (
        f"Tumour burden {tumor_burden_pct:.2f}% of liver volume "
        f"across {lesion_count} lesion(s)."
    )


def analyse(prediction: np.ndarray, spacing_mm: tuple[float, float, float]) -> Findings:
    """Compute clinical measurements from a label map in RAS voxel order."""
    sx, sy, sz = (float(s) for s in spacing_mm)
    voxel_mm3 = sx * sy * sz
    voxel_ml = voxel_mm3 / 1000.0

    liver_mask = prediction == config.CLASS_LIVER
    tumor_mask = prediction == config.CLASS_TUMOR

    liver_parenchyma_ml = float(liver_mask.sum() * voxel_ml)
    tumor_volume_ml = float(tumor_mask.sum() * voxel_ml)
    # In this label scheme tumour voxels are carved out of the liver, so the
    # organ volume is the union of both classes.
    total_liver_ml = liver_parenchyma_ml + tumor_volume_ml
    burden = (tumor_volume_ml / total_liver_ml * 100.0) if total_liver_ml > 0 else 0.0

    lesions: list[Lesion] = []
    if tumor_mask.any():
        labelled, count = ndimage.label(tumor_mask, structure=_CONNECTIVITY)
        boxes = ndimage.find_objects(labelled)
        for index in range(1, count + 1):
            box = boxes[index - 1]
            if box is None:
                continue
            local = labelled[box] == index
            volume_ml = float(local.sum() * voxel_ml)
            if volume_ml < config.MIN_LESION_VOLUME_ML:
                continue

            # Widest axial cross-section drives the RECIST-style measurement.
            per_slice_area = local.sum(axis=(0, 1))
            local_largest = int(np.argmax(per_slice_area))
            plane = np.argwhere(local[:, :, local_largest]).astype(np.float64)
            plane[:, 0] *= sx
            plane[:, 1] *= sy
            long_axis, short_axis = _axis_lengths_mm(plane)

            centroid = np.array(ndimage.center_of_mass(local)) + np.array(
                [box[0].start, box[1].start, box[2].start]
            )
            lesions.append(
                Lesion(
                    id=len(lesions) + 1,
                    volume_ml=round(volume_ml, 3),
                    long_axis_mm=round(long_axis, 1),
                    short_axis_mm=round(short_axis, 1),
                    centroid_voxel=[int(round(c)) for c in centroid],
                    slice_range=[int(box[2].start), int(box[2].stop) - 1],
                    largest_slice=int(box[2].start + local_largest),
                    location=_describe_location(centroid, prediction.shape),
                )
            )

    lesions.sort(key=lambda lesion: lesion.volume_ml, reverse=True)
    for position, lesion in enumerate(lesions, start=1):
        lesion.id = position

    largest = lesions[0] if lesions else None
    severity, rationale = _grade(burden, len(lesions), largest.volume_ml if largest else 0.0)

    return Findings(
        liver_parenchyma_ml=round(liver_parenchyma_ml, 1),
        tumor_volume_ml=round(tumor_volume_ml, 2),
        total_liver_ml=round(total_liver_ml, 1),
        tumor_burden_pct=round(burden, 2),
        lesion_count=len(lesions),
        largest_lesion_ml=round(largest.volume_ml, 2) if largest else 0.0,
        largest_lesion_long_axis_mm=largest.long_axis_mm if largest else 0.0,
        tumor_detected=bool(lesions),
        severity=severity,
        severity_rationale=rationale,
        voxel_volume_mm3=round(voxel_mm3, 4),
        lesions=lesions,
        tumor_slice_indices=np.flatnonzero(tumor_mask.any(axis=(0, 1))).tolist(),
        liver_slice_indices=np.flatnonzero(liver_mask.any(axis=(0, 1))).tolist(),
    )
