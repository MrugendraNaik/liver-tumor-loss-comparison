"""Check that the app reproduces the paper's model.

1. Loads the five fold networks from models/ (strict load, so a wrong
   architecture fails loudly).
2. Runs the app's full pipeline on one CT scan and, if a reference label map is
   given, prints the DSC at native resolution.

For an external Colorectal-Liver-Metastases scan, compare the printed values with
the row of the same case in the paper's results/external/scores_per_case.csv.
Small differences (well under 0.01) are expected, because the app resamples with
its own interpolation rather than MONAI's Spacing transform.

Usage (from the project root, venv active):
    python backend/tools/verify_pipeline.py
    python backend/tools/verify_pipeline.py --image D:/LIVERLAST/CRLM_nifti/imagesTs/<case>.nii.gz ^
                                            --label D:/LIVERLAST/CRLM_nifti/labelsTs/<case>.nii.gz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.inference import run_inference  # noqa: E402
from app.model import FoldEnsemble  # noqa: E402


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    denom = int(pred.sum()) + int(ref.sum())
    return float("nan") if denom == 0 else 2.0 * float(np.logical_and(pred, ref).sum()) / denom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="CT volume (.nii / .nii.gz)")
    ap.add_argument("--label", help="reference labels: 0 background, 1 liver, 2 tumor")
    args = ap.parse_args()

    ensemble = FoldEnsemble()
    info = ensemble.describe()
    print(f"Loaded {len(info['folds'])} folds on {info['device_name']}:")
    for fold in info["folds"]:
        print(f"  {fold['name']}: {fold['checkpoint']}  CV tumor DSC {fold['mean_dice']}  "
              f"liver DSC {fold['liver_dice']}")
    if len(info["folds"]) != len(config.FOLD_NAMES):
        sys.exit("Not all folds loaded - check the models/ folder.")
    if not args.image:
        print("All folds load correctly. Add --image (and --label) to test a scan.")
        return

    result = run_inference(Path(args.image), ensemble, lambda stage, f: print(f"  {f:4.0%} {stage}"))
    pred = result.prediction
    print(f"Done in {result.duration_s} s | liver voxels {(pred == 1).sum()} | tumor voxels {(pred == 2).sum()}")
    if args.label:
        ref = np.asarray(nib.as_closest_canonical(nib.load(args.label)).dataobj).astype(np.uint8)
        if ref.shape != pred.shape:
            sys.exit(f"Label shape {ref.shape} does not match the image {pred.shape}")
        print(f"DSC liver (excl. tumor)  {dice(pred == 1, ref == 1):.4f}")
        print(f"DSC liver incl. tumor    {dice(pred > 0, ref > 0):.4f}")
        print(f"DSC tumor                {dice(pred == 2, ref == 2):.4f}")


if __name__ == "__main__":
    main()
