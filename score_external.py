"""Score predicted masks against reference masks in the original image space.

  python score_external.py --pred D:\\LIVERLAST\\crlm_predictions\\focaltversky ^
                           --labels D:\\LIVERLAST\\CRLM_nifti\\labelsTs --name "Focal Tversky ensemble"

Pairs test-segmentation-N.nii (prediction) with test-volume-N.nii (reference),
computes DSC, IoU, precision, recall, HD95 and ASSD at the native voxel spacing
for liver (label 1), liver+tumor and tumor, with the same conventions as the
cross-validation in the paper, and prints per-case and global Dice.
Writes <pred>/scores_per_case.csv and <pred>/scores_summary.csv.
"""
import argparse
import csv
import glob
import os
import re

import nibabel as nib
import numpy as np

from train import class_masks, overlap_metrics, surface_metrics

RNG = np.random.default_rng(0)


def boot_ci(x, b=10000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = x[RNG.integers(0, len(x), (b, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--name", default="model")
    ap.add_argument("--no-surface", action="store_true")
    args = ap.parse_args()

    rows = []
    preds = sorted(glob.glob(os.path.join(args.pred, "test-segmentation-*.nii*")))
    for p in preds:
        n = int(re.search(r"test-segmentation-(\d+)", os.path.basename(p)).group(1))
        g = os.path.join(args.labels, f"test-volume-{n}.nii")
        if not os.path.exists(g):
            g += ".gz"
        pi, gi = nib.load(p), nib.load(g)
        if pi.shape != gi.shape[:3] or not np.allclose(pi.affine, gi.affine, atol=1e-3):
            raise SystemExit(f"case {n}: prediction and reference grids differ")
        pm = class_masks(np.asanyarray(pi.dataobj).astype(np.uint8))
        gm = class_masks(np.asanyarray(gi.dataobj).astype(np.uint8))
        spacing = tuple(float(s) for s in gi.header.get_zooms()[:3])
        for cls in ("liver", "liver_union", "tumor"):
            dsc, iou, prec, rec = overlap_metrics(pm[cls], gm[cls])
            hd, asd = (np.nan, np.nan) if args.no_surface else surface_metrics(pm[cls], gm[cls], spacing)
            rows.append(dict(case=n, cls=cls, gt_vox=int(gm[cls].sum()), pred_vox=int(pm[cls].sum()),
                             inter=int(np.logical_and(pm[cls], gm[cls]).sum()),
                             dsc=dsc, iou=iou, precision=prec, recall=rec, hd95_mm=hd, assd_mm=asd))
        print(f"case {n}: liver+tumor DSC {rows[-2]['dsc']:.4f}  tumor DSC {rows[-1]['dsc']:.4f}", flush=True)

    with open(os.path.join(args.pred, "scores_per_case.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    print(f"\n{args.name}: {len(preds)} cases")
    for cls, subset in (("liver", "all"), ("liver_union", "all"), ("tumor", "all"), ("tumor", "tumor_present")):
        r = [x for x in rows if x["cls"] == cls and (subset == "all" or x["gt_vox"] > 0)]
        gd = 2 * sum(x["inter"] for x in r) / max(1, sum(x["gt_vox"] + x["pred_vox"] for x in r))
        line = {"class": cls, "subset": subset, "n": len(r), "global_dsc": gd}
        for m in ("dsc", "iou", "precision", "recall", "hd95_mm", "assd_mm"):
            v = np.array([x[m] for x in r], float)
            lo, hi = boot_ci(v)
            line.update({f"{m}_mean": np.nanmean(v), f"{m}_sd": np.nanstd(v, ddof=1),
                         f"{m}_median": np.nanmedian(v), f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        summary.append(line)
        print(f"  {cls:12s} ({subset}, n={len(r)}): DSC per case {line['dsc_mean']:.4f} +- {line['dsc_sd']:.4f} "
              f"[{line['dsc_ci_lo']:.4f}, {line['dsc_ci_hi']:.4f}], global DSC {gd:.4f}, "
              f"recall {line['recall_mean']:.4f}, precision {line['precision_mean']:.4f}, "
              f"HD95 {line['hd95_mm_mean']:.1f} mm, ASSD {line['assd_mm_mean']:.1f} mm")
    with open(os.path.join(args.pred, "scores_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"\nwrote scores_per_case.csv and scores_summary.csv in {args.pred}")


if __name__ == "__main__":
    main()
