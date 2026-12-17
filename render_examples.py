"""Render example slices from the external (Colorectal-Liver-Metastases) test set.

For each chosen patient it picks three axial slices through the tumor
(the slice with the largest tumor area, and slices at 30% and 70% of the
tumor's extent) and draws three rows:
    CT  |  reference mask  |  model prediction
Liver is yellow and tumor red, as in the paper. Slices are shown in the
standard radiological orientation (front of the body at the top, patient's
right on the image's left), with the correct pixel spacing.

No retraining or new inference is needed: it reads the predictions that
predict_test.py already wrote for the external test set.

Example (cmd, venv active, from the repository folder):
  python render_examples.py ^
      --images D:\\LIVERLAST\\CRLM_nifti\\imagesTs ^
      --labels D:\\LIVERLAST\\CRLM_nifti\\labelsTs ^
      --pred   D:\\LIVERLAST\\crlm_predictions\\focaltversky ^
      --cases 1082 1043 ^
      --out    D:\\LIVERLAST\\figures
Add --no-reference for the version to show the doctors (CT and prediction
only, like the original reader study); it is saved as case_<N>_reader.png.
Output: <out>/case_<N>.png (300 dpi) for each case, plus the per-slice
tumor DSC printed to the console.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

HU_MIN, HU_MAX = -200, 200          # same window as in the paper


def load(path):
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    img = nib.as_closest_canonical(nib.load(path))   # reorient to RAS
    return np.asanyarray(img.dataobj), img.header.get_zooms()[:3]


def radiological(sl):
    """(x, y) slice in RAS -> image with anterior at top, patient right on the left."""
    return sl.T[::-1, ::-1]


def pick_slices(lab):
    tumor_area = (lab == 2).sum(axis=(0, 1))
    zs = np.nonzero(tumor_area)[0]
    if len(zs) == 0:
        raise SystemExit("this case has no tumor in the reference mask")
    z_max = int(np.argmax(tumor_area))
    z_lo = int(zs[int(0.3 * (len(zs) - 1))])
    z_hi = int(zs[int(0.7 * (len(zs) - 1))])
    out = []
    for z in (z_lo, z_max, z_hi):          # keep order inferior -> superior, no duplicates
        if z not in out:
            out.append(z)
    while len(out) < 3:                    # very thin tumors: fill with neighbors
        cand = min(zs, key=lambda z: (z in out, abs(z - z_max)))
        if cand in out:
            break
        out.append(int(cand))
    return sorted(out)


def overlay(ax, ct, lab):
    ax.imshow(ct, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    rgba = np.zeros(lab.shape + (4,))
    rgba[lab == 1] = (1.0, 0.9, 0.0, 0.45)   # liver, yellow
    rgba[lab == 2] = (0.9, 0.0, 0.0, 0.70)   # tumor, red
    ax.imshow(rgba, interpolation="nearest")


def slice_dsc(p, g):
    s = p.sum() + g.sum()
    return np.nan if s == 0 else 2 * np.logical_and(p, g).sum() / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--cases", type=int, nargs="+", required=True)
    ap.add_argument("--slices", type=int, nargs="*", default=None,
                    help="optional: choose the slice numbers yourself (same for every case)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-reference", action="store_true",
                    help="reader-study version: only CT and prediction rows, no reference mask")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for n in args.cases:
        ct, sp = load(os.path.join(args.images, f"test-volume-{n}.nii"))
        gt, _ = load(os.path.join(args.labels, f"test-volume-{n}.nii"))
        pr, _ = load(os.path.join(args.pred, f"test-segmentation-{n}.nii"))
        gt, pr = gt.astype(np.uint8), pr.astype(np.uint8)
        ctn = np.clip((ct.astype(np.float32) - HU_MIN) / (HU_MAX - HU_MIN), 0, 1)

        zs = args.slices or pick_slices(gt)
        aspect = sp[1] / sp[0]
        rows = ("CT", "Prediction") if args.no_reference else ("CT", "Reference", "Prediction")
        fig, axes = plt.subplots(len(rows), len(zs), figsize=(3.2 * len(zs), 3.2 * len(rows)))
        axes = np.atleast_2d(axes).reshape(len(rows), len(zs))
        for j, z in enumerate(zs):
            c = radiological(ctn[:, :, z])
            g = radiological(gt[:, :, z])
            p = radiological(pr[:, :, z])
            axes[0, j].imshow(c, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            if args.no_reference:
                overlay(axes[1, j], c, p)
            else:
                overlay(axes[1, j], c, g)
                overlay(axes[2, j], c, p)
            d = slice_dsc(p == 2, g == 2)
            axes[0, j].set_title(f"Slice {z}", fontsize=11)
            print(f"case {n}, slice {z}: tumor DSC on this slice {d:.3f}")
            for i in range(len(rows)):
                axes[i, j].set_aspect(aspect)
                axes[i, j].axis("off")
        for i, name in enumerate(rows):
            axes[i, 0].text(-0.06, 0.5, name, transform=axes[i, 0].transAxes, rotation=90,
                            ha="right", va="center", fontsize=12)
        plt.tight_layout()
        tag = "_reader" if args.no_reference else ""
        path = os.path.join(args.out, f"case_{n}{tag}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
