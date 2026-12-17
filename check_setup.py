"""Run once before training: checks packages, GPU and the dataset layout."""
import argparse, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=r"D:/LIVERLAST")
ap.add_argument("--images", default=None)
ap.add_argument("--labels", default=None)
args = ap.parse_args()
root = args.root
ok = True

import numpy, torch, monai
print(f"python {sys.version.split()[0]} | numpy {numpy.__version__} | torch {torch.__version__} | monai {monai.__version__}")
if not numpy.__version__.startswith("1."):
    print("  PROBLEM: MONAI 1.3.1 needs numpy < 2  ->  pip install \"numpy<2\""); ok = False
if monai.__version__ != "1.3.1":
    print("  PROBLEM: the paper used MONAI 1.3.1  ->  pip install monai==1.3.1"); ok = False
try:
    import skimage  # needed for the largest-connected-component post-processing
except ImportError:
    print("  PROBLEM: scikit-image missing  ->  pip install scikit-image"); ok = False
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("  PROBLEM: no CUDA GPU visible to PyTorch (reinstall the CUDA build of torch)"); ok = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_pairs
vdir = args.images or os.path.join(root, "LiTS", "imagesTr")
sdir = args.labels or os.path.join(root, "LiTS", "labelsTr")
dirs_ok = True
for d in (vdir, sdir):
    if not os.path.isdir(d):
        print("  PROBLEM: missing folder", d); ok = dirs_ok = False
if dirs_ok:
    n_vol = len([f for f in os.listdir(vdir) if ".nii" in f])
    pairs = get_pairs(root, vdir, sdir)
    print(f"volumes: {n_vol} | matched volume/label pairs: {len(pairs)}")
    if len(pairs) < n_vol:
        print("  PROBLEM: some volumes have no label with the SAME file name in the label folder "
              "(e.g. volume-0.nii needs a label called volume-0.nii)."); ok = False
    if pairs:
        import nibabel as nib, numpy as np
        lab = np.unique(np.asanyarray(nib.load(pairs[0]["seg"]).dataobj))
        print("labels in first case:", lab.tolist(), "(expected a subset of [0, 1, 2])")
print("\nALL GOOD" if ok else "\nFix the problems above first.")
