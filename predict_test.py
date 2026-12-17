"""Segment the LiTS test volumes and build a CodaLab submission.

For every test-volume-X.nii it
  1. applies exactly the validation preprocessing used in training,
  2. runs every fold model of one loss (sliding window, Gaussian weighting)
     and averages their softmax probabilities (5-fold ensemble),
  3. maps the averaged probabilities back to the ORIGINAL image grid by
     inverting crop, padding, orientation and resampling (trilinear on the
     probabilities, then argmax),
  4. keeps the largest connected liver+tumor component (as in the paper),
  5. writes test-segmentation-X.nii (uint8, labels 0/1/2) with the test
     volume's own affine and header, checks shape and affine, and zips all
     files flat for upload.

Example (cmd, venv active, from D:\\LIVERLAST\\code\\lits_v2):
  python predict_test.py --test-dir D:\\LIVERLAST\\LiTS\\imagesTs --loss focaltversky
Output: D:\\LIVERLAST\\lits_test_submission\\focaltversky\\  and  ..._focaltversky.zip
"""
import argparse
import glob
import os
import re
import time
import zipfile

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.inferers import sliding_window_inference
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import (
    Compose, CropForegroundd, EnsureChannelFirstd, Invertd, KeepLargestConnectedComponent, LoadImaged,
    Orientationd, ScaleIntensityRanged, Spacingd, SpatialPadd,
)

PIXDIM = (1.5, 1.5, 1.0)
PATCH = (160, 160, 96)


def build_model():
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm=Norm.INSTANCE)


def pre_transforms():
    """Same deterministic steps as data.val_transforms, but keeping the metadata
    needed to invert them (no EnsureTyped(track_meta=False))."""
    return Compose([
        LoadImaged(keys=["vol"]),
        EnsureChannelFirstd(keys=["vol"]),
        Spacingd(keys=["vol"], pixdim=PIXDIM, mode="bilinear"),
        Orientationd(keys=["vol"], axcodes="RAS"),
        ScaleIntensityRanged(keys=["vol"], a_min=-200, a_max=200, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["vol"], source_key="vol"),
        SpatialPadd(keys=["vol"], spatial_size=PATCH),
    ])


def load_models(run_dir, folds, device):
    models = []
    for k in folds:
        ckpt = os.path.join(run_dir, f"fold_{k}", "last.pth")
        if not os.path.exists(ckpt):
            raise SystemExit(f"missing checkpoint: {ckpt}")
        state = torch.load(ckpt, map_location=device)
        epoch = state.get("epoch")
        m = build_model().to(device)
        m.load_state_dict(state["model"])
        m.eval()
        models.append(m)
        print(f"  loaded fold {k} (epoch {epoch})")
    return models


@torch.no_grad()
def ensemble_probs(models, vol, device, amp=True):
    """Mean softmax over all fold models, in the preprocessed space. vol: (1,H,W,D)."""
    x = vol.as_tensor().unsqueeze(0).to(device)
    acc = None
    for m in models:
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = sliding_window_inference(x, roi_size=PATCH, sw_batch_size=4, predictor=m,
                                              overlap=0.5, mode="gaussian")
        p = torch.softmax(logits.float(), dim=1)[0].cpu()
        acc = p if acc is None else acc + p
    return acc / len(models)


def to_original_grid(probs, data, pre, label_invert=False):
    """Invert padding, crop, orientation and resampling. Returns a uint8 label array
    in the voxel order of the original NIfTI file."""
    meta_vol = data["vol"]
    if label_invert:   # low-RAM option: argmax first, nearest-neighbour inversion
        pred = MetaTensor(torch.argmax(probs, 0, keepdim=True).float(), affine=meta_vol.affine)
        nearest = True
    else:
        pred = MetaTensor(probs, affine=meta_vol.affine)
        nearest = False
    pred.applied_operations = []
    inv = Invertd(keys="pred", transform=pre, orig_keys="vol", nearest_interp=nearest, to_tensor=True)
    out = inv({"pred": pred, "vol": meta_vol})["pred"]
    out = out.as_tensor() if isinstance(out, MetaTensor) else torch.as_tensor(out)
    lab = out[0].round() if label_invert else torch.argmax(out, 0)
    return lab.numpy().astype(np.uint8)


def case_number(path):
    m = re.search(r"test-volume-(\d+)\.nii", os.path.basename(path))
    if not m:
        raise SystemExit(f"unexpected file name {path}; expected test-volume-<N>.nii")
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:/LIVERLAST")
    ap.add_argument("--test-dir", required=True, help="folder with test-volume-*.nii")
    ap.add_argument("--loss", default="focaltversky", help="run folder name inside lits_v2_results")
    ap.add_argument("--run-dir", default=None, help="default: <root>/lits_v2_results/<loss>")
    ap.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default=None, help="default: <root>/lits_test_submission/<loss>")
    ap.add_argument("--no-lcc", action="store_true", help="skip largest-connected-component post-processing")
    ap.add_argument("--label-invert", action="store_true",
                    help="invert labels instead of probabilities (uses far less RAM, slightly coarser)")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="process only these case numbers")
    args = ap.parse_args()

    run_dir = args.run_dir or os.path.join(args.root, "lits_v2_results", args.loss)
    out_dir = args.out or os.path.join(args.root, "lits_test_submission", args.loss)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    vols = sorted(glob.glob(os.path.join(args.test_dir, "test-volume-*.nii*")), key=case_number)
    if args.only:
        vols = [v for v in vols if case_number(v) in args.only]
    print(f"{len(vols)} test volumes | models from {run_dir} | device {device}")
    if not vols:
        raise SystemExit("no test-volume-*.nii files found")

    models = load_models(run_dir, args.folds, device)
    pre = pre_transforms()
    lcc = KeepLargestConnectedComponent(applied_labels=[1, 2], is_onehot=False, independent=False)

    for path in vols:
        n = case_number(path)
        out_path = os.path.join(out_dir, f"test-segmentation-{n}.nii")
        if os.path.exists(out_path):
            print(f"[{n}] exists, skipping")
            continue
        t0 = time.time()
        data = pre({"vol": path})
        probs = ensemble_probs(models, data["vol"], device)
        lab = to_original_grid(probs, data, pre, args.label_invert)
        if not args.no_lcc:
            lab = np.asarray(lcc(torch.from_numpy(lab)[None]))[0].astype(np.uint8)

        img = nib.load(path)
        if lab.shape != img.shape[:3]:
            raise SystemExit(f"[{n}] shape mismatch: prediction {lab.shape} vs volume {img.shape}")
        hdr = img.header.copy()
        hdr.set_data_dtype(np.uint8)
        hdr["scl_slope"], hdr["scl_inter"] = 1, 0
        nib.save(nib.Nifti1Image(lab, img.affine, hdr), out_path)
        liver, tumor = int((lab == 1).sum()), int((lab == 2).sum())
        print(f"[{n}] {img.shape} liver {liver} vox, tumor {tumor} vox, {time.time() - t0:.0f}s", flush=True)
        if liver == 0:
            print(f"   WARNING: no liver predicted in case {n}; check this volume")

    check_and_zip(args.test_dir, out_dir, args.loss)


def check_and_zip(test_dir, out_dir, loss):
    """Every test volume must have a matching segmentation with identical shape and affine."""
    vols = sorted(glob.glob(os.path.join(test_dir, "test-volume-*.nii*")), key=case_number)
    problems = []
    for v in vols:
        n = case_number(v)
        s = os.path.join(out_dir, f"test-segmentation-{n}.nii")
        if not os.path.exists(s):
            problems.append(f"missing {os.path.basename(s)}")
            continue
        a, b = nib.load(v), nib.load(s)
        if a.shape[:3] != b.shape:
            problems.append(f"{n}: shape {b.shape} != {a.shape}")
        if not np.allclose(a.affine, b.affine, atol=1e-4):
            problems.append(f"{n}: affine differs")
        labels = set(np.unique(np.asanyarray(b.dataobj)).tolist())
        if not labels <= {0, 1, 2}:
            problems.append(f"{n}: labels {sorted(labels)}")
    if problems:
        print("NOT zipped, fix these first:\n  " + "\n  ".join(problems))
        return
    zpath = os.path.join(os.path.dirname(out_dir.rstrip("\\/")), f"submission_{loss}.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for v in vols:
            name = f"test-segmentation-{case_number(v)}.nii"
            z.write(os.path.join(out_dir, name), arcname=name)   # flat, no folders
    print(f"all {len(vols)} segmentations checked; zip written to {zpath}")


if __name__ == "__main__":
    main()
