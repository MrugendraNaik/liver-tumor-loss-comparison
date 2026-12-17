"""Training and cross-validation for the loss-function comparison.

Residual 3D U-Net (MONAI UNet, channels 16-256, strides 2, 2 residual units,
instance norm), trained from scratch with one of four losses on the 131 LiTS
training volumes, 5-fold cross-validation (seed 42). The model evaluated is the
network after the last epoch; validation is run every 10 epochs for the learning
curves only and is never used to pick a checkpoint.

Examples (run from this folder):
  python train.py --root D:/LIVERLAST --loss dicece --folds 1
  python train.py --root D:/LIVERLAST --loss focaltversky
  python train.py --root D:/LIVERLAST --loss ce --resume

--loss is one of: dicece, dicefocal, focaltversky, ce

Outputs per run:  <out>/<loss>[_<tag>]/fold_k/{last.pth, history.json, config.json}
Per-case metrics: <out>/eval/per_case_<run>_fold<k>.csv  (input of stats_tests.py)
"""
import argparse
import csv
import gc
import json
import math
import os
import time

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader, Dataset, PersistentDataset
from monai.inferers import sliding_window_inference
from monai.metrics import compute_average_surface_distance, compute_hausdorff_distance
from monai.networks.layers import Norm
from monai.networks.nets import UNet
from monai.transforms import KeepLargestConnectedComponent
from monai.utils import set_determinism
from torch.utils.data import RandomSampler

from data import get_folds, get_pairs, train_transforms, val_transforms
from losses import RUN_NAMES, build_loss

NAN = float("nan")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=r"D:/LIVERLAST")
    p.add_argument("--out", default=None, help="default: <root>/results")
    p.add_argument("--images", default=None, help="CT folder (default: <root>/LiTS/imagesTr)")
    p.add_argument("--labels", default=None, help="label folder (default: <root>/LiTS/labelsTr)")
    p.add_argument("--loss", required=True, choices=list(RUN_NAMES))
    p.add_argument("--tag", default="", help="optional suffix for the run folder")
    p.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    # recipe
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--steps-per-epoch", type=int, default=250)
    p.add_argument("--batch-volumes", type=int, default=2, help="volumes per step")
    p.add_argument("--patches-per-volume", type=int, default=2)
    p.add_argument("--patch", type=int, nargs=3, default=[160, 160, 96])
    p.add_argument("--pixdim", type=float, nargs=3, default=[1.5, 1.5, 1.0])
    p.add_argument("--ratios", type=float, nargs=3, default=[0.2, 0.4, 0.4], help="bg liver tumor")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--grad-clip", type=float, default=12.0)
    p.add_argument("--val-every", type=int, default=10, help="monitoring only, never used for selection")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-rate", type=float, default=1.0, help="fraction of training volumes kept in RAM")
    p.add_argument("--cache-dir", default=None,
                   help="cache preprocessed volumes on disk here instead of RAM (computed once, reused by "
                        "every fold and loss; recommended on an SSD)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--resume", action="store_true")
    # final evaluation
    p.add_argument("--tta", action="store_true", help="flip test-time augmentation (4x slower eval)")
    p.add_argument("--no-surface", action="store_true", help="skip HD95/ASSD")
    # Focal Tversky options (paper: 1e-6, pooled)
    p.add_argument("--ft-smooth", type=float, default=1e-6)
    p.add_argument("--ft-per-sample", action="store_true")
    a = p.parse_args()
    a.patch, a.pixdim = tuple(a.patch), tuple(a.pixdim)
    if any(s % 16 for s in a.patch):
        p.error("every patch dimension must be divisible by 16 (four stride-2 levels)")
    return a


def build_model():
    """Exactly the paper's network."""
    return UNet(spatial_dims=3, in_channels=1, out_channels=3, channels=(16, 32, 64, 128, 256),
                strides=(2, 2, 2, 2), num_res_units=2, norm=Norm.INSTANCE)


def lr_at(step, total, cfg):
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, t)))


@torch.no_grad()
def predict(model, vol, cfg, device, tta=False):
    """Softmax probabilities of a whole volume with Gaussian-weighted sliding window."""
    amp = device.type == "cuda" and not cfg.no_amp

    def run(x):
        with torch.autocast(device_type=device.type, enabled=amp):
            out = sliding_window_inference(x, roi_size=cfg.patch, sw_batch_size=4, predictor=model,
                                           overlap=0.5, mode="gaussian")
        return torch.softmax(out.float(), dim=1)

    probs = run(vol)
    if tta:
        for dims in ((2,), (3,), (2, 3)):
            probs += torch.flip(run(torch.flip(vol, dims)), dims)
        probs /= 4
    return probs


# ---------- metrics (conventions as in Section 6.4 of the paper) ----------
def overlap_metrics(pred, gt):
    tp, ps, gs = int(np.logical_and(pred, gt).sum()), int(pred.sum()), int(gt.sum())
    if gs == 0 and ps == 0:
        return 1.0, 1.0, NAN, NAN
    if gs == 0:
        return 0.0, 0.0, 0.0, NAN
    if ps == 0:
        return 0.0, 0.0, NAN, 0.0
    return 2 * tp / (ps + gs), tp / (ps + gs - tp), tp / ps, tp / gs


def surface_metrics(pred, gt, spacing):
    if pred.sum() == 0 or gt.sum() == 0:
        return NAN, NAN
    p = torch.from_numpy(pred[None, None].astype(np.float32))
    g = torch.from_numpy(gt[None, None].astype(np.float32))
    hd = compute_hausdorff_distance(p, g, include_background=True, percentile=95, spacing=spacing)
    asd = compute_average_surface_distance(p, g, include_background=True, symmetric=True, spacing=spacing)
    return float(hd.item()), float(asd.item())


def class_masks(lbl):
    return {"liver": lbl == 1, "liver_union": lbl >= 1, "tumor": lbl == 2}


def quick_val(model, loader, cfg, device):
    """Mean raw DSC of liver (label 1) and tumor, for the training curves only."""
    model.eval()
    liv, tum = [], []
    for b in loader:
        pred = torch.argmax(predict(model, b["vol"].to(device), cfg, device), 1)[0].cpu().numpy()
        gt = b["seg"][0, 0].numpy()
        liv.append(overlap_metrics(pred == 1, gt == 1)[0])
        tum.append(overlap_metrics(pred == 2, gt == 2)[0])
    model.train()
    return float(np.mean(liv)), float(np.mean(tum))


def final_eval(model, loader, cfg, device, run_name, fold, out_csv):
    model.eval()
    lcc = KeepLargestConnectedComponent(applied_labels=[1, 2], is_onehot=False, independent=False)
    fields = ["run", "fold", "case", "variant", "class", "gt_vox", "pred_vox",
              "dsc", "iou", "precision", "recall", "hd95_mm", "assd_mm"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for b in loader:
            pred = torch.argmax(predict(model, b["vol"].to(device), cfg, device, tta=cfg.tta), 1).cpu()
            gt = b["seg"][0, 0].numpy().astype(np.uint8)
            variants = {"raw": pred[0].numpy().astype(np.uint8),
                        "lcc": np.asarray(lcc(pred)[0]).astype(np.uint8)}
            g = class_masks(gt)
            for variant, pv in variants.items():
                pm = class_masks(pv)
                for cls in ("liver", "liver_union", "tumor"):
                    dsc, iou, prec, rec = overlap_metrics(pm[cls], g[cls])
                    hd, asd = (NAN, NAN) if cfg.no_surface else surface_metrics(pm[cls], g[cls], cfg.pixdim)
                    w.writerow(dict(run=run_name, fold=fold, case=b["id"][0], variant=variant, **{"class": cls},
                                    gt_vox=int(g[cls].sum()), pred_vox=int(pm[cls].sum()), dsc=dsc, iou=iou,
                                    precision=prec, recall=rec, hd95_mm=hd, assd_mm=asd))
            fh.flush()


def train_fold(cfg, pairs, fold, tr_idx, va_idx, device):
    run_dir_name = cfg.loss + (f"_{cfg.tag}" if cfg.tag else "")
    run_name = RUN_NAMES[cfg.loss] + (f" ({cfg.tag})" if cfg.tag else "")
    out_root = cfg.out or os.path.join(cfg.root, "results")
    fold_dir = os.path.join(out_root, run_dir_name, f"fold_{fold}")
    eval_dir = os.path.join(out_root, "eval")
    os.makedirs(fold_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    out_csv = os.path.join(eval_dir, f"per_case_{run_dir_name}_fold{fold}.csv")
    if os.path.exists(out_csv):
        print(f"[{run_name} f{fold}] already finished ({out_csv} exists), skipping")
        return
    with open(os.path.join(fold_dir, "config.json"), "w") as fh:
        json.dump(vars(cfg), fh, indent=2)

    set_determinism(seed=cfg.seed + fold)
    tr_files, va_files = [pairs[i] for i in tr_idx], [pairs[i] for i in va_idx]
    if cfg.cache_dir:
        # Deterministic preprocessing is identical for train and val, so they share one cache.
        cdir = os.path.join(cfg.cache_dir, "px{}_{}_{}_patch{}_{}_{}".format(*cfg.pixdim, *cfg.patch))
        train_ds = PersistentDataset(tr_files, train_transforms(cfg), cache_dir=cdir)
        val_ds = PersistentDataset(va_files, val_transforms(cfg), cache_dir=cdir)
    else:
        train_ds = CacheDataset(tr_files, train_transforms(cfg), cache_rate=cfg.cache_rate,
                                num_workers=cfg.workers)
        val_ds = Dataset(va_files, val_transforms(cfg))
    sampler = RandomSampler(train_ds, replacement=True,
                            num_samples=cfg.steps_per_epoch * cfg.batch_volumes)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_volumes, sampler=sampler,
                              num_workers=cfg.workers, pin_memory=True,
                              persistent_workers=cfg.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=0)

    model = build_model().to(device)
    loss_fn = build_loss(cfg.loss, cfg.ft_smooth, cfg.ft_per_sample).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp = device.type == "cuda" and not cfg.no_amp
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = cfg.epochs * cfg.steps_per_epoch
    hist = {"epoch": [], "train_loss": [], "val_epoch": [], "val_liver": [], "val_tumor": []}
    start_epoch = 1

    ckpt_path = os.path.join(fold_dir, "last.pth")
    if cfg.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        hist, start_epoch = ck["hist"], ck["epoch"] + 1
        print(f"resumed fold {fold} at epoch {start_epoch}")

    model.train()
    for epoch in range(start_epoch, cfg.epochs + 1):
        t0, losses = time.time(), []
        for i, batch in enumerate(train_loader):
            step = (epoch - 1) * cfg.steps_per_epoch + i
            for gparam in opt.param_groups:
                gparam["lr"] = lr_at(step, total, cfg)
            vol = batch["vol"].to(device, non_blocking=True)
            seg = batch["seg"].to(device, non_blocking=True).long()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(vol)
            loss = loss_fn(out.float(), seg)          # loss always in float32
            if not torch.isfinite(loss):
                print(f"  non-finite loss at epoch {epoch} step {i}, skipped")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        hist["epoch"].append(epoch)
        hist["train_loss"].append(float(np.mean(losses)) if losses else NAN)
        msg = f"[{run_name} f{fold}] epoch {epoch}/{cfg.epochs} loss {hist['train_loss'][-1]:.4f} " \
              f"lr {lr_at(step, total, cfg):.2e} {time.time() - t0:.0f}s"
        if epoch % cfg.val_every == 0 or epoch == cfg.epochs:
            liv, tum = quick_val(model, val_loader, cfg, device)
            hist["val_epoch"].append(epoch)
            hist["val_liver"].append(liv)
            hist["val_tumor"].append(tum)
            msg += f" | val DSC liver {liv:.4f} tumor {tum:.4f} (monitoring only)"
        print(msg, flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "hist": hist, "epoch": epoch}, ckpt_path)
        with open(os.path.join(fold_dir, "history.json"), "w") as fh:
            json.dump(hist, fh)

    # The reported model is the LAST epoch: nothing is selected on the validation fold.
    print(f"final evaluation -> {out_csv}")
    final_eval(model, val_loader, cfg, device, run_name, fold, out_csv + ".tmp")
    os.replace(out_csv + ".tmp", out_csv)          # the CSV only appears once it is complete
    del train_loader, val_loader, train_ds, val_ds, model, opt
    gc.collect()
    torch.cuda.empty_cache()


def main():
    cfg = get_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pairs = get_pairs(cfg.root, cfg.images, cfg.labels)
    print(f"{len(pairs)} cases | device {device} | loss {cfg.loss} | folds {cfg.folds}")
    for fold, (tr, va) in get_folds(pairs, seed=cfg.seed):
        if fold in cfg.folds:
            train_fold(cfg, pairs, fold, tr, va, device)


if __name__ == "__main__":
    main()
