"""Copy the paper's Focal Tversky models and results into models/.

Reads the training output of the paper (one folder per fold with last.pth and
history.json, plus the per-case evaluation CSVs) and writes:

    models/fold_1.pth ... fold_5.pth   network weights only (about 19 MB each;
                                       last.pth also holds the optimizer state)
    models/model_card.json            per-fold cross-validated DSC (largest
                                       connected component kept) and the
                                       learning curves, shown in "Model performance"

Usage (from the project root, venv active):
    python backend/tools/export_models.py --results D:/LIVERLAST/lits_v2_results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config  # noqa: E402
from app.model import build_network  # noqa: E402


def fold_means(csv_path: Path) -> dict[str, float]:
    """Mean DSC over the validation volumes of one fold (variant 'lcc')."""
    values: dict[str, list[float]] = {"liver": [], "liver_union": [], "tumor": []}
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["variant"] == "lcc" and row["class"] in values and row["dsc"] not in ("", "nan"):
                values[row["class"]].append(float(row["dsc"]))
    return {cls: round(statistics.fmean(v), 4) for cls, v in values.items() if v}


def clean(values: list) -> list:
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), 5)
            for v in values]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="training output, e.g. D:/LIVERLAST/lits_v2_results")
    ap.add_argument("--loss", default="focaltversky", help="run folder name")
    ap.add_argument("--out", default=str(config.MODELS_DIR))
    args = ap.parse_args()

    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    card: dict = {
        "model": "Residual 3D U-Net, Focal Tversky loss, five-fold cross-validation on LiTS (131 volumes)",
        "metric": "DSC per validation volume, largest connected component kept; fold mean",
        "folds": {},
    }

    for k, name in enumerate(config.FOLD_NAMES, start=1):
        fold_dir = results / args.loss / f"fold_{k}"
        ckpt = torch.load(fold_dir / "last.pth", map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        build_network().load_state_dict(state, strict=True)        # fails loudly on a mismatch
        torch.save(state, out / config.CHECKPOINT_TEMPLATE.format(fold=name))

        entry: dict = {}
        per_case = results / "eval" / f"per_case_{args.loss}_fold{k}.csv"
        if per_case.exists():
            means = fold_means(per_case)
            entry.update(tumor_dsc=means.get("tumor"), liver_dsc=means.get("liver"),
                         liver_union_dsc=means.get("liver_union"))
        else:
            print(f"  warning: {per_case} not found, fold scores left empty")
        history = fold_dir / "history.json"
        if history.exists():
            h = json.loads(history.read_text())
            entry["history"] = {
                "epoch": h.get("epoch", []),
                "train_loss": clean(h.get("train_loss", [])),
                "val_epoch": h.get("val_epoch", []),
                "val_liver": clean(h.get("val_liver", [])),
                "val_tumor": clean(h.get("val_tumor", [])),
            }
        card["folds"][name] = entry
        print(f"{name}: weights -> {out / config.CHECKPOINT_TEMPLATE.format(fold=name)} | "
              f"tumor DSC {entry.get('tumor_dsc')} | liver DSC {entry.get('liver_dsc')}")

    summary = {}
    for key in ("tumor_dsc", "liver_dsc", "liver_union_dsc"):
        vals = [f[key] for f in card["folds"].values() if f.get(key) is not None]
        if len(vals) > 1:
            summary[key] = {"mean": round(statistics.fmean(vals), 4), "sd": round(statistics.stdev(vals), 4)}
    card["cross_validation"] = summary
    (out / "model_card.json").write_text(json.dumps(card, indent=1))
    print("cross-validation (mean +- SD of fold means):", summary)
    print(f"model card -> {out / 'model_card.json'}")


if __name__ == "__main__":
    main()
