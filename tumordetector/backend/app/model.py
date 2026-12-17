"""Loading and ensembling of the five cross-validation checkpoints."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
from monai.networks.nets import UNet

from . import config

logger = logging.getLogger(__name__)


def build_network() -> UNet:
    """Instantiate the architecture the checkpoints were trained with."""
    return UNet(**config.UNET_KWARGS)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_card() -> dict:
    """Cross-validation results and learning curves written by export_models.py."""
    path = config.MODEL_CARD_PATH
    if not path.exists():
        logger.warning("No model card at %s; fold scores and curves will be empty", path)
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # pragma: no cover - corrupt artifact
        logger.exception("Could not read %s", path)
        return {}


@dataclass
class FoldModel:
    name: str
    index: int
    network: UNet
    checkpoint: Path
    mean_dice: float | None          # cross-validated tumor DSC of this fold
    liver_dice: float | None         # cross-validated liver DSC of this fold


class FoldEnsemble:
    """Holds the five fold networks and runs them as a soft-voting ensemble.

    Checkpoints are loaded once and kept resident. The five networks together
    occupy under 100 MB, so there is no reason to page them in and out per request.
    """

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or select_device()
        self.folds: list[FoldModel] = []
        self.card = load_model_card()
        self._lock = threading.Lock()
        self._load()

    # -- loading ------------------------------------------------------------

    def _fold_scores(self, name: str) -> tuple[float | None, float | None]:
        entry = (self.card.get("folds") or {}).get(name) or {}
        return entry.get("tumor_dsc"), entry.get("liver_dsc")

    def _load(self) -> None:
        for index, name in enumerate(config.FOLD_NAMES):
            checkpoint = config.MODELS_DIR / config.CHECKPOINT_TEMPLATE.format(fold=name)
            if not checkpoint.exists():
                logger.warning("Checkpoint missing, skipping fold: %s", checkpoint)
                continue
            network = build_network()
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]        # full training checkpoint (last.pth)
            # A strict load is deliberate: if the architecture ever drifts from
            # the trained one we want a hard failure at startup, not silently
            # random weights producing confident-looking masks.
            network.load_state_dict(state, strict=True)
            network.eval().to(self.device)
            for param in network.parameters():
                param.requires_grad_(False)
            tumor, liver = self._fold_scores(name)
            self.folds.append(
                FoldModel(
                    name=name,
                    index=index,
                    network=network,
                    checkpoint=checkpoint,
                    mean_dice=tumor,
                    liver_dice=liver,
                )
            )
            logger.info("Loaded %s from %s", name, checkpoint)

        if not self.folds:
            raise RuntimeError(
                "No fold checkpoints could be loaded. Expected "
                f"{[config.CHECKPOINT_TEMPLATE.format(fold=f) for f in config.FOLD_NAMES]} "
                f"in {config.MODELS_DIR}. Run backend/tools/export_models.py first."
            )

    # -- accessors ----------------------------------------------------------

    def available_folds(self) -> list[str]:
        return [fold.name for fold in self.folds]

    def describe(self) -> dict:
        return {
            "device": str(self.device),
            "device_name": (
                torch.cuda.get_device_name(self.device)
                if self.device.type == "cuda"
                else "CPU"
            ),
            "folds": [
                {
                    "name": fold.name,
                    "index": fold.index,
                    "mean_dice": fold.mean_dice,
                    "liver_dice": fold.liver_dice,
                    "checkpoint": fold.checkpoint.name,
                }
                for fold in self.folds
            ],
            "architecture": {
                "name": "MONAI UNet (3D), residual",
                **{
                    key: list(value) if isinstance(value, tuple) else str(value) if key == "norm" else value
                    for key, value in config.UNET_KWARGS.items()
                },
                "parameters": "4.8 M",
                "loss": "Focal Tversky (alpha 0.3, beta 0.7, gamma 0.75)",
            },
        }

    @property
    def lock(self) -> threading.Lock:
        """Serialises GPU work so concurrent uploads cannot exhaust VRAM."""
        return self._lock
