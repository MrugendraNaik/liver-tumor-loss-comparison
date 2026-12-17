"""Central configuration for the liver/tumor segmentation service.

The service runs the five Focal Tversky models from the paper
"Assessing Loss Functions for Multiclass Liver and Tumor Segmentation Using
3D U-Net" (five-fold cross-validation on LiTS, last-epoch models), with the same
preprocessing and inference settings as in the paper:

    RAS orientation -> resample to 1.5 x 1.5 x 1.0 mm -> HU window [-200, 200]
    scaled to [0, 1] -> crop to the body -> 160 x 160 x 96 sliding window
    (overlap 0.5, Gaussian blending) -> softmax averaged over the five folds ->
    probabilities interpolated back to the scan's native grid -> argmax ->
    largest connected liver + tumor component.

`backend/tools/export_models.py` copies the network weights and the
cross-validation results from the training output into `models/`.
"""

from __future__ import annotations

from pathlib import Path

from monai.networks.layers import Norm

# --- Paths ------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
STUDIES_DIR = DATA_DIR / "studies"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"

FOLD_NAMES = ["fold_1", "fold_2", "fold_3", "fold_4", "fold_5"]
# models/fold_1.pth ... models/fold_5.pth (weights only, written by export_models.py).
# A full training checkpoint (last.pth, with the weights under "model") also loads.
CHECKPOINT_TEMPLATE = "{fold}.pth"

# --- Network ----------------------------------------------------------------
# Exactly the network of the paper: residual 3D U-Net (MONAI), 4.8 M parameters.

UNET_KWARGS = dict(
    spatial_dims=3,
    in_channels=1,
    out_channels=3,
    channels=(16, 32, 64, 128, 256),
    strides=(2, 2, 2, 2),
    num_res_units=2,
    norm=Norm.INSTANCE,
)

NUM_CLASSES = 3
CLASS_BACKGROUND = 0
CLASS_LIVER = 1
CLASS_TUMOR = 2

CLASS_LABELS = {
    CLASS_BACKGROUND: "Background",
    CLASS_LIVER: "Liver",
    CLASS_TUMOR: "Tumor",
}

# RGB colours used for the segmentation overlay and the PDF report.
CLASS_COLORS = {
    CLASS_LIVER: (56, 189, 248),   # sky-400
    CLASS_TUMOR: (244, 63, 94),    # rose-500
}

# --- Preprocessing (as in training) -------------------------------------------

TARGET_SPACING = (1.5, 1.5, 1.0)
HU_MIN = -200.0
HU_MAX = 200.0

# --- Inference (as in the paper) ----------------------------------------------
INFERENCE_MODE = "sliding_window"
SW_ROI_SIZE = (160, 160, 96)        # the training patch size
SW_OVERLAP = 0.5
SW_BATCH_SIZE = 4
SW_BLEND_MODE = "gaussian"
USE_AMP = True                      # mixed precision on the GPU, as in evaluation
APPLY_LCC = True                    # keep the largest connected liver + tumor component

# --- Display ----------------------------------------------------------------
# Default CT window/level presets offered in the viewer (Hounsfield units).
WINDOW_PRESETS = {
    "abdomen": {"label": "Abdomen", "center": 50, "width": 400},
    "liver": {"label": "Liver", "center": 30, "width": 150},
    "model": {"label": "Model view", "center": 0, "width": 400},
    "bone": {"label": "Bone", "center": 400, "width": 1800},
    "lung": {"label": "Lung", "center": -600, "width": 1500},
}
DEFAULT_WINDOW = "abdomen"

# --- Analysis ---------------------------------------------------------------
# Connected components smaller than this are treated as segmentation speckle
# and excluded from the lesion table (still counted in total tumour volume).
MIN_LESION_VOLUME_ML = 0.05

# --- Service ----------------------------------------------------------------
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB
ALLOWED_SUFFIXES = (".nii", ".nii.gz")
