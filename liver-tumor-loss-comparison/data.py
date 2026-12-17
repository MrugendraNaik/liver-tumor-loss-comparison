"""Case list, folds and transforms. Folds: sorted file list,
KFold(5, shuffle=True, random_state=42), as in the paper."""
import os
from glob import glob

from monai.transforms import (
    Compose, CropForegroundd, EnsureChannelFirstd, EnsureTyped, LoadImaged, Orientationd,
    RandAffined, RandCropByLabelClassesd, RandFlipd, RandRotate90d, RandScaleIntensityd,
    RandShiftIntensityd, ScaleIntensityRanged, Spacingd, SpatialPadd,
)
from sklearn.model_selection import KFold


def strip_nii(f):
    return f[:-7] if f.endswith(".nii.gz") else f[:-4] if f.endswith(".nii") else f


def get_pairs(root, images=None, labels=None):
    """CT/label pairs matched by identical file name, sorted by file name.
    images/labels default to <root>/LiTS/imagesTr and <root>/LiTS/labelsTr."""
    images = images or os.path.join(root, "LiTS", "imagesTr")
    labels = labels or os.path.join(root, "LiTS", "labelsTr")
    pairs = []
    for v in sorted(glob(os.path.join(images, "*.nii*"))):
        stem = strip_nii(os.path.basename(v))
        for ext in (".nii.gz", ".nii"):
            s = os.path.join(labels, stem + ext)
            if os.path.exists(s):
                pairs.append({"vol": v, "seg": s, "id": stem})
                break
    return pairs


def get_folds(pairs, n_splits=5, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(enumerate(kf.split(pairs), start=1))


def base_transforms(pixdim):
    return [
        LoadImaged(keys=["vol", "seg"]),
        EnsureChannelFirstd(keys=["vol", "seg"]),
        Spacingd(keys=["vol", "seg"], pixdim=pixdim, mode=("bilinear", "nearest")),
        Orientationd(keys=["vol", "seg"], axcodes="RAS"),
        ScaleIntensityRanged(keys=["vol"], a_min=-200, a_max=200, b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["vol", "seg"], source_key="vol", start_coord_key=None, end_coord_key=None),
        EnsureTyped(keys=["vol", "seg"], track_meta=False),
    ]


def train_transforms(cfg):
    """Cached part = deterministic preprocessing; random part runs every step."""
    return Compose(base_transforms(cfg.pixdim) + [
        SpatialPadd(keys=["vol", "seg"], spatial_size=cfg.patch),
        EnsureTyped(keys=["vol", "seg"], track_meta=False),   # plain tensors in the cache
        RandCropByLabelClassesd(keys=["vol", "seg"], label_key="seg", spatial_size=cfg.patch,
                                num_classes=3, num_samples=cfg.patches_per_volume,
                                ratios=list(cfg.ratios), allow_smaller=True),
        RandFlipd(keys=["vol", "seg"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["vol", "seg"], prob=0.5, spatial_axis=1),
        RandRotate90d(keys=["vol", "seg"], prob=0.3, max_k=3),
        RandAffined(keys=["vol", "seg"], prob=0.2, rotate_range=(0.1, 0.1, 0.1),
                    translate_range=(10, 10, 5), scale_range=(0.1, 0.1, 0.05),
                    mode=("bilinear", "nearest"), padding_mode="border"),
        RandScaleIntensityd(keys=["vol"], factors=0.1, prob=0.5),
        RandShiftIntensityd(keys=["vol"], offsets=0.1, prob=0.5),
    ])


def val_transforms(cfg):
    return Compose(base_transforms(cfg.pixdim) + [
        SpatialPadd(keys=["vol", "seg"], spatial_size=cfg.patch),
        EnsureTyped(keys=["vol", "seg"], track_meta=False),
    ])
