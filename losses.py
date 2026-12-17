"""The four loss configurations from the paper, with identical settings.

Every loss takes raw logits (B, 3, H, W, D) and integer labels
(B, 1, H, W, D) with 0 = background, 1 = liver, 2 = tumor, and is computed
in float32 even when the forward pass runs in mixed precision.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceCELoss, DiceFocalLoss


class MultiClassFocalTverskyLoss(nn.Module):
    """Focal Tversky over the foreground classes.

    smooth=1e-6, per_sample=False is the setting used in the paper (Tversky
    index pooled over the whole batch).
    """

    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-6,
                 class_weights=(1.0, 3.0), per_sample=False):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
        self.per_sample = per_sample
        w = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("w", w / w.sum())

    def forward(self, logits, target):
        target = target[:, 0].long() if target.dim() == 5 else target.long()
        probs = torch.softmax(logits, dim=1)[:, 1:]
        onehot = F.one_hot(target, logits.shape[1]).permute(0, 4, 1, 2, 3).float()[:, 1:]
        dims = (2, 3, 4) if self.per_sample else (0, 2, 3, 4)
        tp = (probs * onehot).sum(dims)
        fp = (probs * (1 - onehot)).sum(dims)
        fn = ((1 - probs) * onehot).sum(dims)
        ti = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        loss_c = (1 - ti).pow(self.gamma)          # (C,) or (B, C)
        if self.per_sample:
            loss_c = loss_c.mean(0)
        return (loss_c * self.w).sum()


class CELoss(nn.Module):
    """Unweighted multiclass cross-entropy (the paper's baseline)."""

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, target):
        return self.ce(logits, target[:, 0].long() if target.dim() == 5 else target.long())


def build_loss(name, ft_smooth=1e-6, ft_per_sample=False):
    if name == "dicece":
        # MONAI 1.3.1: the weight goes to CE (all 3 classes) and to Dice ([1, 3] without background)
        return DiceCELoss(include_background=False, to_onehot_y=True, softmax=True,
                          lambda_dice=1.0, lambda_ce=0.5,
                          weight=torch.tensor([0.05, 1.0, 3.0]))
    if name == "dicefocal":
        return DiceFocalLoss(include_background=False, to_onehot_y=True, softmax=True,
                             gamma=2.0, weight=torch.tensor([1.0, 3.0]),
                             lambda_dice=1.0, lambda_focal=0.5)
    if name == "focaltversky":
        return MultiClassFocalTverskyLoss(smooth=ft_smooth, per_sample=ft_per_sample)
    if name == "ce":
        return CELoss()
    raise ValueError(name)


RUN_NAMES = {"dicece": "DiceCE", "dicefocal": "Dice-Focal",
             "focaltversky": "Focal Tversky", "ce": "CE baseline"}
