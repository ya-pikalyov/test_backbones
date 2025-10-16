import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- Dice Loss ----
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        # preds: (B, C, H, W), raw logits
        preds = torch.softmax(preds, dim=1)
        targets_onehot = F.one_hot(targets, num_classes=preds.shape[1]).permute(0, 3, 1, 2).float()

        intersection = (preds * targets_onehot).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + targets_onehot.sum(dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        return 1 - dice.mean()


# ---- VariFocal Loss for Segmentation ----
class VariFocalLossSeg(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, preds, targets):
        B, C, H, W = preds.shape
        targets_onehot = F.one_hot(targets, num_classes=C).permute(0, 3, 1, 2).float()
        preds_prob = torch.softmax(preds, dim=1)

        # Positive and negative parts
        pos_loss = -(targets_onehot * torch.log(preds_prob + 1e-6))
        neg_loss = -(self.alpha * (preds_prob ** self.gamma) * (1 - targets_onehot) * torch.log(1 - preds_prob + 1e-6))

        loss = pos_loss + neg_loss
        return loss.mean() if self.reduction == "mean" else loss.sum()


# ---- Wrapper ----
class SegmentationLoss(nn.Module):
    """
    Combines CrossEntropy or VariFocal with Dice loss for segmentation.
    """
    def __init__(self, num_classes, use_vfl=False, ce_weight=None, dice_weight=1.0, main_weight=1.0):
        super().__init__()
        self.use_vfl = use_vfl
        self.dice = DiceLoss()
        self.dice_weight = dice_weight
        self.main_weight = main_weight

        if use_vfl:
            self.main_loss = VariFocalLossSeg()
        else:
            self.main_loss = nn.CrossEntropyLoss(weight=ce_weight)

    def forward(self, preds, targets):
        loss_main = self.main_loss(preds, targets)
        loss_dice = self.dice(preds, targets)
        return self.main_weight * loss_main + self.dice_weight * loss_dice
