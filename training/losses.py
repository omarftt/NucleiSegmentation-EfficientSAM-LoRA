import torch
import torch.nn.functional as F


def dice_loss(pred, target, smooth=1.0):
    pred_flat = pred.reshape(pred.shape[0], -1)
    target_flat = target.reshape(target.shape[0], -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2.0*intersection+smooth)/(union+smooth)
    return (1.0-dice).mean()


def focal_bce_loss(pred, target, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    p_t = pred * target + (1-pred) * (1-target)
    focal_weight = alpha * (1-p_t) ** gamma
    return (focal_weight * bce).mean()


def segmentation_loss(pred_masks, gt_masks):
    return dice_loss(pred_masks, gt_masks) + focal_bce_loss(pred_masks, gt_masks)


def distance_map_loss(pred_dist, gt_dist):
    return F.mse_loss(pred_dist, gt_dist)


def total_loss(seg_loss_val, dist_loss_val, dist_weight=0.5):
    return seg_loss_val + dist_weight * dist_loss_val
