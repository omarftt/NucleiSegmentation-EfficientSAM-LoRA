import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_dice(pred, gt):
    # Semantic Dice on binary foreground
    pred_bin = (pred > 0).astype(np.float32)
    gt_bin = (gt > 0).astype(np.float32)
    intersection = (pred_bin * gt_bin).sum()
    total = pred_bin.sum() + gt_bin.sum()
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    return (2.0 * intersection) / total


def compute_aji(pred, gt):
    # Aggregated Jaccard Index (Kumar et al. 2017)
    gt_ids = np.unique(gt)[1:]
    pred_ids = np.unique(pred)[1:]

    if len(gt_ids) == 0 and len(pred_ids) == 0:
        return 1.0
    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    gt_masks = {gid: (gt == gid) for gid in gt_ids}
    pred_masks = {pid: (pred == pid) for pid in pred_ids}

    total_inter = 0.0
    total_union = 0.0
    matched_pred = set()

    for gid in gt_ids:
        g = gt_masks[gid]
        best_iou, best_pid, best_inter, best_union = 0, None, 0, 0

        for pid in pred_ids:
            inter = np.logical_and(g, pred_masks[pid]).sum()
            if inter == 0:
                continue
            union = np.logical_or(g, pred_masks[pid]).sum()
            iou = inter / union
            if iou > best_iou:
                best_iou, best_pid, best_inter, best_union = iou, pid, inter, union

        if best_pid is not None:
            total_inter += best_inter
            total_union += best_union
            matched_pred.add(best_pid)
        else:
            total_union += g.sum()

    for pid in pred_ids:
        if pid not in matched_pred:
            total_union += pred_masks[pid].sum()

    return total_inter / total_union if total_union > 0 else 0.0


def compute_pq(pred, gt, iou_threshold=0.5):
    # Panoptic Quality = DQ x SQ
    gt_ids = np.unique(gt)[1:]
    pred_ids = np.unique(pred)[1:]

    if len(gt_ids) == 0 and len(pred_ids) == 0:
        return 1.0
    if len(gt_ids) == 0 or len(pred_ids) == 0:
        return 0.0

    gt_masks = {gid: (gt == gid) for gid in gt_ids}
    pred_masks = {pid: (pred == pid) for pid in pred_ids}

    # IoU matrix + Hungarian matching
    iou_matrix = np.zeros((len(gt_ids), len(pred_ids)))
    for i, gid in enumerate(gt_ids):
        for j, pid in enumerate(pred_ids):
            inter = np.logical_and(gt_masks[gid], pred_masks[pid]).sum()
            if inter == 0:
                continue
            union = np.logical_or(gt_masks[gid], pred_masks[pid]).sum()
            iou_matrix[i, j] = inter / union

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    tp, matched_iou_sum = 0, 0.0
    matched_gt, matched_pred = set(), set()
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] > iou_threshold:
            tp += 1
            matched_iou_sum += iou_matrix[r, c]
            matched_gt.add(r)
            matched_pred.add(c)

    fp = len(pred_ids) - len(matched_pred)
    fn = len(gt_ids) - len(matched_gt)
    dq = tp / (tp + 0.5 * fp + 0.5 * fn) if (tp + fp + fn) > 0 else 0.0
    sq = (matched_iou_sum / tp) if tp > 0 else 0.0
    return dq * sq


def compute_all_metrics(pred, gt):
    return {
        "dice": compute_dice(pred, gt),
        "aji": compute_aji(pred, gt),
        "pq": compute_pq(pred, gt),
    }
