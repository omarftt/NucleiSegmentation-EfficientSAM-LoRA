
import torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np

import config
from data.dataset import NuInsSeg, discover_samples, get_fold_splits, extract_prompts_dist_m, match_points_to_nuclei, PIXEL_MEAN, PIXEL_STD
from models.model import build_model, build_pretrained_model, get_image_embeddings, predict_masks, save_checkpoint, load_checkpoint
from training.losses import segmentation_loss, distance_map_loss, total_loss
from utils.metrics import compute_all_metrics
from utils.utils import build_instance_map_from_masks, vis_instance_seg


def train_one_epoch(model, distance_head, dataloader, optimizer, device):
    model.train()
    distance_head.train()

    c_seg_loss = 0.0
    c_dist_loss = 0.0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Train", leave=False):
        images = batch["image"].to(device)
        label_masks = batch["label_mask"].numpy()
        distance_maps = batch["distance_map"].to(device)

        optimizer.zero_grad()

        # Encode images once
        image_embeddings = get_image_embeddings(model, images)

        # Predict distance maps
        pred_dist = distance_head(image_embeddings)
        dist_loss_val = distance_map_loss(pred_dist, distance_maps)

        # Per-nucleus segmentation loss
        batch_seg_loss = torch.tensor(0.0, device=device)
        total_nuclei = 0
        for b in range(images.shape[0]):
            gt_dist_np = batch["distance_map"][b].numpy()
            gt_mask_np = label_masks[b]

            points, labels = extract_prompts_dist_m(gt_dist_np)
            if len(points) == 0:
                continue

            matched = match_points_to_nuclei(points, gt_mask_np)
            if len(matched) == 0:
                continue

            img_emb = image_embeddings[b:b+1]

            # Process in chunks to avoid OOM on dense images
            for chunk_start in range(0, len(matched), config.DECODER_CHUNK_SIZE):
                chunk = matched[chunk_start:chunk_start + config.DECODER_CHUNK_SIZE]
                n = len(chunk)

                pts_tensor = torch.zeros(1, n, 1, 2, device=device)
                lbl_tensor = torch.ones(1, n, 1, dtype=torch.long, device=device)
                gt_masks_list = []

                for j, (pt_xy, nucleus_mask) in enumerate(chunk):
                    pts_tensor[0, j, 0, 0] = float(pt_xy[0])
                    pts_tensor[0, j, 0, 1] = float(pt_xy[1])
                    gt_masks_list.append(torch.from_numpy(nucleus_mask).float().to(device))

                gt_masks_tensor = torch.stack(gt_masks_list)

                pred_masks_out, iou_preds = predict_masks(model, img_emb, pts_tensor, lbl_tensor)

                # Pick best mask per query
                best_idx = iou_preds[0].argmax(dim=1)
                pred_masks_selected = []
                for j in range(n):
                    pred_masks_selected.append(torch.sigmoid(pred_masks_out[0, j, best_idx[j]]))
                pred_masks_selected = torch.stack(pred_masks_selected)

                seg_loss_val = segmentation_loss(pred_masks_selected, gt_masks_tensor)
                batch_seg_loss = batch_seg_loss + seg_loss_val * n
                total_nuclei += n

        if total_nuclei > 0:
            batch_seg_loss = batch_seg_loss/total_nuclei

        loss = total_loss(batch_seg_loss, dist_loss_val, config.DIST_LOSS_WEIGHT)
        loss.backward()
        optimizer.step()

        c_seg_loss+=batch_seg_loss.item()
        c_dist_loss+=dist_loss_val.item()
        num_batches+=1

    avg_seg = c_seg_loss/max(num_batches,1)
    avg_dist = c_dist_loss/max(num_batches,1)
    return avg_seg, avg_dist


@torch.no_grad()
def evaluate(model, distance_head, dataloader, device, use_gt_prompts=False, save_vis=False, vis_dir=None):
    model.eval()
    if distance_head is not None:
        distance_head.eval()

    all_metrics = {"dice":[], "aji":[], "pq":[]}
    vis_count = 0

    for batch in tqdm(dataloader, desc="Eval", leave=False):
        images = batch["image"].to(device)
        label_masks = batch["label_mask"].numpy()
        distance_maps_np = batch["distance_map"].numpy()

        image_embeddings = get_image_embeddings(model, images)

        for b in range(images.shape[0]):
            gt_mask = label_masks[b]

            if use_gt_prompts:
                points, labels = extract_prompts_dist_m(distance_maps_np[b])
            else:
                pred_dist = distance_head(image_embeddings[b:b+1])
                points, labels = extract_prompts_dist_m(pred_dist[0].cpu().numpy())

            if len(points) == 0:
                pred_instance_map = np.zeros_like(gt_mask)
            else:
                masks_list, scores_list = [], []
                img_emb = image_embeddings[b:b+1]

                # Process in chunks to avoid OOM
                for chunk_start in range(0, len(points), config.DECODER_CHUNK_SIZE):
                    chunk_pts = points[chunk_start:chunk_start + config.DECODER_CHUNK_SIZE]
                    n = len(chunk_pts)

                    pts_tensor = torch.zeros(1, n, 1, 2, device=device)
                    lbl_tensor = torch.ones(1, n, 1, dtype=torch.long, device=device)
                    for j in range(n):
                        pts_tensor[0, j, 0, 0] = float(chunk_pts[j, 0])
                        pts_tensor[0, j, 0, 1] = float(chunk_pts[j, 1])

                    pred_masks_out, iou_preds = predict_masks(model, img_emb, pts_tensor, lbl_tensor)

                    best_idx = iou_preds[0].argmax(dim=1)
                    for j in range(n):
                        mask_prob = torch.sigmoid(pred_masks_out[0, j, best_idx[j]])
                        masks_list.append((mask_prob.cpu().numpy() > 0.5).astype(np.uint8))
                        scores_list.append(iou_preds[0, j, best_idx[j]].item())

                pred_instance_map = build_instance_map_from_masks(masks_list, scores_list, gt_mask.shape)

            metrics = compute_all_metrics(pred_instance_map, gt_mask)
            for k in all_metrics:
                all_metrics[k].append(metrics[k])

            if save_vis and vis_count < 5:
                img_np = batch["image"][b].permute(1, 2, 0).numpy()
                img_np = img_np*np.array(PIXEL_STD)+np.array(PIXEL_MEAN)
                img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                save_path = os.path.join(vis_dir, f"sample_{vis_count}.png")
                vis_instance_seg(img_np, gt_mask, pred_instance_map, save_path)
                vis_count += 1

    return {k: np.mean(v) for k, v in all_metrics.items()}


def train_fold(fold, train_indices, val_indices, samples, device="cuda"):
    # Train single fold

    # Loading model
    model, distance_head, trainable_params = build_model()
    model = model.to(device)
    distance_head = distance_head.to(device)

    #Loading data
    train_ds = NuInsSeg(samples, train_indices, augment=True)
    val_ds = NuInsSeg(samples, val_indices, augment=False)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4,pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,num_workers=2, pin_memory=True)

    #Loading optimzier and scheduler
    optimizer = torch.optim.AdamW(trainable_params,lr=config.LR,weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS)

    ckpt_dir = os.path.join(config.CHECKPOINT_DIR, f"fold_{fold}")
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join("runs", f"fold_{fold}"))

    best_aji = 0.0
    patience_counter = 0
    for epoch in tqdm(range(config.NUM_EPOCHS),desc=f"Fold {fold+1}"):
        seg_loss, dist_loss = train_one_epoch(model, distance_head, train_loader, optimizer, device)
        scheduler.step()

        writer.add_scalar("train/seg_loss", seg_loss, epoch)
        writer.add_scalar("train/dist_loss", dist_loss, epoch)

        # Validation every 5 epochs
        if (epoch+1) % 5 == 0 or epoch==config.NUM_EPOCHS-1:
            results = evaluate(model, distance_head, val_loader, device, use_gt_prompts=False)
            writer.add_scalar("val/aji", results["aji"], epoch)

            tqdm.write(f"Epoch {epoch+1} with Seg: {seg_loss:.4f}, Dist: {dist_loss:.4f}, AJI: {results['aji']:.4f}")

            if results["aji"] > best_aji:
                best_aji = results["aji"]
                patience_counter = 0
                save_checkpoint(model, distance_head, optimizer, epoch, fold, os.path.join(ckpt_dir,"best_model.pth"))
            else:
                patience_counter += 1

            if patience_counter >= config.EARLY_STOPPING:
                break

    writer.close()
    save_checkpoint(model, distance_head, optimizer, config.NUM_EPOCHS-1, fold,
                    os.path.join(ckpt_dir, "last_model.pth"))

    return model, distance_head


def run_train(device="cuda"):
    samples = discover_samples(config.DATA_ROOT)
    folds = get_fold_splits(samples)

    for fold, (train_idx, val_idx) in enumerate(folds):
        print(f"Fold {fold+1}")
        train_fold(fold, train_idx, val_idx, samples, device)


def run_eval(experiment, device="cuda"):
    # Run evaluation based on experiment
    samples = discover_samples(config.DATA_ROOT)
    folds = get_fold_splits(samples)

    vis_dir = os.path.join("visualizations", f"exp{experiment}")
    os.makedirs(vis_dir, exist_ok=True)

    fold_results = []
    for fold, (_, val_idx) in enumerate(folds):
        print(f"Fold {fold+1}")

        val_ds = NuInsSeg(samples, val_idx, augment=False)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)
        vis_kwargs = {"save_vis": fold == 0, "vis_dir": vis_dir}

        # Zero-shot. Pretrained model with gt prompts
        if experiment == 1:
            # Load model
            model = build_pretrained_model().to(device)
            # Do evaluation
            results = evaluate(model, None, val_loader, device, use_gt_prompts=True, **vis_kwargs)

        # Lora with gt prompts
        elif experiment == 2:
            #Load models
            model, distance_head, _ = build_model()
            model = model.to(device)
            distance_head = distance_head.to(device)

            #Load weights
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"fold_{fold}", "best_model.pth")
            load_checkpoint(model, distance_head, ckpt_path, device)

            # Do evaluation
            results = evaluate(model, distance_head, val_loader, device, use_gt_prompts=True, **vis_kwargs)

        # Lora with predicted prompts
        elif experiment == 3:
            #Load models
            model, distance_head, _ = build_model()
            model = model.to(device)
            distance_head = distance_head.to(device)

            #Load weights
            ckpt_path = os.path.join(config.CHECKPOINT_DIR, f"fold_{fold}", "best_model.pth")
            load_checkpoint(model, distance_head, ckpt_path, device)

            # Do evaluation
            results = evaluate(model, distance_head, val_loader, device, use_gt_prompts=False, **vis_kwargs)

        print(f" Dice: {results['dice']:.4f}, AJI: {results['aji']:.4f}, PQ: {results['pq']:.4f}")
        fold_results.append(results)

    print(f"Across 5 folds:")
    for metric in ["dice", "aji", "pq"]:
        values = [c_result[metric] for c_result in fold_results]
        print(f"{metric.upper()}: {np.mean(values)*100}")

    return fold_results
