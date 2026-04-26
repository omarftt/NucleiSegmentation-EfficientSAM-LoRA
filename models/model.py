import torch
import torch.nn as nn
import torch.nn.functional as F
from EfficientSAM.efficient_sam.efficient_sam import build_efficient_sam

import config
from models.lora import inject_lora

class DistanceMapHead(nn.Module):
    # Head to predict distance map from encoder features
    def __init__(self, in_channels=256, target_size=1024):
        super().__init__()
        self.target_size = target_size
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, features):
        out = self.head(features)
        out = F.interpolate(out, size=(self.target_size, self.target_size),
                            mode="bilinear", align_corners=False)
        return out.squeeze(1)


def build_model():
    model = build_efficient_sam(
        encoder_patch_embed_dim=384,
        encoder_num_heads=6,
        checkpoint=config.SAM_WEIGHTS,
    )

    # Inject LoRA and freeze encoder
    lora_params = inject_lora(model)

    # Unfreeze mask decoder
    for param in model.mask_decoder.parameters():
        param.requires_grad = True
    decoder_params = list(model.mask_decoder.parameters())

    # Distance head
    distance_head = DistanceMapHead()
    dist_head_params = list(distance_head.parameters())

    # Counting params
    trainable_params = lora_params + decoder_params + dist_head_params
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total}, Trainable: {trainable}")
    print(f"LoRA: {sum(p.numel() for p in lora_params)}")
    print(f"Decoder: {sum(p.numel() for p in decoder_params)}")
    print(f"Distance head: {sum(p.numel() for p in dist_head_params)}")

    return model, distance_head, trainable_params


def build_pretrained_model():
    # EfficientSAM-S without LoRA
    model = build_efficient_sam(
        encoder_patch_embed_dim=384,
        encoder_num_heads=6,
        checkpoint=config.SAM_WEIGHTS,
    )
    for param in model.parameters():
        param.requires_grad = False
    print("Loaded pretrained EfficientSAM-S without LORA")
    return model


def get_image_embeddings(model, images):
    return model.get_image_embeddings(images)


def predict_masks(model, image_embeddings, batched_points, batched_point_labels):
    return model.predict_masks(
        image_embeddings, batched_points, batched_point_labels,
        multimask_output=True,
        input_h=1024, input_w=1024, output_h=1024, output_w=1024,
    )


def save_checkpoint(model, distance_head, optimizer, epoch, fold, path):
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "fold": fold,
    }
    if distance_head is not None:
        state["distance_head_state_dict"] = distance_head.state_dict()
    torch.save(state, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(model, distance_head, path, device="cuda"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if distance_head is not None and "distance_head_state_dict" in checkpoint:
        distance_head.load_state_dict(checkpoint["distance_head_state_dict"])
    print(f"Checkpoint loaded: {path}")
