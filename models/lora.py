import math
import torch
import torch.nn as nn
import config

ENCODER_DIM = 384

class Lora_QKV(nn.Module):

    def __init__(self, qkv_proj, rank=config.LORA_RANK, alpha=config.LORA_ALPHA):
        super().__init__()
        self.qkv_proj = qkv_proj
        self.dim = qkv_proj.in_features
        self.rank = rank
        self.scaling = alpha / rank

        self.linear_a_q = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, self.dim, bias=False)
        self.linear_a_v = nn.Linear(self.dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, self.dim, bias=False)

        # A with Kaiming, B with zeros
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_v.weight)

    def forward(self, x):
        qkv = self.qkv_proj(x)
        delta_q = self.linear_b_q(self.linear_a_q(x)) * self.scaling
        delta_v = self.linear_b_v(self.linear_a_v(x)) * self.scaling
        q = qkv[..., :self.dim] + delta_q
        k = qkv[..., self.dim:2 * self.dim]
        v = qkv[..., 2*self.dim:] + delta_v
        return torch.cat([q, k, v], dim=-1)


def inject_lora(model, rank=config.LORA_RANK, alpha=config.LORA_ALPHA):
    # Freeze encoder and prompt encoder. Inject LORA into all 12 blocks
    for param in model.image_encoder.parameters():
        param.requires_grad = False
    for param in model.prompt_encoder.parameters():
        param.requires_grad = False

    lora_params = []
    for i, blk in enumerate(model.image_encoder.blocks):
        original_qkv = blk.attn.qkv
        assert isinstance(original_qkv, nn.Linear)
        assert original_qkv.in_features == ENCODER_DIM

        lora_qkv = Lora_QKV(original_qkv, rank=rank, alpha=alpha)
        blk.attn.qkv = lora_qkv

        original_qkv.weight.requires_grad = False
        if original_qkv.bias is not None:
            original_qkv.bias.requires_grad = False

        lora_params.extend(lora_qkv.linear_a_q.parameters())
        lora_params.extend(lora_qkv.linear_b_q.parameters())
        lora_params.extend(lora_qkv.linear_a_v.parameters())
        lora_params.extend(lora_qkv.linear_b_v.parameters())

    return lora_params
