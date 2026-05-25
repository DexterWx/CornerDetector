"""
FastViT 核心模块 - 精简版

从 ml-fastvit 复制并移除 timm 依赖
"""

import torch
import torch.nn as nn
from typing import Tuple

# ImageNet 标准化参数（替代 timm.data）
IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    """Truncated normal initialization."""
    def norm_cdf(x):
        # 确保 x 是 tensor
        if not isinstance(x, torch.Tensor):
            x = torch.tensor(x, dtype=torch.float32)
        return (1.0 + torch.erf(x / (2.0 ** 0.5))) / 2.0

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l.item() - 1, 2 * u.item() - 1)
        tensor.erfinv_()
        tensor.mul_(std * (2.0 ** 0.5))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


__all__ = [
    "DropPath",
    "trunc_normal_",
    "IMAGENET_DEFAULT_MEAN",
    "IMAGENET_DEFAULT_STD",
]
