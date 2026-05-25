"""
Edge Loss - 边缘热力图损失

简单的 MSE Loss，用于辅助训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeLoss(nn.Module):
    """
    边缘热力图损失

    使用 MSE Loss 计算预测边缘热力图和真实边缘热力图之间的差异
    """

    def __init__(self, reduction='mean'):
        """
        Args:
            reduction: 'none' | 'mean' | 'sum'
        """
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred: (B, 1, H, W) 预测的边缘热力图
            target: (B, 1, H, W) 真实的边缘热力图

        Returns:
            loss: scalar tensor
        """
        return F.mse_loss(pred, target, reduction=self.reduction)


if __name__ == '__main__':
    # 测试
    loss_fn = EdgeLoss()

    pred = torch.randn(2, 1, 64, 64)
    target = torch.randn(2, 1, 64, 64)

    loss = loss_fn(pred, target)
    print(f"Edge Loss: {loss.item():.4f}")
    print(f"Shape: {loss.shape}")
