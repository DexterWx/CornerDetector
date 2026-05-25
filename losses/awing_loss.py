"""
Adaptive Wing Loss - 角点热力图损失

参考论文: Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression
https://arxiv.org/abs/1904.07399

AWing Loss 是一种改进的损失函数，对小误差更敏感，适合热力图回归任务
"""

import torch
import torch.nn as nn
import math


class AdaptiveWingLoss(nn.Module):
    """
    Adaptive Wing Loss

    特点:
    - 对小误差（接近峰值的区域）更敏感
    - 对大误差（背景区域）更鲁棒
    - 适合热力图回归任务
    """

    def __init__(
        self,
        omega=14,
        theta=0.5,
        epsilon=1,
        alpha=2.1,
        reduction='mean'
    ):
        """
        Args:
            omega: 控制非线性部分的形状
            theta: 线性和非线性部分的切换阈值
            epsilon: 控制曲率
            alpha: 控制非线性部分的幅度
            reduction: 'none' | 'mean' | 'sum'
        """
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) 预测的热力图
            target: (B, C, H, W) 真实的热力图

        Returns:
            loss: scalar tensor
        """
        # 计算绝对误差
        delta = (target - pred).abs()

        # AWing Loss 的两个部分
        # 当 |y - y*| < theta 时，使用非线性部分（对小误差敏感）
        # 当 |y - y*| >= theta 时，使用线性部分（对大误差鲁棒）

        A = self.omega * (1 / (1 + torch.pow(self.theta / self.epsilon, self.alpha - target))) * \
            (self.alpha - target) * torch.pow(self.theta / self.epsilon, self.alpha - target - 1) * (1 / self.epsilon)
        C = self.theta * A - self.omega * torch.log(1 + torch.pow(self.theta / self.epsilon, self.alpha - target))

        # 非线性部分（小误差）
        loss_nonlinear = self.omega * torch.log(1 + torch.pow(delta / self.epsilon, self.alpha - target))

        # 线性部分（大误差）
        loss_linear = A * delta - C

        # 根据阈值选择
        loss = torch.where(delta < self.theta, loss_nonlinear, loss_linear)

        # Reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class AWingLoss(nn.Module):
    """
    简化版 Adaptive Wing Loss（带前景加权）

    使用固定参数，并用 target 值作为权重掩码，
    让角点峰值区域（前景）获得远大于背景的权重，
    避免梯度被大量背景像素主导。
    """

    def __init__(
        self,
        omega=14,
        theta=0.5,
        epsilon=1,
        alpha=2.1,
        foreground_weight=5.0,
        reduction='mean'
    ):
        """
        Args:
            omega: 控制非线性部分的形状 (default: 14)
            theta: 线性和非线性部分的切换阈值 (default: 0.5)
            epsilon: 控制曲率 (default: 1)
            alpha: 控制非线性部分的幅度 (default: 2.1)
            foreground_weight: 前景权重倍数，target=1 处的权重 (default: 5.0)
            reduction: 'none' | 'mean' | 'sum' (加权模式下仅 mean 有效)
        """
        super().__init__()
        self.omega = omega
        self.theta = theta
        self.epsilon = epsilon
        self.alpha = alpha
        self.foreground_weight = foreground_weight
        self.reduction = reduction

    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) 预测的热力图
            target: (B, C, H, W) 真实的热力图

        Returns:
            loss: scalar tensor
        """
        # 计算绝对误差
        delta = (target - pred).abs()

        # 预计算常量（不依赖target）
        A = self.omega * (1 / (1 + math.pow(self.theta / self.epsilon, self.alpha - 1))) * \
            (self.alpha - 1) * math.pow(self.theta / self.epsilon, self.alpha - 2) * (1 / self.epsilon)
        C = self.theta * A - self.omega * math.log(1 + math.pow(self.theta / self.epsilon, self.alpha - 1))

        # 非线性部分（小误差）
        loss_nonlinear = self.omega * torch.log(1 + torch.pow(delta / self.epsilon, self.alpha - 1))

        # 线性部分（大误差）
        loss_linear = A * delta - C

        # 根据阈值选择
        loss = torch.where(delta < self.theta, loss_nonlinear, loss_linear)

        # 前景加权：weight = target * (fg_weight - 1) + 1
        # 背景 (target≈0): weight ≈ 1
        # 前景 (target≈1): weight ≈ fg_weight
        # 高斯边缘 (target≈0.5): weight ≈ (fg_weight + 1) / 2，过渡自然
        weight = target * (self.foreground_weight - 1.0) + 1.0
        weighted_loss = loss * weight

        if self.reduction == 'mean':
            return weighted_loss.sum() / weight.sum()
        elif self.reduction == 'sum':
            return weighted_loss.sum()
        else:
            return weighted_loss


if __name__ == '__main__':
    # 测试
    loss_fn = AWingLoss()

    # 模拟热力图
    pred = torch.randn(2, 4, 64, 64)
    target = torch.randn(2, 4, 64, 64).clamp(0, 1)  # 热力图范围 [0, 1]

    loss = loss_fn(pred, target)
    print(f"AWing Loss: {loss.item():.4f}")
    print(f"Shape: {loss.shape}")

    # 测试梯度
    pred.requires_grad = True
    loss = loss_fn(pred, target)
    loss.backward()
    print(f"Gradient shape: {pred.grad.shape}")
    print(f"Gradient mean: {pred.grad.mean().item():.6f}")
