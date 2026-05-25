"""
Corner Detector - 完整的角点检测模型

组合 FastViT Backbone + BiFPN + Heatmap Head
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple

try:
    from .backbone import FastViTBackbone
    from .bifpn import BiFPN
    from .head import HeatmapHead
except ImportError:
    # 当直接运行此文件时
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.backbone import FastViTBackbone
    from models.bifpn import BiFPN
    from models.head import HeatmapHead


class CornerDetector(nn.Module):
    """
    完整的角点检测模型

    架构: FastViT-SA12 -> BiFPN -> Heatmap Head
    输入: (B, 3, 256, 256)
    输出: corner_heatmap (B, 4, H, H), edge_heatmap (B, 1, H, H)
           其中 H 为 heatmap_size (默认64, 可配置为128等)
    """

    def __init__(
        self,
        backbone='sa12',
        pretrained_path=None,
        freeze_backbone=False,
        bifpn_channels=256,
        bifpn_layers=3,
        num_corners=4,
        predict_edge=True,
        heatmap_size=64,
    ):
        """
        Args:
            backbone: 模型变体 ('sa12' 或 't8')
            pretrained_path: FastViT 预训练模型路径
            freeze_backbone: 是否冻结 backbone
            bifpn_channels: BiFPN 特征通道数
            bifpn_layers: BiFPN 层数
            num_corners: 角点数量
            predict_edge: 是否预测边缘热力图
            heatmap_size: 热力图输出尺寸 (默认64, 可选128等)
        """
        super().__init__()

        self.heatmap_size = heatmap_size

        print("=" * 80)
        print("初始化 CornerDetector")
        print("=" * 80)

        # 1. Backbone: FastViT
        print("\n[1/3] 初始化 Backbone...")
        self.backbone = FastViTBackbone(
            backbone=backbone,
            pretrained_path=pretrained_path,
            freeze_backbone=freeze_backbone,
        )

        # 2. Neck: BiFPN
        print("\n[2/3] 初始化 BiFPN...")
        self.bifpn = BiFPN(
            in_channels_list=self.backbone.feature_channels,  # [64, 128, 256, 512]
            out_channels=bifpn_channels,
            num_layers=bifpn_layers,
        )

        # 3. Head: Heatmap Prediction
        print("\n[3/3] 初始化 Heatmap Head...")
        self.head = HeatmapHead(
            in_channels=bifpn_channels,
            num_corners=num_corners,
            predict_edge=predict_edge,
        )

        print("\n" + "=" * 80)
        print("[OK] CornerDetector 初始化完成")
        print("=" * 80)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: 输入图像 (B, 3, 256, 256)

        Returns:
            corner_heatmap: (B, 4, heatmap_size, heatmap_size)
            edge_heatmap: (B, 1, heatmap_size, heatmap_size) 或 None
        """
        # 1. Backbone: 提取多尺度特征
        features = self.backbone(x)  # {'C2': ..., 'C3': ..., 'C4': ..., 'C5': ...}

        # 2. BiFPN: 特征融合
        fused_features = self.bifpn(features)  # {'P2': ..., 'P3': ..., 'P4': ..., 'P5': ...}

        # 3. Head: 预测热力图（使用 P2，分辨率最高）
        # P2 是 32x32，需要上采样到目标热力图尺寸
        # 计算上采样倍数: heatmap_size / 32
        scale_factor = self.heatmap_size / 32
        p2_upsampled = torch.nn.functional.interpolate(
            fused_features['P2'],
            size=(self.heatmap_size, self.heatmap_size),
            mode='bilinear',
            align_corners=False
        )
        corner_heatmap, edge_heatmap = self.head(p2_upsampled)

        return corner_heatmap, edge_heatmap

    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        backbone_params = sum(p.numel() for p in self.backbone.parameters())
        bifpn_params = sum(p.numel() for p in self.bifpn.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())

        info = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "backbone_params": backbone_params,
            "bifpn_params": bifpn_params,
            "head_params": head_params,
            "model_size_mb": total_params * 4 / 1024 / 1024,
        }

        return info


def test_corner_detector():
    """测试完整模型"""
    print("\n" + "=" * 80)
    print("测试 CornerDetector")
    print("=" * 80)

    # 创建模型
    model = CornerDetector(
        pretrained_path="pretrained/fastvit_sa12.pth.tar",
        freeze_backbone=False,
        bifpn_channels=256,
        bifpn_layers=3,
        num_corners=4,
        predict_edge=True,
        heatmap_size=64,
    )
    model.eval()

    # 测试输入
    x = torch.randn(2, 3, 256, 256)
    print(f"\n输入: {x.shape}")

    # 前向传播
    print("\n执行前向传播...")
    with torch.no_grad():
        corner_heatmap, edge_heatmap = model(x)

    # 打印输出
    print(f"\n输出:")
    print(f"  corner_heatmap: {corner_heatmap.shape}")
    print(f"  edge_heatmap: {edge_heatmap.shape if edge_heatmap is not None else None}")

    # 验证输出尺寸
    expected_corner = (2, 4, 64, 64)
    expected_edge = (2, 1, 64, 64)

    print(f"\n验证输出尺寸:")
    corner_correct = tuple(corner_heatmap.shape) == expected_corner
    edge_correct = tuple(edge_heatmap.shape) == expected_edge if edge_heatmap is not None else True

    print(f"  {'[OK]' if corner_correct else '[FAIL]'} corner_heatmap: {tuple(corner_heatmap.shape)} (期望: {expected_corner})")
    print(f"  {'[OK]' if edge_correct else '[FAIL]'} edge_heatmap: {tuple(edge_heatmap.shape) if edge_heatmap is not None else None} (期望: {expected_edge})")

    # 验证输出范围
    print(f"\n验证输出范围:")
    corner_min, corner_max = corner_heatmap.min().item(), corner_heatmap.max().item()
    edge_min, edge_max = (edge_heatmap.min().item(), edge_heatmap.max().item()) if edge_heatmap is not None else (0, 0)

    print(f"  corner_heatmap: [{corner_min:.4f}, {corner_max:.4f}] (期望: [0, 1])")
    if edge_heatmap is not None:
        print(f"  edge_heatmap: [{edge_min:.4f}, {edge_max:.4f}] (期望: [0, 1])")

    # 模型信息
    info = model.get_model_info()
    print(f"\n模型信息:")
    print(f"  总参数: {info['total_params']:,}")
    print(f"  可训练参数: {info['trainable_params']:,}")
    print(f"  - Backbone: {info['backbone_params']:,}")
    print(f"  - BiFPN: {info['bifpn_params']:,}")
    print(f"  - Head: {info['head_params']:,}")
    print(f"  模型大小: {info['model_size_mb']:.2f} MB (FP32)")

    if corner_correct and edge_correct:
        print(f"\n[OK] CornerDetector 测试通过！")
    else:
        print(f"\n[FAIL] CornerDetector 测试失败")


if __name__ == "__main__":
    test_corner_detector()
