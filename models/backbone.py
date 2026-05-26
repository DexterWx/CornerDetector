"""
FastViT Backbone for Corner Detection

从预训练的 FastViT-SA12 提取多尺度特征 (C2, C3, C4, C5)
用于后续的 BiFPN 特征融合

FastViT-SA12 配置:
- layers: [2, 2, 6, 2]
- embed_dims: [64, 128, 256, 512]
- 输入: 256x256 -> stem -> 64x64 (C1)
- Stage1: 64x64 -> 32x32 (C2, 64 channels)
- Stage2: 32x32 -> 16x16 (C3, 128 channels)
- Stage3: 16x16 -> 8x8 (C4, 256 channels)
- Stage4: 8x8 -> 8x8 (C5, 512 channels, 无下采样)
"""

import torch
import torch.nn as nn
from typing import Dict

try:
    from .fastvit import fastvit_sa12, fastvit_sa24, fastvit_t8
    from .modules.mobileone import reparameterize_model
except ImportError:
    # 当直接运行此文件时
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.fastvit import fastvit_sa12, fastvit_sa24, fastvit_t8
    from models.modules.mobileone import reparameterize_model


# 模型配置映射
BACKBONE_CONFIGS = {
    'sa12': {
        'model_fn': fastvit_sa12,
        'feature_channels': [64, 128, 256, 512],
        'description': 'FastViT-SA12 (标准精度模型)'
    },
    'sa24': {
        'model_fn': fastvit_sa24,
        'feature_channels': [64, 128, 256, 512],
        'description': 'FastViT-SA24 (高精度模型)'
    },
    't8': {
        'model_fn': fastvit_t8,
        'feature_channels': [48, 96, 192, 384],
        'description': 'FastViT-T8 (轻量级模型)'
    }
}


class FastViTBackbone(nn.Module):
    """FastViT 骨干网络，提取多尺度特征"""

    def __init__(self, backbone='sa12', pretrained_path=None, freeze_backbone=False):
        """
        Args:
            backbone: 模型变体 ('sa12', 'sa24' 或 't8')
            pretrained_path: 预训练模型路径 (.pth.tar)
            freeze_backbone: 是否冻结 backbone 参数
        """
        super().__init__()

        # 验证 backbone 类型
        if backbone not in BACKBONE_CONFIGS:
            raise ValueError(f"不支持的 backbone: {backbone}. 可选: {list(BACKBONE_CONFIGS.keys())}")

        self.backbone_type = backbone
        config = BACKBONE_CONFIGS[backbone]

        # 创建 FastViT 模型（fork_feat=True 用于提取中间特征）
        print(f"创建 {config['description']} 模型...")
        self.model = config['model_fn'](fork_feat=True)

        # 加载预训练权重
        if pretrained_path is not None:
            self._load_pretrained(pretrained_path)

        # Reparameterize 模型（重要！将训练时的多分支结构合并为单分支）
        print("Reparameterizing 模型...")
        self.model = reparameterize_model(self.model)

        # 冻结 backbone
        if freeze_backbone:
            print("冻结 backbone 参数...")
            for param in self.model.parameters():
                param.requires_grad = False

        # 特征输出索引（根据 FastViT 的 fork_feat 实现）
        # out_indices = [0, 2, 4, 6] 对应 [stage0, stage1, stage2, stage3]
        self.out_indices = [0, 2, 4, 6]

        # 特征通道数（根据模型变体）
        self.feature_channels = config['feature_channels']  # C2, C3, C4, C5

        print(f"[OK] FastViT-{backbone.upper()} Backbone 初始化完成")
        print(f"  特征通道: {self.feature_channels}")

    def _load_pretrained(self, pretrained_path):
        """加载预训练权重"""
        print(f"加载预训练权重: {pretrained_path}")

        checkpoint = torch.load(pretrained_path, map_location="cpu")

        # 处理不同的 checkpoint 格式
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # 加载权重（允许部分匹配，因为我们使用 fork_feat=True）
        missing_keys, unexpected_keys = self.model.load_state_dict(
            state_dict, strict=False
        )

        # 打印加载信息
        if missing_keys:
            print(f"  缺失的键 ({len(missing_keys)}): {missing_keys[:3]}...")
        if unexpected_keys:
            print(f"  未预期的键 ({len(unexpected_keys)}): {unexpected_keys[:3]}...")

        print("[OK] 预训练权重加载完成")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        前向传播，提取多尺度特征

        Args:
            x: 输入图像 (B, 3, 256, 256)

        Returns:
            features: 多尺度特征字典
                - C2: (B, C2, 32, 32)
                - C3: (B, C3, 16, 16)
                - C4: (B, C4, 8, 8)
                - C5: (B, C5, 8, 8)
            其中 C2, C3, C4, C5 的通道数取决于 backbone 类型
        """
        # Stem: 256x256 -> 64x64
        x = self.model.patch_embed(x)  # (B, 64, 64, 64)

        # 提取各 stage 的特征
        # network 结构 (SA12/SA24): [stage0, downsample, stage1, downsample, stage2, downsample, pos_emb, stage3]
        # 索引:                       0        1          2        3          4        5          6        7
        # network 结构 (T8):        [stage0, downsample, stage1, downsample, stage2, downsample, stage3]
        # 索引:                       0        1          2        3          4        5          6
        features = {}

        # Stage 0 -> C2 (64, 32, 32)
        x = self.model.network[0](x)  # (B, 64, 64, 64)
        # 需要手动下采样到 32x32
        c2 = nn.functional.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        features['C2'] = self.model.norm0(c2)

        # Downsample
        x = self.model.network[1](x)  # (B, 128, 32, 32)

        # Stage 1 -> C3 (128, 16, 16)
        x = self.model.network[2](x)  # (B, 128, 32, 32)
        c3 = nn.functional.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        features['C3'] = self.model.norm2(c3)

        # Downsample
        x = self.model.network[3](x)  # (B, 256, 16, 16)

        # Stage 2 -> C4 (256, 8, 8)
        x = self.model.network[4](x)  # (B, 256, 16, 16)
        c4 = nn.functional.interpolate(x, scale_factor=0.5, mode='bilinear', align_corners=False)
        features['C4'] = self.model.norm4(c4)

        # Downsample
        x = self.model.network[5](x)  # (B, 512, 8, 8)

        # Position embedding (if exists) - SA12/SA24 有，T8 没有
        stage3_idx = 6
        if len(self.model.network) > 7:
            # SA12/SA24: 有 pos_emb 层
            x = self.model.network[6](x)  # RepCPE
            stage3_idx = 7

        # Stage 3 -> C5 (512, 8, 8)
        x = self.model.network[stage3_idx](x)  # (B, 512, 8, 8)
        features['C5'] = self.model.norm6(x)

        return features


def test_backbone():
    """测试 backbone"""
    print("=" * 80)
    print("测试 FastViT Backbone")
    print("=" * 80)

    # 创建 backbone
    backbone = FastViTBackbone(
        pretrained_path="pretrained/fastvit_sa12.pth.tar",
        freeze_backbone=False,
    )
    backbone.eval()

    # 测试输入
    x = torch.randn(2, 3, 256, 256)
    print(f"\n输入: {x.shape}")

    # 前向传播
    with torch.no_grad():
        features = backbone(x)

    # 打印特征
    print("\n输出特征:")
    for name, feat in features.items():
        print(f"  {name}: {feat.shape}")

    # 验证特征尺寸
    expected = {
        "C2": (2, 64, 32, 32),
        "C3": (2, 128, 16, 16),
        "C4": (2, 256, 8, 8),
        "C5": (2, 512, 8, 8),
    }

    print("\n验证特征尺寸:")
    all_correct = True
    for name, expected_shape in expected.items():
        actual_shape = tuple(features[name].shape)
        is_correct = actual_shape == expected_shape
        status = "[OK]" if is_correct else "[FAIL]"
        print(f"  {status} {name}: {actual_shape} (期望: {expected_shape})")
        all_correct = all_correct and is_correct

    if all_correct:
        print("\n[OK] 所有特征尺寸正确！")
    else:
        print("\n[FAIL] 特征尺寸不匹配")

    # 参数统计
    total_params = sum(p.numel() for p in backbone.parameters())
    trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"\n参数统计:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")


if __name__ == "__main__":
    test_backbone()
