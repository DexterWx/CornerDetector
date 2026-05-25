"""
Heatmap Head - 热力图预测头

将 BiFPN 输出的特征转换为角点热力图和边缘热力图
"""

import torch
import torch.nn as nn


class HeatmapHead(nn.Module):
    """
    热力图预测头

    输入: P2 特征 (B, 256, 64, 64) - 来自 BiFPN
    输出:
        - corner_heatmap: (B, 4, 64, 64) - 4个角点的热力图
        - edge_heatmap: (B, 1, 64, 64) - 边缘热力图（可选）
    """

    def __init__(
        self,
        in_channels=256,
        num_corners=4,
        predict_edge=True,
        hidden_channels=128,
    ):
        """
        Args:
            in_channels: 输入特征通道数（来自 BiFPN 的 P2）
            num_corners: 角点数量（默认4个）
            predict_edge: 是否预测边缘热力图
            hidden_channels: 中间层通道数
        """
        super().__init__()

        self.num_corners = num_corners
        self.predict_edge = predict_edge

        # 角点预测分支
        self.corner_head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, num_corners, kernel_size=1),
            nn.Sigmoid(),  # 输出范围 [0, 1]
        )

        # 边缘预测分支（可选）
        if predict_edge:
            self.edge_head = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(hidden_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_channels, 1, kernel_size=1),
                nn.Sigmoid(),  # 输出范围 [0, 1]
            )

        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征 (B, in_channels, H, W)

        Returns:
            corner_heatmap: (B, num_corners, H, W)
            edge_heatmap: (B, 1, H, W) 或 None
        """
        corner_heatmap = self.corner_head(x)

        if self.predict_edge:
            edge_heatmap = self.edge_head(x)
            return corner_heatmap, edge_heatmap
        else:
            return corner_heatmap, None


def test_head():
    """测试 Head"""
    print("=" * 80)
    print("测试 Heatmap Head")
    print("=" * 80)

    # 创建 head
    head = HeatmapHead(
        in_channels=256,
        num_corners=4,
        predict_edge=True,
        hidden_channels=128,
    )
    head.eval()

    # 测试输入（模拟 BiFPN 的 P2 输出）
    x = torch.randn(2, 256, 64, 64)
    print(f"\n输入: {x.shape}")

    # 前向传播
    with torch.no_grad():
        corner_heatmap, edge_heatmap = head(x)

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

    corner_range_ok = 0 <= corner_min and corner_max <= 1
    edge_range_ok = (0 <= edge_min and edge_max <= 1) if edge_heatmap is not None else True

    if corner_correct and edge_correct and corner_range_ok and edge_range_ok:
        print(f"\n[OK] Head 测试通过！")
    else:
        print(f"\n[FAIL] Head 测试失败")

    # 参数统计
    total_params = sum(p.numel() for p in head.parameters())
    print(f"\n参数统计:")
    print(f"  总参数: {total_params:,}")
    print(f"  模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")


if __name__ == "__main__":
    test_head()
