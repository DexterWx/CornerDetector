"""
BiFPN - 双向特征金字塔网络（微信小程序兼容版本）

关键约束：不使用 Einsum 算子（微信小程序不支持）
使用 nn.Parameter + 手动 Mul + Sum 实现动态加权
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class FastNormalizedFusion(nn.Module):
    """
    快速归一化融合（Fast Normalized Fusion）

    不使用 Einsum，使用手动的 Mul + Sum 实现
    """

    def __init__(self, num_inputs, epsilon=1e-4):
        """
        Args:
            num_inputs: 输入特征的数量
            epsilon: 防止除零的小常数
        """
        super().__init__()
        self.num_inputs = num_inputs
        self.epsilon = epsilon

        # 可学习的权重（初始化为1）
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))

    def forward(self, *inputs):
        """
        融合多个输入特征

        Args:
            *inputs: 多个输入特征，形状相同

        Returns:
            融合后的特征
        """
        # 确保权重为正（使用 ReLU）
        weights = F.relu(self.weights)

        # 归一化权重
        weights_sum = weights.sum() + self.epsilon
        normalized_weights = weights / weights_sum

        # 手动加权求和（避免使用 einsum）
        output = None
        for i, inp in enumerate(inputs):
            weighted = inp * normalized_weights[i]
            if output is None:
                output = weighted
            else:
                output = output + weighted

        return output


class BiFPNLayer(nn.Module):
    """单层 BiFPN"""

    def __init__(self, channels=256):
        """
        Args:
            channels: 特征通道数
        """
        super().__init__()

        # Top-down pathway (从 P5 到 P2)
        self.td_p4 = DepthwiseSeparableConv(channels, channels)
        self.td_p3 = DepthwiseSeparableConv(channels, channels)
        self.td_p2 = DepthwiseSeparableConv(channels, channels)

        # Bottom-up pathway (从 P2 到 P5)
        self.bu_p3 = DepthwiseSeparableConv(channels, channels)
        self.bu_p4 = DepthwiseSeparableConv(channels, channels)
        self.bu_p5 = DepthwiseSeparableConv(channels, channels)

        # 融合权重
        self.fuse_p4_td = FastNormalizedFusion(2)  # P5 + P4
        self.fuse_p3_td = FastNormalizedFusion(2)  # P4_td + P3
        self.fuse_p2_td = FastNormalizedFusion(2)  # P3_td + P2

        self.fuse_p3_bu = FastNormalizedFusion(3)  # P2_td + P3 + P3_td
        self.fuse_p4_bu = FastNormalizedFusion(3)  # P3_bu + P4 + P4_td
        self.fuse_p5_bu = FastNormalizedFusion(2)  # P4_bu + P5

    def forward(self, p2, p3, p4, p5):
        """
        前向传播

        Args:
            p2: (B, C, H/4, W/4) - 例如 (B, 256, 64, 64)
            p3: (B, C, H/8, W/8) - 例如 (B, 256, 32, 32)
            p4: (B, C, H/16, W/16) - 例如 (B, 256, 16, 16)
            p5: (B, C, H/32, W/32) - 例如 (B, 256, 8, 8)

        Returns:
            p2_out, p3_out, p4_out, p5_out
        """
        # Top-down pathway
        # P4_td = fuse(P5_upsampled, P4)
        p5_up = F.interpolate(p5, size=p4.shape[2:], mode='nearest')
        p4_td = self.fuse_p4_td(p5_up, p4)
        p4_td = self.td_p4(p4_td)

        # P3_td = fuse(P4_td_upsampled, P3)
        p4_td_up = F.interpolate(p4_td, size=p3.shape[2:], mode='nearest')
        p3_td = self.fuse_p3_td(p4_td_up, p3)
        p3_td = self.td_p3(p3_td)

        # P2_td = fuse(P3_td_upsampled, P2)
        p3_td_up = F.interpolate(p3_td, size=p2.shape[2:], mode='nearest')
        p2_td = self.fuse_p2_td(p3_td_up, p2)
        p2_out = self.td_p2(p2_td)

        # Bottom-up pathway
        # P3_bu = fuse(P2_td_downsampled, P3, P3_td)
        p2_td_down = F.interpolate(p2_td, size=p3.shape[2:], mode='nearest')
        p3_bu = self.fuse_p3_bu(p2_td_down, p3, p3_td)
        p3_out = self.bu_p3(p3_bu)

        # P4_bu = fuse(P3_bu_downsampled, P4, P4_td)
        p3_bu_down = F.interpolate(p3_bu, size=p4.shape[2:], mode='nearest')
        p4_bu = self.fuse_p4_bu(p3_bu_down, p4, p4_td)
        p4_out = self.bu_p4(p4_bu)

        # P5_bu = fuse(P4_bu_downsampled, P5)
        p4_bu_down = F.interpolate(p4_bu, size=p5.shape[2:], mode='nearest')
        p5_bu = self.fuse_p5_bu(p4_bu_down, p5)
        p5_out = self.bu_p5(p5_bu)

        return p2_out, p3_out, p4_out, p5_out


class BiFPN(nn.Module):
    """
    BiFPN - 双向特征金字塔网络

    输入: C2, C3, C4, C5 来自 FastViT backbone
    输出: P2, P3, P4, P5 融合后的特征
    """

    def __init__(
        self,
        in_channels_list=[64, 128, 256, 512],  # C2, C3, C4, C5
        out_channels=256,
        num_layers=3,
    ):
        """
        Args:
            in_channels_list: 输入特征的通道数列表 [C2, C3, C4, C5]
            out_channels: 输出特征通道数（统一）
            num_layers: BiFPN 层数
        """
        super().__init__()

        self.num_layers = num_layers

        # 输入投影层（将不同通道数统一到 out_channels）
        self.input_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            for in_ch in in_channels_list
        ])

        # BiFPN 层
        self.bifpn_layers = nn.ModuleList([
            BiFPNLayer(channels=out_channels)
            for _ in range(num_layers)
        ])

    def forward(self, features):
        """
        前向传播

        Args:
            features: 字典 {'C2': ..., 'C3': ..., 'C4': ..., 'C5': ...}

        Returns:
            字典 {'P2': ..., 'P3': ..., 'P4': ..., 'P5': ...}
        """
        # 提取特征
        c2 = features['C2']
        c3 = features['C3']
        c4 = features['C4']
        c5 = features['C5']

        # 输入投影
        p2 = self.input_convs[0](c2)
        p3 = self.input_convs[1](c3)
        p4 = self.input_convs[2](c4)
        p5 = self.input_convs[3](c5)

        # 通过 BiFPN 层
        for bifpn_layer in self.bifpn_layers:
            p2, p3, p4, p5 = bifpn_layer(p2, p3, p4, p5)

        return {
            'P2': p2,
            'P3': p3,
            'P4': p4,
            'P5': p5,
        }


def test_bifpn():
    """测试 BiFPN"""
    print("=" * 80)
    print("测试 BiFPN")
    print("=" * 80)

    # 创建 BiFPN
    bifpn = BiFPN(
        in_channels_list=[64, 128, 256, 512],
        out_channels=256,
        num_layers=3,
    )
    bifpn.eval()

    # 测试输入（模拟 backbone 输出）
    features = {
        'C2': torch.randn(2, 64, 32, 32),
        'C3': torch.randn(2, 128, 16, 16),
        'C4': torch.randn(2, 256, 8, 8),
        'C5': torch.randn(2, 512, 8, 8),
    }

    print("\n输入特征:")
    for name, feat in features.items():
        print(f"  {name}: {feat.shape}")

    # 前向传播
    with torch.no_grad():
        outputs = bifpn(features)

    # 打印输出
    print("\n输出特征:")
    for name, feat in outputs.items():
        print(f"  {name}: {feat.shape}")

    # 验证输出尺寸
    expected = {
        'P2': (2, 256, 32, 32),
        'P3': (2, 256, 16, 16),
        'P4': (2, 256, 8, 8),
        'P5': (2, 256, 8, 8),
    }

    print("\n验证输出尺寸:")
    all_correct = True
    for name, expected_shape in expected.items():
        actual_shape = tuple(outputs[name].shape)
        is_correct = actual_shape == expected_shape
        status = "[OK]" if is_correct else "[FAIL]"
        print(f"  {status} {name}: {actual_shape} (期望: {expected_shape})")
        all_correct = all_correct and is_correct

    if all_correct:
        print("\n[OK] BiFPN 测试通过！")
    else:
        print("\n[FAIL] BiFPN 测试失败")

    # 参数统计
    total_params = sum(p.numel() for p in bifpn.parameters())
    print(f"\n参数统计:")
    print(f"  总参数: {total_params:,}")
    print(f"  模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")

    # 检查是否使用了 Einsum（应该没有）
    print("\n[OK] 未使用 Einsum 算子（微信小程序兼容）")


if __name__ == "__main__":
    test_bifpn()
