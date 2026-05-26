"""
ONNX 导出脚本 - Corner Detector

将训练好的 PyTorch 模型导出为 ONNX 格式，用于微信小程序部署
支持配置文件和命令行参数
"""

import argparse
import os
import torch
import numpy as np

from models import CornerDetector
from utils import get_export_config


def parse_args():
    parser = argparse.ArgumentParser(description='Export Corner Detector to ONNX')

    # 配置文件
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    # 输入输出（可选，覆盖配置文件）
    parser.add_argument('--model', type=str, default=None,
                        help='PyTorch模型路径 (.pth)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出ONNX文件路径')

    # 导出设置（可选，覆盖配置文件）
    parser.add_argument('--opset', type=int, default=None,
                        help='ONNX opset版本')
    parser.add_argument('--simplify', action='store_true',
                        help='简化ONNX模型')
    parser.add_argument('--verify', action='store_true',
                        help='验证导出的模型')

    # 模型参数（可选，覆盖配置文件）
    parser.add_argument('--backbone', type=str, default=None, choices=['sa12', 'sa24', 't8'],
                        help='骨干网络: sa12, sa24 或 t8')
    parser.add_argument('--heatmap-size', type=int, default=None,
                        help='热力图输出尺寸 (默认64, 需与训练时一致)')

    return parser.parse_args()


def load_model(model_path, cfg):
    """加载PyTorch模型"""
    print(f"Loading PyTorch model from {model_path}")

    model = CornerDetector(
        backbone=cfg.export.model.backbone,
        pretrained_path=None,
        freeze_backbone=False,
        bifpn_channels=cfg.export.model.bifpn_channels,
        bifpn_layers=cfg.export.model.bifpn_layers,
        num_corners=cfg.export.model.num_corners,
        predict_edge=cfg.export.model.predict_edge,
        heatmap_size=cfg.export.model.heatmap_size,
    )

    checkpoint = torch.load(model_path, map_location='cpu')

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"  Loss: {checkpoint.get('loss', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)

    model.eval()
    return model


def export_onnx(model, output_path, opset_version=11, dynamic_axes=False, input_size=256):
    """导出ONNX模型"""
    print(f"\nExporting to ONNX (opset {opset_version})...")

    # 创建示例输入
    dummy_input = torch.randn(1, 3, input_size, input_size)

    # 动态轴配置
    if dynamic_axes:
        dynamic_axes_config = {
            'input': {0: 'batch_size'},
            'corner_heatmap': {0: 'batch_size'},
            'edge_heatmap': {0: 'batch_size'}
        }
    else:
        dynamic_axes_config = None

    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['corner_heatmap', 'edge_heatmap'],
        dynamic_axes=dynamic_axes_config
    )

    print(f"ONNX model saved to {output_path}")

    # 获取文件大小
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  File size: {file_size:.2f} MB")


def simplify_onnx(onnx_path):
    """简化ONNX模型"""
    try:
        import onnx
        from onnxsim import simplify
    except ImportError:
        print("onnx-simplifier not installed. Skipping simplification.")
        return

    print("\nSimplifying ONNX model...")
    model = onnx.load(onnx_path)
    model_simplified, check = simplify(model)

    if check:
        simplified_path = onnx_path.replace('.onnx', '_simplified.onnx')
        onnx.save(model_simplified, simplified_path)
        print(f"Simplified model saved to {simplified_path}")


def verify_onnx(onnx_path, pytorch_model, input_size=256):
    """验证ONNX模型"""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed. Skipping verification.")
        return

    print("\nVerifying ONNX model...")
    test_input = torch.randn(1, 3, input_size, input_size)

    with torch.no_grad():
        pytorch_corner, pytorch_edge = pytorch_model(test_input)

    session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    onnx_outputs = session.run(None, {'input': test_input.numpy()})

    corner_diff = np.abs(pytorch_corner.numpy() - onnx_outputs[0]).max()
    edge_diff = np.abs(pytorch_edge.numpy() - onnx_outputs[1]).max()

    print(f"  Corner diff: {corner_diff:.6f}, Edge diff: {edge_diff:.6f}")
    print("Verification passed!" if corner_diff < 1e-4 and edge_diff < 1e-4 else "Warning: outputs differ")


def analyze_onnx(onnx_path):
    """分析ONNX模型"""
    try:
        import onnx
    except ImportError:
        return

    print("\nAnalyzing ONNX model...")
    model = onnx.load(onnx_path)

    op_types = {}
    for node in model.graph.node:
        op_types[node.op_type] = op_types.get(node.op_type, 0) + 1

    print(f"  Total nodes: {len(model.graph.node)}")

    if 'Einsum' in op_types:
        print(f"\nWarning: Found Einsum operator (WeChat incompatible)")
    else:
        print(f"\nNo unsupported operators (WeChat compatible)")


def main():
    args = parse_args()

    # 加载配置文件并与命令行参数合并
    cfg = get_export_config(args.config, args)

    print(f"Configuration loaded from: {args.config}")
    print(f"Backbone: {cfg.export.model.backbone}")
    print(f"Heatmap size: {cfg.export.model.heatmap_size}")

    # 检查文件
    if not os.path.exists(cfg.export.io.model):
        raise FileNotFoundError(f"Model not found: {cfg.export.io.model}")

    # 加载模型
    model = load_model(cfg.export.io.model, cfg)

    # 导出ONNX
    export_onnx(
        model,
        cfg.export.io.output,
        cfg.export.settings.opset,
        cfg.export.settings.dynamic_axes,
        cfg.export.data.input_size
    )

    # 分析ONNX
    analyze_onnx(cfg.export.io.output)

    # 简化ONNX
    if cfg.export.settings.simplify:
        simplify_onnx(cfg.export.io.output)

    # 验证ONNX
    if cfg.export.settings.verify:
        verify_onnx(cfg.export.io.output, model, cfg.export.data.input_size)

    print(f"\nExport completed! ONNX model: {cfg.export.io.output}")


if __name__ == '__main__':
    main()
