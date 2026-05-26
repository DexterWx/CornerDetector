"""
推理脚本 - Corner Detector

支持 PyTorch 模型和 ONNX 模型推理
支持配置文件和命令行参数
"""

import argparse
import os
import time
import cv2
import numpy as np
import torch
from pathlib import Path

from models import CornerDetector
from data_processing import preprocess_image_pil
from utils import extract_corners_from_heatmap, visualize_result, get_inference_config


def parse_args():
    parser = argparse.ArgumentParser(description='Corner Detector Inference')

    # 配置文件
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    # 输入输出（可选，覆盖配置文件）
    parser.add_argument('--image', type=str, default=None,
                        help='输入图片路径或 URL')
    parser.add_argument('--model', type=str, default=None,
                        help='模型路径 (.pth 或 .onnx)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出图片路径')
    parser.add_argument('--visualize', action='store_true',
                        help='可视化热力图')

    # 模型参数（可选，覆盖配置文件）
    parser.add_argument('--backbone', type=str, default=None, choices=['sa12', 'sa24', 't8'],
                        help='骨干网络: sa12, sa24 或 t8')
    parser.add_argument('--heatmap-size', type=int, default=None,
                        help='热力图输出尺寸 (默认64, 需与训练时一致)')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)')

    return parser.parse_args()


def load_pytorch_model(model_path, device, cfg):
    """加载PyTorch模型"""
    print(f"Loading PyTorch model from {model_path}")

    # 创建模型
    model = CornerDetector(
        backbone=cfg.inference.model.backbone,
        pretrained_path=None,
        freeze_backbone=False,
        bifpn_channels=cfg.inference.model.bifpn_channels,
        bifpn_layers=cfg.inference.model.bifpn_layers,
        num_corners=cfg.inference.model.num_corners,
        predict_edge=cfg.inference.model.predict_edge,
        heatmap_size=cfg.inference.model.heatmap_size,
    )

    # 加载权重
    checkpoint = torch.load(model_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"  Loss: {checkpoint.get('loss', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model


def load_onnx_model(model_path):
    """加载ONNX模型"""
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("请安装 onnxruntime: pip install onnxruntime 或 onnxruntime-gpu")

    print(f"Loading ONNX model from {model_path}")

    # 创建推理会话
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)

    print(f"  Providers: {session.get_providers()}")

    return session


def preprocess_for_inference(image_path, target_size=256):
    """预处理图片用于推理（支持本地路径和 URL）"""
    # 获取原图尺寸
    from PIL import Image
    from io import BytesIO
    import requests

    if isinstance(image_path, str) and (image_path.startswith('http://') or image_path.startswith('https://')):
        # 从 URL 加载
        response = requests.get(image_path, timeout=10)
        response.raise_for_status()
        orig_image = Image.open(BytesIO(response.content))
    else:
        # 从本地路径加载
        orig_image = Image.open(image_path)

    orig_size = orig_image.size  # (width, height)

    # 使用共享的预处理逻辑
    image_np, scale, offset = preprocess_image_pil(image_path, target_size)

    # 转换为 CHW 格式并归一化到 [0, 1]
    image_chw = np.transpose(image_np / 255.0, (2, 0, 1)).astype(np.float32)

    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    image_normalized = (image_chw - mean) / std

    return image_normalized, scale, offset, orig_size


def inference_pytorch(model, image_path, device):
    """PyTorch模型推理"""
    # 预处理
    image_normalized, scale, offset, orig_size = preprocess_for_inference(image_path)

    # 转换为tensor并添加batch维度
    image_tensor = torch.from_numpy(image_normalized).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        start_time = time.time()
        corner_heatmap, edge_heatmap = model(image_tensor)
        # GPU 需要同步以获得准确的计时
        if device.type == 'cuda':
            torch.cuda.synchronize()
        inference_time = time.time() - start_time

    # 转换为numpy
    corner_heatmap = corner_heatmap.cpu().numpy()[0]  # (4, 64, 64)
    edge_heatmap = edge_heatmap.cpu().numpy()[0]      # (1, 64, 64)

    return corner_heatmap, edge_heatmap, scale, offset, orig_size, inference_time


def inference_onnx(session, image_path):
    """ONNX模型推理"""
    # 预处理
    image_normalized, scale, offset, orig_size = preprocess_for_inference(image_path)

    # 添加batch维度
    image_batch = np.expand_dims(image_normalized, axis=0)

    # 获取输入输出名称
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]

    # 推理
    start_time = time.time()
    outputs = session.run(output_names, {input_name: image_batch})
    inference_time = time.time() - start_time

    corner_heatmap = outputs[0][0]  # (4, 64, 64)
    edge_heatmap = outputs[1][0]    # (1, 64, 64)

    return corner_heatmap, edge_heatmap, scale, offset, orig_size, inference_time


def main():
    args = parse_args()

    # 加载配置文件并与命令行参数合并
    cfg = get_inference_config(args.config, args)

    # 检查必需参数
    if not cfg.inference.io.image:
        raise ValueError("必须指定输入图片路径 (--image 或在配置文件中设置)")

    # 检查文件（支持 URL）
    image_path = cfg.inference.io.image
    is_url = isinstance(image_path, str) and (image_path.startswith('http://') or image_path.startswith('https://'))

    if not is_url and not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not os.path.exists(cfg.inference.model.path):
        raise FileNotFoundError(f"Model not found: {cfg.inference.model.path}")

    print(f"Configuration loaded from: {args.config}")
    print(f"Backbone: {cfg.inference.model.backbone}")
    print(f"Heatmap size: {cfg.inference.model.heatmap_size}")

    # 判断模型类型
    model_ext = Path(cfg.inference.model.path).suffix.lower()

    if model_ext == '.pth':
        # PyTorch模型
        device = torch.device(cfg.inference.device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")

        model = load_pytorch_model(cfg.inference.model.path, device, cfg)
        corner_heatmap, edge_heatmap, scale, offset, orig_size, inference_time = \
            inference_pytorch(model, cfg.inference.io.image, device)

    elif model_ext == '.onnx':
        # ONNX模型
        session = load_onnx_model(cfg.inference.model.path)
        corner_heatmap, edge_heatmap, scale, offset, orig_size, inference_time = \
            inference_onnx(session, cfg.inference.io.image)

    else:
        raise ValueError(f"Unsupported model format: {model_ext}")

    print(f"Inference time: {inference_time * 1000:.2f}ms")
    print(f"Heatmap size: {corner_heatmap.shape}")

    # 提取角点（使用 DocAligner 方法：直接放大到原图尺寸
    corners = extract_corners_from_heatmap(
        corner_heatmap, scale, offset, orig_size=orig_size,
        heatmap_threshold=cfg.inference.data.heatmap_threshold, use_centroid=True)

    print("\nDetected corners:")
    for i, (x, y) in enumerate(corners):
        print(f"  Corner {i}: ({x:.1f}, {y:.1f})")

    # 可视化
    visualize_result(cfg.inference.io.image, corners, corner_heatmap, edge_heatmap,
                     cfg.inference.io.output, cfg.inference.io.visualize)


if __name__ == '__main__':
    main()
