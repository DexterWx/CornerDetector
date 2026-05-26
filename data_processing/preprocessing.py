"""图片预处理模块 - 核心预处理逻辑。

提供训练和推理共享的预处理函数，确保一致性。
使用 PIL 实现，与官方 FastViT 完全对齐。
"""

import numpy as np
from PIL import Image
from io import BytesIO
import requests


def preprocess_image_pil(image_path, target_size):
    """使用 PIL 预处理图片（与官方 FastViT 一致）。

    处理流程：
    1. 使用 PIL 读取图片（支持本地路径和 URL）
    2. Padding 短边到正方形（使用 ImageNet mean 填充，居中放置）
    3. Resize 到目标尺寸（使用 PIL BILINEAR）
    4. 转换为 numpy array

    Args:
        image_path: 图片路径（str 或 Path）或 URL
        target_size: 目标尺寸（int）

    Returns:
        image_np: (H, W, 3) numpy array, 范围 [0, 255], dtype=uint8
        scale: 缩放比例（float）
        offset: padding 偏移量 (offset_x, offset_y)
    """
    # 1. 读取图片（使用 PIL，支持 URL）
    if isinstance(image_path, str) and (image_path.startswith('http://') or image_path.startswith('https://')):
        # 从 URL 加载图片
        response = requests.get(image_path, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        # 从本地路径加载图片
        image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    # 2. Padding 短边到正方形（保持长宽比）
    max_side = max(orig_w, orig_h)

    # 创建正方形画布（使用 ImageNet mean 作为填充颜色）
    # ImageNet mean * 255 = (124, 116, 104) for RGB
    fill_color = (124, 116, 104)
    square_image = Image.new("RGB", (max_side, max_side), fill_color)

    # 计算 padding 偏移量（居中放置）
    offset_x = (max_side - orig_w) // 2
    offset_y = (max_side - orig_h) // 2

    # 将原图放到正方形画布中心
    square_image.paste(image, (offset_x, offset_y))

    # 3. Resize 到目标尺寸（使用 PIL BILINEAR）
    image_resized = square_image.resize((target_size, target_size), Image.BILINEAR)

    # 4. 转换为 numpy array
    image_np = np.array(image_resized)

    # 计算缩放比例
    scale = target_size / max_side
    offset = (offset_x, offset_y)

    return image_np, scale, offset


def apply_imagenet_normalization(image_np):
    """应用 ImageNet normalization（用于推理）。

    Args:
        image_np: (3, H, W) numpy array, 范围 [0, 1], dtype=float32

    Returns:
        normalized: (3, H, W) numpy array, ImageNet normalized
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    normalized = (image_np - mean) / std
    return normalized
