"""
可视化工具函数
"""

import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image


def visualize_heatmap(image, heatmap, alpha=0.5):
    """将热力图叠加到图片上

    Args:
        image: (H, W, 3) BGR图片
        heatmap: (H, W) 热力图，值范围[0, 1]
        alpha: 热力图透明度

    Returns:
        overlay: (H, W, 3) 叠加后的图片
    """
    # 调整热力图大小
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    # 归一化到[0, 255]
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)

    # 应用颜色映射
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # 叠加
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_color, alpha, 0)

    return overlay


def visualize_corners(image, corners, labels=None, colors=None, radius=10, thickness=-1):
    """在图片上可视化角点

    Args:
        image: (H, W, 3) BGR图片
        corners: list of (x, y) 角点坐标
        labels: list of str 角点标签
        colors: list of (B, G, R) 角点颜色
        radius: 圆点半径
        thickness: 线条粗细，-1表示填充

    Returns:
        image: 绘制后的图片（会修改原图）
    """
    if labels is None:
        labels = ['TL', 'TR', 'BR', 'BL']  # 左上、右上、右下、左下

    if colors is None:
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0)]  # 红绿蓝黄

    for i, (x, y) in enumerate(corners):
        x, y = int(x), int(y)
        color = colors[i % len(colors)]
        label = labels[i % len(labels)]

        # 绘制圆点
        cv2.circle(image, (x, y), radius, color, thickness)

        # 绘制标签
        cv2.putText(image, label, (x + 15, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return image


def visualize_edges(image, corners, color=(0, 255, 255), thickness=2):
    """在图片上绘制角点连线（边缘）

    Args:
        image: (H, W, 3) BGR图片
        corners: list of (x, y) 角点坐标
        color: (B, G, R) 线条颜色
        thickness: 线条粗细

    Returns:
        image: 绘制后的图片（会修改原图）
    """
    for i in range(len(corners)):
        pt1 = tuple(map(int, corners[i]))
        pt2 = tuple(map(int, corners[(i + 1) % len(corners)]))
        cv2.line(image, pt1, pt2, color, thickness)

    return image


def visualize_result(image_path, corners, corner_heatmap=None, edge_heatmap=None,
                     output_path=None, show_heatmap=False):
    """完整的结果可视化

    Args:
        image_path: 输入图片路径或 URL
        corners: list of (x, y) 角点坐标
        corner_heatmap: (4, H, W) 角点热力图（可选）
        edge_heatmap: (1, H, W) 边缘热力图（可选）
        output_path: 输出路径
        show_heatmap: 是否保存热力图可视化

    Returns:
        result_image: 可视化结果图片
    """
    # 读取原图（支持 URL）
    if isinstance(image_path, str) and (image_path.startswith('http://') or image_path.startswith('https://')):
        # 从 URL 加载
        response = requests.get(image_path, timeout=10)
        response.raise_for_status()
        pil_image = Image.open(BytesIO(response.content)).convert('RGB')
        # PIL 是 RGB，转换为 OpenCV 的 BGR
        image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    else:
        # 从本地路径加载
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

    # 绘制角点和边缘
    visualize_corners(image, corners)
    visualize_edges(image, corners)

    # 保存结果
    if output_path:
        # 确保输出路径有扩展名
        from pathlib import Path
        output_path_obj = Path(output_path)
        if not output_path_obj.suffix:
            output_path = str(output_path_obj) + '.jpg'

        cv2.imwrite(output_path, image)
        print(f"Result saved to {output_path}")

    # 可视化热力图
    if show_heatmap and corner_heatmap is not None:
        # 合并所有热力图到一张图上
        # 将4个角点热力图叠加
        combined_heatmap = np.zeros((corner_heatmap.shape[1], corner_heatmap.shape[2]), dtype=np.float32)
        for i in range(4):
            combined_heatmap = np.maximum(combined_heatmap, corner_heatmap[i])

        # 如果有边缘热力图，也叠加上去
        if edge_heatmap is not None:
            combined_heatmap = np.maximum(combined_heatmap, edge_heatmap[0])

        # 调整大小并转换为彩色热力图
        combined_heatmap = cv2.resize(combined_heatmap, (256, 256))
        combined_heatmap = (combined_heatmap * 255).astype(np.uint8)
        heatmap_vis = cv2.applyColorMap(combined_heatmap, cv2.COLORMAP_JET)

        if output_path:
            from pathlib import Path
            output_path_obj = Path(output_path)
            # 确保有扩展名
            if not output_path_obj.suffix:
                base_path = str(output_path_obj)
                heatmap_path = base_path + '_heatmap.jpg'
            else:
                # 替换扩展名前的部分
                heatmap_path = str(output_path_obj.with_stem(output_path_obj.stem + '_heatmap'))
            cv2.imwrite(heatmap_path, heatmap_vis)
            print(f"Heatmap saved to {heatmap_path}")

    return image


def save_training_visualization(image, pred_heatmap, gt_heatmap, output_path):
    """保存训练过程的可视化（预测 vs 真实）

    Args:
        image: (H, W, 3) 输入图片
        pred_heatmap: (C, H, W) 预测热力图
        gt_heatmap: (C, H, W) 真实热力图
        output_path: 输出路径
    """
    num_channels = pred_heatmap.shape[0]

    # 创建可视化（3行：原图、预测、真实）
    vis_height = 256
    vis_width = 256 * num_channels
    vis = np.zeros((vis_height * 3, vis_width, 3), dtype=np.uint8)

    # 第一行：原图（重复显示）
    image_resized = cv2.resize(image, (256, 256))
    for i in range(num_channels):
        vis[0:vis_height, i * 256:(i + 1) * 256] = image_resized

    # 第二行：预测热力图
    for i in range(num_channels):
        hm = pred_heatmap[i]
        hm = cv2.resize(hm, (256, 256))
        hm = (hm * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        vis[vis_height:vis_height * 2, i * 256:(i + 1) * 256] = hm_color

    # 第三行：真实热力图
    for i in range(num_channels):
        hm = gt_heatmap[i]
        hm = cv2.resize(hm, (256, 256))
        hm = (hm * 255).astype(np.uint8)
        hm_color = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
        vis[vis_height * 2:vis_height * 3, i * 256:(i + 1) * 256] = hm_color

    cv2.imwrite(output_path, vis)
