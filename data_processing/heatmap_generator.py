"""热力图生成模块。

生成角点热力图和边缘热力图，用于训练角点检测模型。
"""

import numpy as np
import cv2


def generate_corner_heatmap(corners, img_size, heatmap_size, sigma=2.0):
    """生成4通道角点热力图。

    Args:
        corners: 4个角点坐标 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        img_size: 原始图片尺寸 (width, height)
        heatmap_size: 热力图尺寸 (width, height)
        sigma: 高斯核标准差

    Returns:
        heatmap: (4, H, W) 的numpy数组，每个通道对应一个角点
    """
    img_w, img_h = img_size
    hm_w, hm_h = heatmap_size

    # 计算缩放比例
    scale_x = hm_w / img_w
    scale_y = hm_h / img_h

    # 初始化4通道热力图
    heatmap = np.zeros((4, hm_h, hm_w), dtype=np.float32)

    # 为每个角点生成高斯热力图
    for i, (x, y) in enumerate(corners):
        # 将角点坐标缩放到热力图尺寸
        hm_x = x * scale_x
        hm_y = y * scale_y

        # 生成高斯分布
        # 使用3*sigma作为有效半径
        radius = int(3 * sigma)

        # 计算高斯核的范围
        x_min = max(0, int(hm_x - radius))
        x_max = min(hm_w, int(hm_x + radius + 1))
        y_min = max(0, int(hm_y - radius))
        y_max = min(hm_h, int(hm_y + radius + 1))

        # 生成高斯核
        for py in range(y_min, y_max):
            for px in range(x_min, x_max):
                dx = px - hm_x
                dy = py - hm_y
                dist_sq = dx * dx + dy * dy
                value = np.exp(-dist_sq / (2 * sigma * sigma))
                heatmap[i, py, px] = max(heatmap[i, py, px], value)

    return heatmap


def generate_edge_heatmap(corners, img_size, heatmap_size, sigma=1.0):
    """生成1通道边缘热力图。

    连接4个角点形成四边形边缘。

    Args:
        corners: 4个角点坐标 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        img_size: 原始图片尺寸 (width, height)
        heatmap_size: 热力图尺寸 (width, height)
        sigma: 高斯核标准差

    Returns:
        heatmap: (1, H, W) 的numpy数组
    """
    img_w, img_h = img_size
    hm_w, hm_h = heatmap_size

    # 计算缩放比例
    scale_x = hm_w / img_w
    scale_y = hm_h / img_h

    # 缩放角点坐标
    scaled_corners = [
        (int(x * scale_x), int(y * scale_y))
        for x, y in corners
    ]

    # 创建临时画布绘制边缘
    edge_mask = np.zeros((hm_h, hm_w), dtype=np.uint8)

    # 绘制四边形的4条边
    pts = np.array(scaled_corners, dtype=np.int32)
    cv2.polylines(edge_mask, [pts], isClosed=True, color=255, thickness=1)

    # 对边缘进行高斯模糊，生成软边缘
    if sigma > 0:
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        edge_mask = cv2.GaussianBlur(edge_mask, (kernel_size, kernel_size), sigma)

    # 归一化到[0, 1]
    heatmap = edge_mask.astype(np.float32) / 255.0

    # 添加通道维度
    heatmap = heatmap[np.newaxis, :, :]  # (1, H, W)

    return heatmap
