"""
评估指标工具函数
"""

import numpy as np


def extract_corners_from_heatmap(corner_heatmap, scale=1.0, offset=(0, 0),
                                  img_size=256, heatmap_size=64,
                                  orig_size=None, heatmap_threshold=0.3, use_centroid=True):
    """从热力图中提取角点坐标

    参考 DocAligner 的方法：
    1. 直接放大热力图到原图尺寸（而不是输入图片尺寸）
    2. 阈值过滤
    3. 二值化
    4. 找最大轮廓的质心
    5. 得到的坐标直接就是原图坐标

    Args:
        corner_heatmap: (B, 4, H, W) 或 (4, H, W) 角点热力图
        scale: 缩放比例（用于恢复到原图坐标）
        offset: (offset_x, offset_y) 偏移量（用于恢复到原图坐标）
        img_size: 输入图片尺寸
        heatmap_size: 热力图尺寸
        orig_size: (orig_w, orig_h) 原图尺寸，如果提供则直接放大到原图
        heatmap_threshold: 热力图阈值，低于此值的像素会被过滤
        use_centroid: 是否使用质心法（True）或简单argmax（False）

    Returns:
        corners: (B, 4, 2) 或 (4, 2) 角点坐标 (x, y)
    """
    import cv2

    # 处理单张图片的情况
    if corner_heatmap.ndim == 3:
        corner_heatmap = corner_heatmap[np.newaxis, ...]  # (1, 4, H, W)
        single_image = True
    else:
        single_image = False

    batch_size = corner_heatmap.shape[0]
    corners = np.zeros((batch_size, 4, 2))

    offset_x, offset_y = offset

    # 计算目标尺寸：如果提供了原图尺寸，直接放大到原图；否则放大到输入图片尺寸
    if orig_size is not None:
        # DocAligner 方法：直接放大到原图尺寸
        target_w, target_h = orig_size
        # 原图经过 padding 后的正方形尺寸
        max_side = max(target_w, target_h)
        # 注意：cv2.resize 参数顺序是 (width, height)
        target_size = (max_side, max_side)  # 正方形，宽高相同
        need_coord_transform = False  # 不需要坐标转换，直接就是原图坐标
    else:
        # 传统方法：放大到输入图片尺寸
        target_size = (img_size, img_size)
        need_coord_transform = True  # 需要坐标转换

    for b in range(batch_size):
        for i in range(4):
            heatmap = corner_heatmap[b, i]  # (H, W)

            if use_centroid:
                # DocAligner 方法：质心法
                # 1. 放大热力图到目标尺寸
                heatmap_resized = cv2.resize(heatmap, target_size,
                                            interpolation=cv2.INTER_LINEAR)

                # 2. 阈值过滤
                heatmap_resized[heatmap_resized < heatmap_threshold] = 0

                # 3. 转换为 uint8 并二值化
                heatmap_uint8 = np.uint8(heatmap_resized * 255)
                _, binary = cv2.threshold(heatmap_uint8, 0, 255, cv2.THRESH_BINARY)

                # 4. 找轮廓
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                              cv2.CHAIN_APPROX_SIMPLE)

                if len(contours) > 0:
                    # 5. 找最大轮廓
                    max_contour = max(contours, key=cv2.contourArea)

                    # 6. 计算质心
                    M = cv2.moments(max_contour)
                    if M['m00'] != 0:
                        x_coord = M['m10'] / M['m00']
                        y_coord = M['m01'] / M['m00']
                    else:
                        # 如果质心计算失败，回退到最大值位置
                        max_idx = np.argmax(heatmap_resized)
                        y_coord, x_coord = np.unravel_index(max_idx, heatmap_resized.shape)
                else:
                    # 如果没有找到轮廓，回退到最大值位置
                    max_idx = np.argmax(heatmap_resized)
                    y_coord, x_coord = np.unravel_index(max_idx, heatmap_resized.shape)

                if need_coord_transform:
                    # 输入图片坐标 -> 原图坐标
                    x_orig = (x_coord / scale) - offset_x
                    y_orig = (y_coord / scale) - offset_y
                else:
                    # 已经是原图坐标系，只需要减去 padding 偏移
                    x_orig = x_coord - offset_x
                    y_orig = y_coord - offset_y

            else:
                # 原始方法：简单 argmax
                max_idx = np.argmax(heatmap)
                y, x = np.unravel_index(max_idx, heatmap.shape)

                # 转换到输入图片坐标（添加像素中心对齐）
                x_img = (x + 0.5) * (img_size / heatmap_size) - 0.5
                y_img = (y + 0.5) * (img_size / heatmap_size) - 0.5

                # 输入图片坐标 -> 原图坐标（考虑padding和缩放）
                x_orig = (x_img / scale) - offset_x
                y_orig = (y_img / scale) - offset_y

            corners[b, i] = [x_orig, y_orig]

    # 如果输入是单张图片，返回单张结果
    if single_image:
        return corners[0]  # (4, 2)

    return corners  # (B, 4, 2)


def corner_distance_error(pred_corners, gt_corners):
    """计算预测角点和真实角点之间的欧氏距离

    Args:
        pred_corners: (B, 4, 2) 或 (4, 2) 预测角点坐标
        gt_corners: (B, 4, 2) 或 (4, 2) 真实角点坐标

    Returns:
        distances: (B, 4) 或 (4,) 每个角点的距离
        mean_error: float 平均距离误差
        per_corner_error: (4,) 每个角点的平均误差
    """
    # 处理单张图片的情况
    if pred_corners.ndim == 2:
        pred_corners = pred_corners[np.newaxis, ...]
        gt_corners = gt_corners[np.newaxis, ...]
        single_image = True
    else:
        single_image = False

    # 计算欧氏距离
    distances = np.sqrt(np.sum((pred_corners - gt_corners) ** 2, axis=2))  # (B, 4)

    # 统计指标
    mean_error = np.mean(distances)
    per_corner_error = np.mean(distances, axis=0)  # (4,)

    # 如果输入是单张图片，返回单张结果
    if single_image:
        return distances[0], mean_error, per_corner_error

    return distances, mean_error, per_corner_error


def corner_accuracy(distances, threshold):
    """计算给定阈值下的角点准确率

    Args:
        distances: (B, 4) 或 (N,) 角点距离
        threshold: float 距离阈值（像素）

    Returns:
        accuracy: float 准确率（百分比）
    """
    accuracy = np.mean(distances < threshold) * 100
    return accuracy


def heatmap_peak_accuracy(pred_heatmap, gt_heatmap, threshold=2):
    """计算热力图峰值位置的准确率

    Args:
        pred_heatmap: (B, C, H, W) 预测热力图
        gt_heatmap: (B, C, H, W) 真实热力图
        threshold: int 峰值位置距离阈值（热力图像素）

    Returns:
        accuracy: float 准确率（百分比）
    """
    batch_size, num_channels = pred_heatmap.shape[:2]
    correct = 0
    total = batch_size * num_channels

    for b in range(batch_size):
        for c in range(num_channels):
            # 找到预测和真实的峰值位置
            pred_peak = np.unravel_index(np.argmax(pred_heatmap[b, c]),
                                          pred_heatmap[b, c].shape)
            gt_peak = np.unravel_index(np.argmax(gt_heatmap[b, c]),
                                        gt_heatmap[b, c].shape)

            # 计算距离
            distance = np.sqrt((pred_peak[0] - gt_peak[0]) ** 2 +
                              (pred_peak[1] - gt_peak[1]) ** 2)

            if distance < threshold:
                correct += 1

    accuracy = (correct / total) * 100
    return accuracy


def calculate_metrics(distances, thresholds=[5, 10, 15, 20]):
    """计算完整的评估指标

    Args:
        distances: (N, 4) 所有样本的角点距离
        thresholds: list of int 距离阈值列表

    Returns:
        metrics: dict 包含各种指标的字典
    """
    metrics = {}

    # 距离统计
    metrics['mean_distance'] = np.mean(distances)
    metrics['median_distance'] = np.median(distances)
    metrics['std_distance'] = np.std(distances)
    metrics['min_distance'] = np.min(distances)
    metrics['max_distance'] = np.max(distances)

    # 每个角点的平均距离
    corner_names = ['top_left', 'top_right', 'bottom_right', 'bottom_left']
    for i in range(4):
        metrics[f'corner_{i}_mean_distance'] = np.mean(distances[:, i])
        metrics[f'{corner_names[i]}_mean_distance'] = np.mean(distances[:, i])

    # 不同阈值下的准确率
    for threshold in thresholds:
        accuracy = corner_accuracy(distances, threshold)
        metrics[f'accuracy@{threshold}px'] = accuracy

    return metrics


def print_metrics(metrics, title="Evaluation Metrics"):
    """打印评估指标

    Args:
        metrics: dict 指标字典
        title: str 标题
    """
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    # 距离指标
    print(f"\nDistance Metrics:")
    print(f"  Mean Distance:   {metrics['mean_distance']:.2f} px")
    print(f"  Median Distance: {metrics['median_distance']:.2f} px")
    print(f"  Std Distance:    {metrics['std_distance']:.2f} px")
    print(f"  Min Distance:    {metrics['min_distance']:.2f} px")
    print(f"  Max Distance:    {metrics['max_distance']:.2f} px")

    # 每个角点的平均距离
    print(f"\nPer-Corner Mean Distance:")
    corner_names = ['Top-Left', 'Top-Right', 'Bottom-Right', 'Bottom-Left']
    for i in range(4):
        print(f"  {corner_names[i]:12s}: {metrics[f'corner_{i}_mean_distance']:.2f} px")

    # 准确率
    print(f"\nAccuracy at Different Thresholds:")
    for key in sorted(metrics.keys()):
        if key.startswith('accuracy@'):
            threshold = key.split('@')[1]
            print(f"  {threshold:>5s}: {metrics[key]:6.2f}%")

    print("=" * 70)
