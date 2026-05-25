"""数据增强模块。

提供几何变换和颜色变换，同时保持角点坐标的一致性。
"""

import random
import cv2
import numpy as np


class GeometricTransform:
    """几何变换基类，需要同步变换图片和角点坐标。"""

    def __call__(self, image, corners):
        """应用变换。

        Args:
            image: numpy数组 (H, W, 3)
            corners: 4个角点坐标 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]

        Returns:
            transformed_image, transformed_corners
        """
        raise NotImplementedError


class RandomRotation(GeometricTransform):
    """随机旋转。"""

    def __init__(self, degrees=15):
        """
        Args:
            degrees: 旋转角度范围 [-degrees, +degrees]
        """
        self.degrees = degrees

    def __call__(self, image, corners):
        if random.random() > 0.5:
            return image, corners

        angle = random.uniform(-self.degrees, self.degrees)
        h, w = image.shape[:2]
        center = (w / 2, h / 2)

        # 计算旋转矩阵
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        # 旋转图片
        rotated_image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)

        # 旋转角点
        corners_array = np.array(corners, dtype=np.float32).reshape(-1, 1, 2)
        rotated_corners = cv2.transform(corners_array, M).reshape(-1, 2)
        rotated_corners = [(x, y) for x, y in rotated_corners]

        return rotated_image, rotated_corners


class RandomScale(GeometricTransform):
    """随机缩放（保持图片尺寸，通过裁剪/填充实现）。"""

    def __init__(self, scale_range=(0.8, 1.2)):
        """
        Args:
            scale_range: 缩放比例范围 (min_scale, max_scale)
        """
        self.scale_range = scale_range

    def __call__(self, image, corners):
        if random.random() > 0.5:
            return image, corners

        scale = random.uniform(*self.scale_range)
        h, w = image.shape[:2]

        # 计算新尺寸
        new_w = int(w * scale)
        new_h = int(h * scale)

        # 缩放图片
        scaled_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 缩放角点
        scaled_corners = [(x * scale, y * scale) for x, y in corners]

        # 裁剪或填充到原始尺寸
        if scale > 1.0:
            # 缩放后更大，需要裁剪
            start_x = (new_w - w) // 2
            start_y = (new_h - h) // 2
            result_image = scaled_image[start_y:start_y + h, start_x:start_x + w]
            result_corners = [(x - start_x, y - start_y) for x, y in scaled_corners]
        else:
            # 缩放后更小，需要填充
            result_image = np.zeros((h, w, 3), dtype=image.dtype)
            start_x = (w - new_w) // 2
            start_y = (h - new_h) // 2
            result_image[start_y:start_y + new_h, start_x:start_x + new_w] = scaled_image
            result_corners = [(x + start_x, y + start_y) for x, y in scaled_corners]

        return result_image, result_corners


class RandomHorizontalFlip(GeometricTransform):
    """随机水平翻转。"""

    def __init__(self, p=0.5):
        """
        Args:
            p: 翻转概率
        """
        self.p = p

    def __call__(self, image, corners):
        if random.random() > self.p:
            return image, corners

        h, w = image.shape[:2]

        # 水平翻转图片
        flipped_image = cv2.flip(image, 1)

        # 翻转角点（x坐标镜像）
        flipped_corners = [(w - 1 - x, y) for x, y in corners]

        return flipped_image, flipped_corners


class ColorJitter:
    """颜色抖动（不影响角点坐标）。"""

    def __init__(self, brightness=0.2, contrast=0.2, saturation=0.2):
        """
        Args:
            brightness: 亮度变化范围 [1-brightness, 1+brightness]
            contrast: 对比度变化范围 [1-contrast, 1+contrast]
            saturation: 饱和度变化范围 [1-saturation, 1+saturation]
        """
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, image, corners):
        if random.random() > 0.5:
            return image, corners

        # 转换到float32
        img = image.astype(np.float32)

        # 亮度调整
        if self.brightness > 0:
            brightness_factor = random.uniform(1 - self.brightness, 1 + self.brightness)
            img = img * brightness_factor

        # 对比度调整
        if self.contrast > 0:
            contrast_factor = random.uniform(1 - self.contrast, 1 + self.contrast)
            mean = img.mean()
            img = (img - mean) * contrast_factor + mean

        # 饱和度调整（转换到HSV空间）
        if self.saturation > 0:
            saturation_factor = random.uniform(1 - self.saturation, 1 + self.saturation)
            img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 1] = hsv[:, :, 1] * saturation_factor
            hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

        # 裁剪到有效范围
        img = np.clip(img, 0, 255).astype(np.uint8)

        return img, corners


class Compose:
    """组合多个变换。"""

    def __init__(self, transforms):
        """
        Args:
            transforms: 变换列表
        """
        self.transforms = transforms

    def __call__(self, image, corners):
        for t in self.transforms:
            image, corners = t(image, corners)
        return image, corners


def get_train_transforms():
    """获取训练时的数据增强。

    注意：移除了RandomScale，因为试卷拍摄场景固定，
    试卷占比变化小，真实数据已包含自然的尺度变化。
    """
    return Compose([
        RandomRotation(degrees=10),
        RandomHorizontalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    ])


def get_val_transforms():
    """获取验证时的变换（无增强）。"""
    return Compose([])
