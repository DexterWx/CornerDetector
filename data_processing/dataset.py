"""角点检测数据集。

加载图片和标注，生成训练样本（图片 + 角点热力图 + 边缘热力图）。

数据处理流程：
1. 使用 preprocessing.preprocess_image_pil 进行核心预处理（与推理脚本共享）
2. 数据增强使用 cv2（几何变换更方便，对训练影响可忽略）
"""

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .heatmap_generator import generate_corner_heatmap, generate_edge_heatmap
from .preprocessing import preprocess_image_pil
from .transforms import get_train_transforms, get_val_transforms


class CornerDataset(Dataset):
    """角点检测数据集。

    数据格式：
    - 图片：image_dir/xxx.jpg
    - 标注：label_dir/xxx.txt，每行格式为 x1,y1,x2,y2,x3,y3,x4,y4
    """

    def __init__(
        self,
        image_dir,
        label_dir,
        img_size=256,
        heatmap_size=64,
        sigma_corner=2.0,
        sigma_edge=1.0,
        is_training=True,
        transform=None,
    ):
        """
        Args:
            image_dir: 图片目录路径
            label_dir: 标注目录路径
            img_size: 输入图片尺寸（resize后）
            heatmap_size: 热力图尺寸
            sigma_corner: 角点热力图的高斯核标准差
            sigma_edge: 边缘热力图的高斯核标准差
            is_training: 是否为训练模式（影响数据增强）
            transform: 自定义变换（如果为None，使用默认变换）
        """
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.img_size = img_size
        self.heatmap_size = heatmap_size
        self.sigma_corner = sigma_corner
        self.sigma_edge = sigma_edge
        self.is_training = is_training

        # 设置数据增强
        if transform is None:
            self.transform = get_train_transforms() if is_training else get_val_transforms()
        else:
            self.transform = transform

        # 扫描所有图片
        self.samples = self._load_samples()

        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {image_dir}")

        print(f"Loaded {len(self.samples)} samples from {image_dir}")

    def _load_samples(self):
        """扫描图片和标注文件。"""
        samples = []

        # 支持的图片格式
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp']

        for img_path in self.image_dir.iterdir():
            if img_path.suffix.lower() not in image_exts:
                continue

            # 查找对应的标注文件
            label_path = self.label_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                print(f"Warning: Label not found for {img_path.name}, skipping")
                continue

            samples.append({
                'image_path': str(img_path),
                'label_path': str(label_path),
            })

        return samples

    def _load_corners(self, label_path):
        """加载角点标注。

        Args:
            label_path: 标注文件路径

        Returns:
            corners: [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
        """
        with open(label_path, 'r', encoding='utf-8') as f:
            line = f.readline().strip()

        # 解析坐标：x1,y1,x2,y2,x3,y3,x4,y4
        coords = [float(v) for v in line.split(',')]
        if len(coords) != 8:
            raise ValueError(f"Invalid label format in {label_path}: expected 8 values, got {len(coords)}")

        corners = [(coords[i], coords[i + 1]) for i in range(0, 8, 2)]
        return corners

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """获取一个样本。

        Returns:
            image: (3, img_size, img_size) 的tensor，范围[0, 1]，未做normalization
            corner_heatmap: (4, heatmap_size, heatmap_size) 的tensor
            edge_heatmap: (1, heatmap_size, heatmap_size) 的tensor
        """
        sample = self.samples[idx]

        # ===== 使用共享的预处理逻辑（与推理脚本一致）=====
        image_np, scale, offset = preprocess_image_pil(sample['image_path'], self.img_size)
        # image_np: (H, W, 3) numpy array, 范围 [0, 255], uint8
        # scale: 缩放比例
        # offset: (offset_x, offset_y) padding 偏移量

        # 加载角点
        corners = self._load_corners(sample['label_path'])

        # 调整角点坐标（加上 padding 偏移，然后缩放）
        offset_x, offset_y = offset
        corners_padded = [(x + offset_x, y + offset_y) for x, y in corners]
        corners_resized = [(x * scale, y * scale) for x, y in corners_padded]

        # ===== 以下是训练特有的处理 =====
        # 应用数据增强（几何变换 + 颜色变换）
        # 注意：transforms 需要 numpy array (H, W, 3)
        image_aug, corners_aug = self.transform(image_np, corners_resized)

        # 裁剪角点坐标到有效范围
        corners_clipped = [
            (np.clip(x, 0, self.img_size - 1), np.clip(y, 0, self.img_size - 1))
            for x, y in corners_aug
        ]

        # 生成热力图
        corner_heatmap = generate_corner_heatmap(
            corners_clipped,
            img_size=(self.img_size, self.img_size),
            heatmap_size=(self.heatmap_size, self.heatmap_size),
            sigma=self.sigma_corner
        )

        edge_heatmap = generate_edge_heatmap(
            corners_clipped,
            img_size=(self.img_size, self.img_size),
            heatmap_size=(self.heatmap_size, self.heatmap_size),
            sigma=self.sigma_edge
        )

        # 转换为tensor
        # 图片：(H, W, 3) -> (3, H, W)，归一化到[0, 1]
        image_tensor = torch.from_numpy(image_aug).permute(2, 0, 1).float() / 255.0

        # 热力图已经是(C, H, W)格式
        corner_heatmap_tensor = torch.from_numpy(corner_heatmap).float()
        edge_heatmap_tensor = torch.from_numpy(edge_heatmap).float()

        return image_tensor, corner_heatmap_tensor, edge_heatmap_tensor


def get_dataloader(
    image_dir,
    label_dir,
    batch_size=16,
    img_size=256,
    heatmap_size=64,
    is_training=True,
    num_workers=4,
    shuffle=None,
):
    """创建DataLoader的便捷函数。

    Args:
        image_dir: 图片目录
        label_dir: 标注目录
        batch_size: 批量大小
        img_size: 输入图片尺寸
        heatmap_size: 热力图尺寸
        is_training: 是否为训练模式
        num_workers: 数据加载线程数
        shuffle: 是否打乱数据（None时根据is_training自动设置）

    Returns:
        DataLoader
    """
    dataset = CornerDataset(
        image_dir=image_dir,
        label_dir=label_dir,
        img_size=img_size,
        heatmap_size=heatmap_size,
        is_training=is_training,
    )

    if shuffle is None:
        shuffle = is_training

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_training,
    )

    return dataloader


if __name__ == "__main__":
    import argparse
    import sys
    from tqdm import tqdm
    from PIL import Image

    parser = argparse.ArgumentParser(description="Test CornerDataset")
    parser.add_argument("image_dir", help="Image directory path")
    parser.add_argument("label_dir", help="Label directory path")
    parser.add_argument("--num-samples", type=int, default=5, help="Number of samples to test (default: 5)")
    parser.add_argument("--output-dir", default="render_dataset", help="Output directory for test results (default: render_dataset)")
    parser.add_argument("--img-size", type=int, default=256, help="Image size (default: 256)")
    parser.add_argument("--heatmap-size", type=int, default=64, help="Heatmap size (default: 64)")
    parser.add_argument("--no-augmentation", action="store_true", help="Disable data augmentation for testing")

    args = parser.parse_args()

    print(f"Testing CornerDataset:")
    print(f"  Image dir: {args.image_dir}")
    print(f"  Label dir: {args.label_dir}")
    print(f"  Num samples: {args.num_samples}")
    print(f"  Output dir: {args.output_dir}")

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建数据集
    dataset = CornerDataset(
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        img_size=args.img_size,
        heatmap_size=args.heatmap_size,
        is_training=not args.no_augmentation,  # 根据参数决定是否启用数据增强
    )

    print(f"\nDataset size: {len(dataset)}")

    if len(dataset) == 0:
        print("Error: No samples found!")
        sys.exit(1)

    # 测试指定数量的样本
    num_test = min(args.num_samples, len(dataset))
    print(f"\nTesting {num_test} samples...")

    for i in tqdm(range(num_test), desc="Processing"):
        try:
            image, corner_heatmap, edge_heatmap = dataset[i]

            # 保存结果
            sample_name = Path(dataset.samples[i]['image_path']).stem

            # 保存图片 (转回uint8)
            img_np = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            img_pil.save(str(output_dir / f"{sample_name}_image.jpg"))

            # 保存角点热力图（叠加显示）
            corner_heatmap_vis = corner_heatmap.sum(dim=0).numpy()  # 合并4个通道
            corner_heatmap_vis = (corner_heatmap_vis * 255).astype(np.uint8)
            corner_heatmap_pil = Image.fromarray(corner_heatmap_vis, mode='L')
            corner_heatmap_pil.save(str(output_dir / f"{sample_name}_corner_heatmap.jpg"))

            # 保存边缘热力图
            edge_heatmap_vis = (edge_heatmap[0].numpy() * 255).astype(np.uint8)
            edge_heatmap_pil = Image.fromarray(edge_heatmap_vis, mode='L')
            edge_heatmap_pil.save(str(output_dir / f"{sample_name}_edge_heatmap.jpg"))

            # 保存叠加图（图片+热力图）
            # 将热力图转换为RGB并叠加
            corner_heatmap_rgb = np.stack([corner_heatmap_vis] * 3, axis=-1)
            overlay = (img_np * 0.6 + corner_heatmap_rgb * 0.4).astype(np.uint8)
            overlay_pil = Image.fromarray(overlay)
            overlay_pil.save(str(output_dir / f"{sample_name}_overlay.jpg"))

        except Exception as e:
            print(f"\nError processing sample {i}: {e}")
            continue

    print(f"\n✅ Test completed! Results saved to: {args.output_dir}")
    print(f"\nOutput files for each sample:")
    print(f"  - <name>_image.jpg          : Preprocessed input image")
    print(f"  - <name>_corner_heatmap.jpg : Corner heatmap visualization")
    print(f"  - <name>_edge_heatmap.jpg   : Edge heatmap visualization")
    print(f"  - <name>_overlay.jpg        : Image + corner heatmap overlay")
