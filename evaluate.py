"""
评估脚本 - Corner Detector

在验证集上评估模型性能，计算精度指标
支持配置文件和命令行参数
"""

import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import CornerDetector
from data_processing import CornerDataset
from losses import AWingLoss, EdgeLoss
from utils import extract_corners_from_heatmap, corner_distance_error, calculate_metrics, print_metrics, get_evaluate_config


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate Corner Detector')

    # 配置文件
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    # 数据参数（可选，覆盖配置文件）
    parser.add_argument('--val-images', type=str, default=None,
                        help='验证图片目录')
    parser.add_argument('--val-labels', type=str, default=None,
                        help='验证标注目录')
    parser.add_argument('--model', type=str, default=None,
                        help='模型路径 (.pth)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='数据加载线程数')

    # 模型参数（可选，覆盖配置文件）
    parser.add_argument('--backbone', type=str, default=None, choices=['sa12', 'sa24', 't8'],
                        help='骨干网络: sa12, sa24 或 t8')
    parser.add_argument('--heatmap-size', type=int, default=None,
                        help='热力图输出尺寸 (默认64, 需与训练时一致)')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)')

    return parser.parse_args()


def load_model(model_path, device, cfg):
    """加载模型"""
    print(f"Loading model from {model_path}")

    model = CornerDetector(
        backbone=cfg.evaluate.model.backbone,
        pretrained_path=None,
        freeze_backbone=False,
        bifpn_channels=cfg.evaluate.model.bifpn_channels,
        bifpn_layers=cfg.evaluate.model.bifpn_layers,
        num_corners=cfg.evaluate.model.num_corners,
        predict_edge=cfg.evaluate.model.predict_edge,
        heatmap_size=cfg.evaluate.model.heatmap_size,
    )

    checkpoint = torch.load(model_path, map_location=device)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"  Loss: {checkpoint.get('loss', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model


@torch.no_grad()
def evaluate(model, val_loader, device, cfg):
    """评估模型"""
    model.eval()

    all_distances = []
    total_loss = 0
    corner_loss_sum = 0
    edge_loss_sum = 0

    criterion_corner = AWingLoss()
    criterion_edge = EdgeLoss()

    print("Evaluating...")
    for batch in tqdm(val_loader):
        images, corner_heatmap, edge_heatmap = batch
        images = images.to(device)
        corner_heatmap_gt = corner_heatmap.to(device)
        edge_heatmap_gt = edge_heatmap.to(device)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        images = (images - mean) / std

        # 推理
        pred_corner, pred_edge = model(images)

        # 计算损失
        loss_corner = criterion_corner(pred_corner, corner_heatmap_gt)
        loss_edge = criterion_edge(pred_edge, edge_heatmap_gt)
        loss = loss_corner + 0.5 * loss_edge

        total_loss += loss.item()
        corner_loss_sum += loss_corner.item()
        edge_loss_sum += loss_edge.item()

        # 提取角点坐标
        pred_corner_np = pred_corner.cpu().numpy()
        corner_heatmap_np = corner_heatmap.numpy()

        pred_corners = extract_corners_from_heatmap(pred_corner_np,
                                                     heatmap_threshold=cfg.evaluate.data.heatmap_threshold)
        gt_corners = extract_corners_from_heatmap(corner_heatmap_np,
                                                   heatmap_threshold=cfg.evaluate.data.heatmap_threshold)

        # 计算距离
        distances, _, _ = corner_distance_error(pred_corners, gt_corners)
        all_distances.append(distances)

    # 汇总结果
    all_distances = np.concatenate(all_distances, axis=0)  # (N, 4)

    avg_loss = total_loss / len(val_loader)
    avg_corner_loss = corner_loss_sum / len(val_loader)
    avg_edge_loss = edge_loss_sum / len(val_loader)

    metrics = calculate_metrics(all_distances)

    return avg_loss, avg_corner_loss, avg_edge_loss, metrics


def main():
    args = parse_args()

    # 加载配置文件并与命令行参数合并
    cfg = get_evaluate_config(args.config, args)

    print(f"Configuration loaded from: {args.config}")
    print(f"Backbone: {cfg.evaluate.model.backbone}")
    print(f"Heatmap size: {cfg.evaluate.model.heatmap_size}")

    # 设备
    device = torch.device(cfg.evaluate.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 加载模型
    model = load_model(cfg.evaluate.model.path, device, cfg)

    # 数据加载器
    print("Loading validation dataset...")
    val_dataset = CornerDataset(
        image_dir=cfg.evaluate.data.val_images,
        label_dir=cfg.evaluate.data.val_labels,
        img_size=cfg.evaluate.data.input_size,
        heatmap_size=cfg.evaluate.model.heatmap_size,
        sigma_corner=cfg.evaluate.data.corner_sigma,
        sigma_edge=cfg.evaluate.data.edge_sigma,
        is_training=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.evaluate.data.batch_size,
        shuffle=False,
        num_workers=cfg.evaluate.data.num_workers,
        pin_memory=True
    )

    print(f"Validation samples: {len(val_dataset)}")

    # 评估
    avg_loss, avg_corner_loss, avg_edge_loss, metrics = evaluate(model, val_loader, device, cfg)

    # 打印结果
    print(f"\nLoss:")
    print(f"  Total Loss:  {avg_loss:.4f}")
    print(f"  Corner Loss: {avg_corner_loss:.4f}")
    print(f"  Edge Loss:   {avg_edge_loss:.4f}")

    print_metrics(metrics, title="Evaluation Results")



if __name__ == '__main__':
    main()
