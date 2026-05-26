"""
训练脚本 - Corner Detector

基于 FastViT + BiFPN + Heatmap Head 的文档角点检测模型训练
支持配置文件和命令行参数
"""

import argparse
import os
import time
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from models import CornerDetector
from data_processing import CornerDataset, apply_imagenet_normalization
from losses import AWingLoss, EdgeLoss
from utils import get_train_config


def setup_logger(output_dir):
    """设置日志"""
    log_file = os.path.join(output_dir, f'train_{time.strftime("%Y%m%d_%H%M%S")}.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Corner Detector')

    # 配置文件
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    # 数据参数（可选，覆盖配置文件）
    parser.add_argument('--train-images', type=str, default=None,
                        help='训练图片目录')
    parser.add_argument('--train-labels', type=str, default=None,
                        help='训练标注目录')
    parser.add_argument('--val-images', type=str, default=None,
                        help='验证图片目录')
    parser.add_argument('--val-labels', type=str, default=None,
                        help='验证标注目录')

    # 模型参数（可选，覆盖配置文件）
    parser.add_argument('--backbone', type=str, default=None, choices=['sa12', 'sa24', 't8'],
                        help='骨干网络: sa12, sa24 或 t8')
    parser.add_argument('--pretrained', type=str, default=None,
                        help='FastViT 预训练模型路径')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的检查点路径')
    parser.add_argument('--freeze-backbone', action='store_true',
                        help='冻结 backbone')
    parser.add_argument('--heatmap-size', type=int, default=None,
                        help='热力图输出尺寸 (默认64, 推荐128以提升精度)')

    # 训练参数（可选，覆盖配置文件）
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率')
    parser.add_argument('--weight-decay', type=float, default=None,
                        help='权重衰减')
    parser.add_argument('--warmup-epochs', type=int, default=None,
                        help='学习率预热轮数')

    # 损失权重（可选，覆盖配置文件）
    parser.add_argument('--corner-weight', type=float, default=None,
                        help='角点损失权重')
    parser.add_argument('--edge-weight', type=float, default=None,
                        help='边缘损失权重')

    # 其他参数（可选，覆盖配置文件）
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='数据加载线程数')
    parser.add_argument('--print-freq', type=int, default=None,
                        help='打印频率')
    parser.add_argument('--save-freq', type=int, default=None,
                        help='保存频率（每N个epoch）')
    parser.add_argument('--amp', action='store_true',
                        help='使用混合精度训练')
    parser.add_argument('--early-stopping', type=int, default=None,
                        help='早停patience（默认10个epoch无改善则停止，设为0禁用早停）')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)')

    return parser.parse_args()


def build_dataloader(cfg):
    """构建数据加载器"""
    # 训练集
    train_dataset = CornerDataset(
        image_dir=cfg.train.data.train_images,
        label_dir=cfg.train.data.train_labels,
        img_size=cfg.train.data.input_size,
        heatmap_size=cfg.train.model.heatmap_size,
        sigma_corner=cfg.train.data.corner_sigma,
        sigma_edge=cfg.train.data.edge_sigma,
        is_training=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.train.hyperparameters.batch_size,
        shuffle=True,
        num_workers=cfg.train.data.num_workers,
        pin_memory=True,
        drop_last=True
    )

    # 验证集
    val_dataset = CornerDataset(
        image_dir=cfg.train.data.val_images,
        label_dir=cfg.train.data.val_labels,
        img_size=cfg.train.data.input_size,
        heatmap_size=cfg.train.model.heatmap_size,
        sigma_corner=cfg.train.data.corner_sigma,
        sigma_edge=cfg.train.data.edge_sigma,
        is_training=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.train.hyperparameters.batch_size,
        shuffle=False,
        num_workers=cfg.train.data.num_workers,
        pin_memory=True
    )

    return train_loader, val_loader


def build_model(cfg, device):
    """构建模型"""
    # 根据配置文件中的 backbone 参数选择预训练权重
    pretrained_path = cfg.train.model.pretrained if not cfg.train.model.resume else None

    model = CornerDetector(
        backbone=cfg.train.model.backbone,
        pretrained_path=pretrained_path,
        freeze_backbone=cfg.train.model.freeze_backbone,
        bifpn_channels=cfg.train.model.bifpn_channels,
        bifpn_layers=cfg.train.model.bifpn_layers,
        num_corners=cfg.train.model.num_corners,
        predict_edge=cfg.train.model.predict_edge,
        heatmap_size=cfg.train.model.heatmap_size,
    )

    model = model.to(device)
    return model


def build_optimizer(model, cfg):
    """构建优化器"""
    # 分组参数：backbone 使用较小学习率
    backbone_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    param_groups = [
        {'params': backbone_params, 'lr': cfg.train.hyperparameters.lr * cfg.train.hyperparameters.backbone_lr_ratio},
        {'params': other_params, 'lr': cfg.train.hyperparameters.lr}
    ]

    optimizer = optim.AdamW(param_groups, weight_decay=cfg.train.hyperparameters.weight_decay)
    return optimizer


def build_scheduler(optimizer, cfg, steps_per_epoch):
    """构建学习率调度器"""
    warmup_steps = cfg.train.hyperparameters.warmup_epochs * steps_per_epoch
    total_steps = cfg.train.hyperparameters.epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            # 线性预热
            return step / warmup_steps
        else:
            # 余弦退火
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler


def train_epoch(model, train_loader, criterion_corner, criterion_edge,
                optimizer, scheduler, scaler, device, epoch, cfg, logger):
    """训练一个epoch"""
    model.train()

    total_loss = 0
    corner_loss_sum = 0
    edge_loss_sum = 0

    start_time = time.time()

    for batch_idx, batch in enumerate(train_loader):
        images, corner_heatmap, edge_heatmap = batch
        images = images.to(device)
        corner_heatmap = corner_heatmap.to(device)
        edge_heatmap = edge_heatmap.to(device)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        images = (images - mean) / std

        optimizer.zero_grad()

        # 混合精度训练
        if cfg.train.strategy.amp:
            with autocast():
                pred_corner, pred_edge = model(images)
                loss_corner = criterion_corner(pred_corner, corner_heatmap)
                loss_edge = criterion_edge(pred_edge, edge_heatmap)
                loss = cfg.train.loss.corner_weight * loss_corner + cfg.train.loss.edge_weight * loss_edge

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_corner, pred_edge = model(images)
            loss_corner = criterion_corner(pred_corner, corner_heatmap)
            loss_edge = criterion_edge(pred_edge, edge_heatmap)
            loss = cfg.train.loss.corner_weight * loss_corner + cfg.train.loss.edge_weight * loss_edge

            loss.backward()
            optimizer.step()

        scheduler.step()

        # 统计
        total_loss += loss.item()
        corner_loss_sum += loss_corner.item()
        edge_loss_sum += loss_edge.item()

        # 打印
        if (batch_idx + 1) % cfg.train.strategy.print_freq == 0:
            avg_loss = total_loss / (batch_idx + 1)
            avg_corner = corner_loss_sum / (batch_idx + 1)
            avg_edge = edge_loss_sum / (batch_idx + 1)
            lr = optimizer.param_groups[0]['lr']

            logger.info(
                f'Epoch [{epoch}/{cfg.train.hyperparameters.epochs}] '
                f'Batch [{batch_idx + 1}/{len(train_loader)}] '
                f'Loss: {avg_loss:.4f} (Corner: {avg_corner:.4f}, Edge: {avg_edge:.4f}) '
                f'LR: {lr:.6f}'
            )

    epoch_time = time.time() - start_time
    avg_loss = total_loss / len(train_loader)

    logger.info(
        f'Epoch [{epoch}/{cfg.train.hyperparameters.epochs}] Training completed in {epoch_time:.2f}s, '
        f'Avg Loss: {avg_loss:.4f}'
    )

    return avg_loss


@torch.no_grad()
def validate(model, val_loader, criterion_corner, criterion_edge, device, cfg, logger):
    """验证"""
    model.eval()

    total_loss = 0
    corner_loss_sum = 0
    edge_loss_sum = 0

    for batch in val_loader:
        images, corner_heatmap, edge_heatmap = batch
        images = images.to(device)
        corner_heatmap = corner_heatmap.to(device)
        edge_heatmap = edge_heatmap.to(device)

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        images = (images - mean) / std

        pred_corner, pred_edge = model(images)

        loss_corner = criterion_corner(pred_corner, corner_heatmap)
        loss_edge = criterion_edge(pred_edge, edge_heatmap)
        loss = cfg.train.loss.corner_weight * loss_corner + cfg.train.loss.edge_weight * loss_edge

        total_loss += loss.item()
        corner_loss_sum += loss_corner.item()
        edge_loss_sum += loss_edge.item()

    avg_loss = total_loss / len(val_loader)
    avg_corner = corner_loss_sum / len(val_loader)
    avg_edge = edge_loss_sum / len(val_loader)

    logger.info(
        f'Validation - Loss: {avg_loss:.4f} '
        f'(Corner: {avg_corner:.4f}, Edge: {avg_edge:.4f})'
    )

    return avg_loss


def save_checkpoint(model, optimizer, scheduler, epoch, loss, output_dir, is_best=False):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }

    # 保存最新
    latest_path = os.path.join(output_dir, 'latest.pth')
    torch.save(checkpoint, latest_path)

    # 保存最佳
    if is_best:
        best_path = os.path.join(output_dir, 'best.pth')
        torch.save(checkpoint, best_path)


def main():
    args = parse_args()

    # 加载配置文件并与命令行参数合并
    cfg = get_train_config(args.config, args)

    # 创建输出目录
    os.makedirs(cfg.train.output.dir, exist_ok=True)

    # 设置日志
    logger = setup_logger(cfg.train.output.dir)
    logger.info(f'Configuration loaded from: {args.config}')
    logger.info(f'Backbone: {cfg.train.model.backbone}')
    logger.info(f'Heatmap size: {cfg.train.model.heatmap_size}')

    # 设备
    device = torch.device(cfg.train.device if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    # 数据加载器
    logger.info('Building dataloaders...')
    train_loader, val_loader = build_dataloader(cfg)
    logger.info(f'Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}')

    # 模型
    logger.info('Building model...')
    model = build_model(cfg, device)
    logger.info(f'Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

    # 优化器和调度器
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))

    # 损失函数
    awing_params = cfg.train.loss.awing
    criterion_corner = AWingLoss(
        omega=awing_params.omega,
        theta=awing_params.theta,
        epsilon=awing_params.epsilon,
        alpha=awing_params.alpha,
        foreground_weight=awing_params.foreground_weight
    )
    criterion_edge = EdgeLoss()

    # 混合精度
    scaler = GradScaler() if cfg.train.strategy.amp else None

    # 恢复训练
    start_epoch = 1
    best_loss = float('inf')
    patience_counter = 0

    if cfg.train.model.resume:
        logger.info(f'Resuming from {cfg.train.model.resume}')
        checkpoint = torch.load(cfg.train.model.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['loss']

    # 训练循环
    logger.info('Starting training...')
    if cfg.train.strategy.early_stopping > 0:
        logger.info(f'Early stopping enabled with patience={cfg.train.strategy.early_stopping}')

    for epoch in range(start_epoch, cfg.train.hyperparameters.epochs + 1):
        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion_corner, criterion_edge,
            optimizer, scheduler, scaler, device, epoch, cfg, logger
        )

        # 验证
        val_loss = validate(
            model, val_loader, criterion_corner, criterion_edge,
            device, cfg, logger
        )

        # 保存检查点
        is_best = val_loss < best_loss
        if is_best:
            best_loss = val_loss
            patience_counter = 0
            logger.info(f'New best model! Val Loss: {val_loss:.4f}')
        else:
            patience_counter += 1
            logger.info(f'No improvement for {patience_counter} epoch(s)')

        # 保存检查点
        if cfg.train.output.save_latest:
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, cfg.train.output.dir, is_best=False)
        if is_best and cfg.train.output.save_best:
            save_checkpoint(model, optimizer, scheduler, epoch, val_loss, cfg.train.output.dir, is_best=True)

        # 早停检查
        if cfg.train.strategy.early_stopping > 0 and patience_counter >= cfg.train.strategy.early_stopping:
            logger.info(f'Early stopping triggered after {patience_counter} epochs without improvement')
            logger.info(f'Best validation loss: {best_loss:.4f}')
            break

    logger.info('Training completed!')
    logger.info(f'Best validation loss: {best_loss:.4f}')


if __name__ == '__main__':
    main()
