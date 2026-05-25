"""
配置文件加载工具

支持从 YAML 文件加载配置，并与命令行参数合并
"""

import yaml
import argparse
from pathlib import Path
from typing import Dict, Any, Optional


class Config:
    """配置类，支持字典式和属性式访问"""

    def __init__(self, config_dict: Dict[str, Any]):
        self._config = config_dict

        # 递归转换嵌套字典为 Config 对象
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __getitem__(self, key):
        """支持字典式访问: config['key']"""
        return self._config[key]

    def __setitem__(self, key, value):
        """支持字典式设置: config['key'] = value"""
        self._config[key] = value
        setattr(self, key, value)

    def get(self, key, default=None):
        """安全获取配置项"""
        return self._config.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {}
        for key, value in self._config.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def __repr__(self):
        return f"Config({self._config})"


def load_config(config_path: str = "config.yaml") -> Config:
    """
    从 YAML 文件加载配置

    Args:
        config_path: 配置文件路径

    Returns:
        Config 对象
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    return Config(config_dict)


def merge_config_with_args(config: Config, args: argparse.Namespace, section: str) -> Config:
    """
    将命令行参数合并到配置中（命令行参数优先级更高）

    Args:
        config: 配置对象
        args: 命令行参数
        section: 配置节名称 ('train', 'inference', 'evaluate', 'export')

    Returns:
        合并后的配置对象
    """
    # 获取对应节的配置
    section_config = getattr(config, section, Config({}))

    # 创建合并后的配置字典（只包含当前section）
    merged = {
        section: section_config.to_dict()
    }

    # 将命令行参数覆盖到配置中
    args_dict = vars(args)
    for key, value in args_dict.items():
        # 跳过 None 值（表示未在命令行中指定）
        if value is None:
            continue

        # 跳过 config 参数本身
        if key == 'config':
            continue

        # 尝试更新配置
        _update_nested_config(merged, key, value, section)

    return Config(merged)


def _update_nested_config(config_dict: Dict, key: str, value: Any, section: str):
    """
    更新嵌套配置字典

    将命令行参数映射到配置结构中的正确位置
    例如: --batch-size -> train.hyperparameters.batch_size
    """
    # 参数映射表：命令行参数名 -> (section, nested_path)
    param_mapping = {
        # 训练参数
        'train_images': ('train', 'data.train_images'),
        'train_labels': ('train', 'data.train_labels'),
        'val_images': ('train', 'data.val_images'),
        'val_labels': ('train', 'data.val_labels'),
        'num_workers': ('train', 'data.num_workers'),
        'pretrained': ('train', 'model.pretrained'),
        'resume': ('train', 'model.resume'),
        'freeze_backbone': ('train', 'model.freeze_backbone'),
        'backbone': ('train', 'model.backbone'),
        'heatmap_size': ('train', 'model.heatmap_size'),
        'epochs': ('train', 'hyperparameters.epochs'),
        'batch_size': ('train', 'hyperparameters.batch_size'),
        'lr': ('train', 'hyperparameters.lr'),
        'weight_decay': ('train', 'hyperparameters.weight_decay'),
        'warmup_epochs': ('train', 'hyperparameters.warmup_epochs'),
        'corner_weight': ('train', 'loss.corner_weight'),
        'edge_weight': ('train', 'loss.edge_weight'),
        'amp': ('train', 'strategy.amp'),
        'early_stopping': ('train', 'strategy.early_stopping'),
        'save_freq': ('train', 'strategy.save_freq'),
        'print_freq': ('train', 'strategy.print_freq'),
        'output': ('train', 'output.dir'),
        'device': ('train', 'device'),

        # 推理参数
        'image': ('inference', 'io.image'),
        'model': ('inference', 'model.path'),
        'output': ('inference', 'io.output'),
        'visualize': ('inference', 'io.visualize'),
        'backbone': ('inference', 'model.backbone'),
        'heatmap_size': ('inference', 'model.heatmap_size'),
        'device': ('inference', 'device'),

        # 评估参数
        'val_images': ('evaluate', 'data.val_images'),
        'val_labels': ('evaluate', 'data.val_labels'),
        'batch_size': ('evaluate', 'data.batch_size'),
        'num_workers': ('evaluate', 'data.num_workers'),
        'model': ('evaluate', 'model.path'),
        'backbone': ('evaluate', 'model.backbone'),
        'heatmap_size': ('evaluate', 'model.heatmap_size'),
        'device': ('evaluate', 'device'),

        # 导出参数
        'model': ('export', 'io.model'),
        'output': ('export', 'io.output'),
        'opset': ('export', 'settings.opset'),
        'simplify': ('export', 'settings.simplify'),
        'verify': ('export', 'settings.verify'),
        'backbone': ('export', 'model.backbone'),
        'heatmap_size': ('export', 'model.heatmap_size'),
        'device': ('export', 'device'),
    }

    # 查找映射
    if key in param_mapping:
        target_section, nested_path = param_mapping[key]

        # 只更新当前 section 的参数
        if target_section == section:
            _set_nested_value(config_dict[target_section], nested_path, value)
    else:
        # 未映射的参数，尝试直接设置到 section 根级别
        if section in config_dict:
            config_dict[section][key] = value


def _set_nested_value(config_dict: Dict, path: str, value: Any):
    """
    设置嵌套字典的值

    例如: path="data.train_images" -> config_dict['data']['train_images'] = value
    """
    keys = path.split('.')
    current = config_dict

    # 遍历到倒数第二层
    for key in keys[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]

    # 设置最后一层的值
    current[keys[-1]] = value


def get_train_config(config_path: str = "config.yaml", args: Optional[argparse.Namespace] = None) -> Config:
    """
    获取训练配置

    Args:
        config_path: 配置文件路径
        args: 命令行参数（可选）

    Returns:
        训练配置对象
    """
    config = load_config(config_path)

    if args is not None:
        config = merge_config_with_args(config, args, 'train')

    return config


def get_inference_config(config_path: str = "config.yaml", args: Optional[argparse.Namespace] = None) -> Config:
    """
    获取推理配置

    Args:
        config_path: 配置文件路径
        args: 命令行参数（可选）

    Returns:
        推理配置对象
    """
    config = load_config(config_path)

    if args is not None:
        config = merge_config_with_args(config, args, 'inference')

    return config


def get_evaluate_config(config_path: str = "config.yaml", args: Optional[argparse.Namespace] = None) -> Config:
    """
    获取评估配置

    Args:
        config_path: 配置文件路径
        args: 命令行参数（可选）

    Returns:
        评估配置对象
    """
    config = load_config(config_path)

    if args is not None:
        config = merge_config_with_args(config, args, 'evaluate')

    return config


def get_export_config(config_path: str = "config.yaml", args: Optional[argparse.Namespace] = None) -> Config:
    """
    获取导出配置

    Args:
        config_path: 配置文件路径
        args: 命令行参数（可选）

    Returns:
        导出配置对象
    """
    config = load_config(config_path)

    if args is not None:
        config = merge_config_with_args(config, args, 'export')

    return config


if __name__ == '__main__':
    # 测试配置加载
    config = load_config('config.yaml')
    print("Common config:")
    print(f"  Backbone: {config.common.model.backbone}")
    print(f"  Device: {config.common.device}")
    print(f"  Heatmap size: {config.common.model.heatmap_size}")

    print("\nTrain config:")
    print(f"  Epochs: {config.train.hyperparameters.epochs}")
    print(f"  Batch size: {config.train.hyperparameters.batch_size}")
    print(f"  Learning rate: {config.train.hyperparameters.lr}")

    print("\nInference config:")
    print(f"  Model path: {config.inference.model.path}")
    print(f"  Output: {config.inference.io.output}")
