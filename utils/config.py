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
    更新嵌套配置字典 - 使用智能路径推断

    根据参数名和当前section自动推断配置路径
    例如:
      - train section: --batch-size -> train.hyperparameters.batch_size
      - inference section: --output -> inference.io.output
    """
    # 定义每个section的参数路径映射规则
    section_rules = {
        'train': {
            # 数据参数
            'train_images': 'data.train_images',
            'train_labels': 'data.train_labels',
            'val_images': 'data.val_images',
            'val_labels': 'data.val_labels',
            'num_workers': 'data.num_workers',
            # 模型参数
            'pretrained': 'model.pretrained',
            'resume': 'model.resume',
            'freeze_backbone': 'model.freeze_backbone',
            'backbone': 'model.backbone',
            'heatmap_size': 'model.heatmap_size',
            # 超参数
            'epochs': 'hyperparameters.epochs',
            'batch_size': 'hyperparameters.batch_size',
            'lr': 'hyperparameters.lr',
            'weight_decay': 'hyperparameters.weight_decay',
            'warmup_epochs': 'hyperparameters.warmup_epochs',
            # 损失权重
            'corner_weight': 'loss.corner_weight',
            'edge_weight': 'loss.edge_weight',
            # 训练策略
            'amp': 'strategy.amp',
            'early_stopping': 'strategy.early_stopping',
            'save_freq': 'strategy.save_freq',
            'print_freq': 'strategy.print_freq',
            # 输出
            'output': 'output.dir',
            'device': 'device',
        },
        'inference': {
            # IO参数
            'image': 'io.image',
            'output': 'io.output',
            'visualize': 'io.visualize',
            # 模型参数
            'model': 'model.path',
            'backbone': 'model.backbone',
            'heatmap_size': 'model.heatmap_size',
            'device': 'device',
        },
        'evaluate': {
            # 数据参数
            'val_images': 'data.val_images',
            'val_labels': 'data.val_labels',
            'batch_size': 'data.batch_size',
            'num_workers': 'data.num_workers',
            # 模型参数
            'model': 'model.path',
            'backbone': 'model.backbone',
            'heatmap_size': 'model.heatmap_size',
            'device': 'device',
        },
        'export': {
            # IO参数
            'model': 'io.model',
            'output': 'io.output',
            # 模型参数
            'backbone': 'model.backbone',
            'heatmap_size': 'model.heatmap_size',
            # 导出设置
            'opset': 'settings.opset',
            'simplify': 'settings.simplify',
            'verify': 'settings.verify',
            'device': 'device',
        }
    }

    # 获取当前section的映射规则
    if section not in section_rules:
        return

    rules = section_rules[section]

    # 查找映射路径
    if key in rules:
        nested_path = rules[key]
        _set_nested_value(config_dict[section], nested_path, value)
    else:
        # 未映射的参数，尝试直接设置到 section 根级别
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
