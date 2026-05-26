# 文档角点检测器

基于深度学习的文档图像角点检测系统，用于精确定位照片中文档的四个角点。模型使用 FastViT 作为骨干网络，配合 BiFPN 颈部网络和基于热力图的检测头。

## 特性

- **高精度**：基于热力图的角点检测，具有亚像素级精度
- **快速推理**：采用 FastViT 骨干网络的优化架构
- **多模型支持**：支持 FastViT-SA12（标准）、FastViT-SA24（高精度）和 FastViT-T8（轻量级）
- **配置文件系统**：统一的 YAML 配置文件，简化参数管理
- **ONNX 支持**：导出为 ONNX 格式，可部署到多种平台
- **边缘检测**：同时进行角点和边缘检测，提高准确性
- **全面评估**：多种评估指标，包括距离误差和准确率@阈值

## 模型架构

- **骨干网络**：FastViT-SA12（12.74M 参数）、FastViT-SA24（21.55M 参数）或 FastViT-T8（轻量级）
- **颈部网络**：BiFPN（双向特征金字塔网络）
- **检测头**：热力图预测头
- **输出**：4 通道角点热力图 + 1 通道边缘热力图

## 安装

```bash
# 克隆仓库
git clone https://github.com/yourusername/CornerDetector.git
cd CornerDetector

# 安装依赖
pip install torch torchvision opencv-python numpy pillow tqdm pyyaml

# 可选：用于 ONNX 导出和推理
pip install onnx onnxruntime onnx-simplifier
```

## 配置文件

项目使用统一的 YAML 配置文件 `config.yaml` 管理所有参数。配置文件包含三个主要部分：

- **common**：训练和推理共用的参数（模型架构、数据处理等）
- **train**：训练专用参数（数据路径、超参数、损失权重等）
- **inference**：推理专用参数（输入输出路径等）
- **evaluate**：评估专用参数
- **export**：ONNX 导出专用参数

### 配置文件示例

```yaml
common:
  model:
    backbone: "sa12"  # 骨干网络: "sa12" 或 "t8"
    heatmap_size: 64  # 热力图尺寸
  device: "cuda"

train:
  data:
    train_images: "data/raw/train/images"
    train_labels: "data/raw/train/labels"
  hyperparameters:
    epochs: 100
    batch_size: 8
    lr: 0.001
```

详细配置说明请参考 [config.yaml](config.yaml)。

## 数据准备

按以下结构组织数据集：

```
data/raw/
├── train/
│   ├── images/
│   │   ├── img001.jpg
│   │   └── ...
│   └── labels/
│       ├── img001.txt
│       └── ...
└── val/
    ├── images/
    └── labels/
```

标注格式（每张图片一行，8 个值）：
```
x1 y1 x2 y2 x3 y3 x4 y4
```
其中 (x1,y1) 是左上角，(x2,y2) 是右上角，(x3,y3) 是右下角，(x4,y4) 是左下角。

## 使用方法

### 训练

**方式一：使用配置文件（推荐）**

编辑 `config.yaml` 配置文件，然后运行：

```bash
python train.py
```

**方式二：使用命令行参数覆盖配置**

```bash
python train.py --config config.yaml --epochs 50 --batch-size 16 --lr 0.0005
```

**方式三：完全使用命令行参数（传统方式）**

```bash
python train.py \
    --train-images data/raw/train/images \
    --train-labels data/raw/train/labels \
    --val-images data/raw/val/images \
    --val-labels data/raw/val/labels \
    --epochs 100 \
    --batch-size 16 \
    --lr 0.001 \
    --device cuda
```

**主要参数：**
- `--config`：配置文件路径（默认：config.yaml）
- `--backbone`：骨干网络（sa12, sa24 或 t8）
- `--train-images`：训练图片目录
- `--train-labels`：训练标注目录
- `--val-images`：验证图片目录
- `--val-labels`：验证标注目录
- `--epochs`：训练轮数（默认：100）
- `--batch-size`：批次大小（默认：8，16GB 显存推荐 16-24）
- `--lr`：学习率（默认：0.001）
- `--device`：设备（cuda/cpu）
- `--pretrained`：预训练 FastViT 权重路径
- `--resume`：从检查点恢复训练
- `--output`：检查点输出目录（默认：checkpoints）

**输出：**
- `checkpoints/best.pth`：最佳模型检查点（验证损失最低）
- `checkpoints/latest.pth`：最新模型检查点

### 评估

**使用配置文件：**

```bash
python evaluate.py
```

**使用命令行参数：**

```bash
python evaluate.py \
    --val-images data/raw/val/images \
    --val-labels data/raw/val/labels \
    --model checkpoints/best.pth \
    --batch-size 8 \
    --device cuda
```

**主要参数：**
- `--config`：配置文件路径
- `--val-images`：验证图片目录
- `--val-labels`：验证标注目录
- `--model`：模型检查点路径（.pth）
- `--batch-size`：批次大小（默认：8）
- `--device`：设备（cuda/cpu）

**输出指标：**
- 损失（总损失、角点损失、边缘损失）
- 距离指标（均值、中位数、标准差、最小值、最大值）
- 每个角点的平均距离
- 不同阈值下的准确率（5px、10px、15px、20px）

### 推理

**使用配置文件：**

```bash
python inference.py --image path/to/image.jpg
```

**使用命令行参数：**

```bash
# PyTorch 模型
python inference.py \
    --image path/to/image.jpg \
    --model checkpoints/best.pth \
    --output result.jpg \
    --device cuda \
    --visualize

# ONNX 模型
python inference.py \
    --image path/to/image.jpg \
    --model checkpoints/model.onnx \
    --output result.jpg \
    --visualize
```

**主要参数：**
- `--config`：配置文件路径
- `--image`：输入图片路径（必需）
- `--model`：模型路径（.pth 或 .onnx）
- `--output`：输出图片路径（默认：result.jpg）
- `--device`：PyTorch 模型使用的设备（cuda/cpu）
- `--visualize`：保存热力图可视化

**输出：**
- 标注了检测角点和边缘的结果图片
- 控制台输出角点坐标
- 可选：热力图可视化（如果设置了 --visualize）

### ONNX 导出

**使用配置文件：**

```bash
python export_onnx.py
```

**使用命令行参数：**

```bash
python export_onnx.py \
    --model checkpoints/best.pth \
    --output checkpoints/model.onnx \
    --simplify \
    --verify
```

**主要参数：**
- `--config`：配置文件路径
- `--model`：PyTorch 模型路径（.pth）
- `--output`：输出 ONNX 模型路径（默认：model.onnx）
- `--opset`：ONNX opset 版本（默认：11）
- `--simplify`：简化 ONNX 模型（需要 onnx-simplifier）
- `--verify`：验证 ONNX 模型输出与 PyTorch 一致

**输出：**
- ONNX 模型文件
- 算子分析（用于兼容性检查）
- 验证结果（如果设置了 --verify）

## 模型性能

文档角点检测的预期性能：

- **平均距离误差**：< 5 像素
- **准确率@5px**：> 85%
- **准确率@10px**：> 95%
- **推理时间**：~20-30ms（PyTorch GPU）、~50-80ms（ONNX CPU）

## 项目结构

```
CornerDetector/
├── config.yaml                # 统一配置文件
├── data/                      # 数据集目录
├── data_processing/           # 数据加载和预处理
│   ├── dataset.py            # 数据集类
│   ├── preprocessing.py      # 预处理（训练/推理共享）
│   ├── heatmap_generator.py  # 热力图生成
│   └── transforms.py         # 数据增强
├── models/                    # 模型架构
│   ├── backbone.py           # FastViT 骨干网络（支持 SA12/T8）
│   ├── bifpn.py              # BiFPN 颈部网络
│   ├── head.py               # 检测头
│   ├── corner_detector.py    # 完整模型
│   └── fastvit.py            # FastViT 实现
├── losses/                    # 损失函数
│   ├── awing_loss.py         # 自适应翼损失
│   └── edge_loss.py          # 边缘损失
├── utils/                     # 工具函数
│   ├── config.py             # 配置加载工具
│   ├── visualization.py      # 可视化工具
│   └── metrics.py            # 评估指标
├── checkpoints/               # 模型检查点
├── pretrained/                # 预训练权重
├── train.py                   # 训练脚本
├── evaluate.py                # 评估脚本
├── inference.py               # 推理脚本
└── export_onnx.py            # ONNX 导出脚本
```

## 技术细节

### 损失函数

- **自适应翼损失（Adaptive Wing Loss）**：用于角点热力图，对真值附近的小误差更敏感
- **边缘损失（Edge Loss）**：用于边缘热力图的 MSE 损失

### 数据增强

- 随机水平翻转
- 随机旋转（±10 度）
- 随机亮度/对比度调整
- 随机高斯模糊

### 训练策略

- 混合精度训练（AMP）
- 学习率预热（5 轮）
- 余弦退火调度器
- 差异化学习率（骨干网络：0.1x）

## 许可证

MIT License

## 引用

如果您在研究中使用此代码，请引用：

```bibtex
@software{corner_detector,
  title={Corner Detector: Deep Learning-based Document Corner Detection},
  author={Your Name},
  year={2024}
}
```
