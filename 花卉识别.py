"""
花卉图像分类系统 - 基于ResNet18的迁移学习

功能说明：
1. 使用预训练的ResNet18模型进行迁移学习
2. 两阶段训练：先训练全连接层，再微调整个网络
3. 包含对照实验：从头训练的基础CNN
4. 自动生成训练曲线、混淆矩阵、分类报告等可视化结果
"""

import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import warnings
from PIL import Image
import random
from datetime import datetime

warnings.filterwarnings("ignore")  # 忽略警告信息，保持输出整洁

# 设置中文字体，解决matplotlib中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# ==================== 配置参数类 ====================
class Config:
    """所有实验配置参数集中管理"""

    # ----- 数据集路径配置 -----
    DATA_DIR = './flower_data'  # 数据集根目录
    CAT_TO_NAME_PATH = './cat_to_name.json'  # 类别编号到名称的映射文件

    # ----- 结果保存路径 -----
    RESULT_DIR = './result'  # 所有生成文件的统一保存目录

    # ----- 训练超参数 -----
    BATCH_SIZE = 32  # 批量大小，每次训练32张图片
    NUM_EPOCHS_FIRST = 15  # 第一阶段：只训练全连接层，15轮
    NUM_EPOCHS_SECOND = 10  # 第二阶段：微调所有层，10轮
    LR_FIRST = 0.001  # 第一阶段学习率（较大）
    LR_SECOND = 0.0001  # 第二阶段学习率（较小，精细调整）
    WEIGHT_DECAY = 1e-4  # L2正则化权重衰减系数，防止过拟合

    # ----- 数据预处理参数 -----
    IMG_SIZE = 224  # ResNet标准输入尺寸

    # ----- 模型保存 -----
    SAVE_PATH = None  # 将在初始化时设置具体路径

    # ----- 运行设备 -----
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----- 随机种子 -----
    SEED = 42  # 固定随机种子，保证实验结果可复现

    def __init__(self):
        """初始化：创建结果目录、设置模型保存路径、固定随机种子"""
        # 创建结果保存目录（如果不存在）
        os.makedirs(self.RESULT_DIR, exist_ok=True)

        # 设置模型保存路径
        self.SAVE_PATH = os.path.join(self.RESULT_DIR, 'flower_model_best.pth')

        # 固定随机种子，确保每次运行结果一致
        random.seed(self.SEED)
        np.random.seed(self.SEED)
        torch.manual_seed(self.SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.SEED)


# 实例化配置对象
config = Config()
print(f"使用设备: {config.DEVICE}")
print(f"随机种子: {config.SEED}")
print(f"结果保存目录: {config.RESULT_DIR}")


# ==================== 1. 数据预处理 ====================
def get_data_transforms():
    """
    定义数据预处理和数据增强策略

    训练集采用多种数据增强防止过拟合：
    - 随机裁剪：增强模型对尺度变化的鲁棒性
    - 随机旋转：增强旋转不变性
    - 水平/垂直翻转：增强对称不变性
    - 颜色抖动：增强对光照和色彩变化的鲁棒性

    验证集仅做基本预处理（不进行随机增强，保证评估稳定性）

    返回：
        dict: 包含'train'和'valid'两个transform对象
    """
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize(int(config.IMG_SIZE * 1.1)),  # 先放大到1.1倍
            transforms.RandomResizedCrop(config.IMG_SIZE),  # 随机裁剪到224x224
            transforms.RandomRotation(30),  # 随机旋转±30度
            transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转，概率50%
            transforms.RandomVerticalFlip(p=0.3),  # 随机垂直翻转，概率30%
            transforms.ColorJitter(  # 随机颜色抖动
                brightness=0.2,  # 亮度变化范围 ±20%
                contrast=0.2,  # 对比度变化范围 ±20%
                saturation=0.2,  # 饱和度变化范围 ±20%
                hue=0.1  # 色相变化范围 ±10%
            ),
            transforms.ToTensor(),  # 将PIL图像转换为PyTorch张量
            transforms.Normalize(  # 标准化（使用ImageNet的均值和标准差）
                [0.485, 0.456, 0.406],  # 三个通道的均值
                [0.229, 0.224, 0.225]  # 三个通道的标准差
            )
        ]),
        'valid': transforms.Compose([
            transforms.Resize(config.IMG_SIZE),  # 缩放到224x224
            transforms.CenterCrop(config.IMG_SIZE),  # 中心裁剪
            transforms.ToTensor(),  # 转张量
            transforms.Normalize(  # 使用相同的标准化参数
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ]),
    }
    return data_transforms


def load_data():
    """
    加载花卉数据集，创建DataLoader

    数据集目录结构要求：
        ./flower_data/
        ├── train/
        │   ├── 1/      # 类别1的图片
        │   ├── 2/      # 类别2的图片
        │   └── ...
        └── valid/
            ├── 1/
            ├── 2/
            └── ...

    返回：
        dataloaders: 包含训练集和验证集的DataLoader字典
        dataset_sizes: 训练集和验证集的大小
        class_names: 类别名称列表（数字编号）
        num_classes: 类别总数
    """
    print("\n" + "=" * 60)
    print("第1步：加载数据集")
    print("=" * 60)

    # 检查数据集是否存在
    if not os.path.exists(config.DATA_DIR):
        raise FileNotFoundError(
            f"\n❌ 数据集不存在: {config.DATA_DIR}\n"
            "请确保文件夹结构如下：\n"
            "    ./flower_data/\n"
            "    ├── train/\n"
            "    │   ├── 1/\n"
            "    │   ├── 2/\n"
            "    │   └── ...\n"
            "    └── valid/\n"
            "        ├── 1/\n"
            "        ├── 2/\n"
            "        └── ...\n"
        )

    # 获取数据预处理策略
    data_transforms = get_data_transforms()

    # 使用ImageFolder加载数据集（自动根据子文件夹名称分配标签）
    image_datasets = {
        x: datasets.ImageFolder(
            os.path.join(config.DATA_DIR, x),  # 数据集路径
            data_transforms[x]  # 对应的预处理策略
        )
        for x in ['train', 'valid']
    }

    # 创建DataLoader（负责批次加载和数据打乱）
    dataloaders = {
        x: DataLoader(
            image_datasets[x],
            batch_size=config.BATCH_SIZE,  # 每批32张图片
            shuffle=True,  # 训练集打乱顺序，验证集不打乱
            num_workers=8,  # 使用8个进程并行加载数据
            pin_memory=False  # CPU环境不需要锁页内存
        )
        for x in ['train', 'valid']
    }

    # 统计数据集信息
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'valid']}
    class_names = image_datasets['train'].classes  # 类别编号列表（如['1','2',...]）
    num_classes = len(class_names)

    print(f"\n✅ 数据加载成功！")
    print(f"   训练集: {dataset_sizes['train']} 张图片")
    print(f"   验证集: {dataset_sizes['valid']} 张图片")
    print(f"   类别数: {num_classes}")
    print(f"   类别名称: {class_names}")

    return dataloaders, dataset_sizes, class_names, num_classes


# ==================== 2. 加载类别名称 ====================
def load_category_names():
    """
    加载类别名称映射文件（将数字编号转换为可读的花卉名称）

    返回：
        cat_to_name: 字典，如 {"1": "pink primrose", "2": "coast penstemon", ...}
    """
    cat_to_name = {}
    if os.path.exists(config.CAT_TO_NAME_PATH):
        with open(config.CAT_TO_NAME_PATH, 'r', encoding='utf-8') as f:
            cat_to_name = json.load(f)
        print(f"✅ 已加载 {len(cat_to_name)} 个类别名称")
    else:
        # 如果映射文件不存在，使用默认命名
        print(f"⚠️ 未找到类别名称文件: {config.CAT_TO_NAME_PATH}")
        print("   将使用数字标签显示")
        for i in range(102):  # Oxford 102 flowers 数据集有102个类别
            cat_to_name[str(i + 1)] = f"花卉{i + 1}"
    return cat_to_name


# ==================== 3. 构建模型 ====================
def build_model(num_classes, feature_extract=True):
    """
    构建ResNet18模型（迁移学习）

    参数：
        num_classes: 分类数量（本实验为102）
        feature_extract: 是否冻结卷积层（True:只训练全连接层）

    返回：
        构建好的PyTorch模型
    """
    print("\n" + "=" * 60)
    print("第2步：构建ResNet18模型")
    print("=" * 60)

    # 加载在ImageNet上预训练的ResNet18模型
    model = models.resnet18(pretrained=True)

    # 冻结所有卷积层参数（保留预训练权重）
    if feature_extract:
        for param in model.parameters():
            param.requires_grad = False
        print("✅ 冻结所有卷积层，只训练全连接层")

    # 替换全连接层（适配102类花卉分类任务）
    num_features = model.fc.in_features  # ResNet18原始全连接层输入维度=512
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # 50% dropout，防止过拟合
        nn.Linear(num_features, 512),  # 全连接层：512 -> 512
        nn.ReLU(),  # ReLU激活函数
        nn.Dropout(0.3),  # 30% dropout
        nn.Linear(512, num_classes)  # 输出层：512 -> 102
    )

    # 将模型移动到指定设备（CPU或GPU）
    model = model.to(config.DEVICE)

    # 统计参数量
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   总参数量: {total_params:,}")
    print(f"   可训练参数量: {trainable_params:,}")
    print(f"   冻结参数量: {total_params - trainable_params:,}")

    return model


# ==================== 4. 训练历史记录类 ====================
class TrainingHistory:
    """记录训练过程中的损失和准确率，用于后续绘图"""

    def __init__(self):
        self.train_losses = []  # 每轮训练损失
        self.val_losses = []  # 每轮验证损失
        self.train_accs = []  # 每轮训练准确率
        self.val_accs = []  # 每轮验证准确率
        self.best_acc = 0.0  # 最佳验证准确率


def train_model(model, dataloaders, dataset_sizes, num_epochs, lr,
                phase_name="", history=None):
    """
    训练模型并记录历史

    参数：
        model: 待训练的模型
        dataloaders: 训练集和验证集的DataLoader
        dataset_sizes: 数据集大小字典
        num_epochs: 训练轮数
        lr: 学习率
        phase_name: 训练阶段名称（用于打印）
        history: TrainingHistory对象，用于记录训练过程

    返回：
        model: 训练好的模型（加载了最佳权重）
        best_acc: 最佳验证准确率
        history: 更新后的训练历史记录
    """
    print(f"\n{'=' * 60}")
    print(f"第3步：{phase_name}")
    print(f"{'=' * 60}")
    print(f"训练参数: Epochs={num_epochs}, LR={lr}, Weight Decay={config.WEIGHT_DECAY}")

    # 只训练需要梯度的参数（Adam优化器）
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=config.WEIGHT_DECAY
    )

    # 损失函数：交叉熵损失（适用于多分类问题）
    criterion = nn.CrossEntropyLoss()

    # 学习率调度器：每5个epoch学习率乘以0.1
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_acc = 0.0
    best_model_wts = model.state_dict().copy()  # 保存最佳模型权重

    # 开始训练循环
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)

        # 每个epoch包含训练和验证两个阶段
        for phase in ['train', 'valid']:
            # 设置模型模式：训练模式（启用dropout、batchnorm更新）或评估模式
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # 遍历数据批次
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(config.DEVICE)
                labels = labels.to(config.DEVICE)

                # 梯度清零
                optimizer.zero_grad()

                # 前向传播（验证阶段不计算梯度）
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)  # 模型预测
                    loss = criterion(outputs, labels)  # 计算损失
                    _, preds = torch.max(outputs, 1)  # 获取预测类别

                    # 反向传播（仅在训练阶段）
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # 累计损失和正确预测数
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            # 计算当前epoch的平均损失和准确率
            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f"{phase:5s} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

            # 记录历史
            if history is not None:
                if phase == 'train':
                    history.train_losses.append(epoch_loss)
                    history.train_accs.append(epoch_acc)
                else:
                    history.val_losses.append(epoch_loss)
                    history.val_accs.append(epoch_acc)

            # 保存最佳模型（验证阶段且准确率更高时）
            if phase == 'valid' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict().copy()
                print(f"   ⭐ 发现新的最佳模型！准确率: {best_acc:.4f}")

        # 更新学习率
        scheduler.step()

    print(f"\n✅ {phase_name} 完成！最佳验证准确率: {best_acc:.4f}")

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    if history is not None:
        history.best_acc = best_acc

    return model, best_acc, history


# ==================== 5. 对照实验 ====================
def baseline_cnn(num_classes):
    """
    从头训练的基础CNN模型（对照实验用）

    网络结构：
    - 4个卷积层（32->64->128->256通道）
    - 4个最大池化层
    - 2个全连接层（512维 -> 102类输出）
    """

    class SimpleCNN(nn.Module):
        def __init__(self, num_classes):
            super(SimpleCNN, self).__init__()
            # 卷积层：提取图像特征
            self.conv_layers = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1),  # 输入3通道 -> 32通道
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # 尺寸减半：224->112

                nn.Conv2d(32, 64, 3, padding=1),  # 32通道 -> 64通道
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # 112->56

                nn.Conv2d(64, 128, 3, padding=1),  # 64通道 -> 128通道
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # 56->28

                nn.Conv2d(128, 256, 3, padding=1),  # 128通道 -> 256通道
                nn.ReLU(),
                nn.MaxPool2d(2, 2),  # 28->14
            )
            # 全连接层：分类
            self.fc_layers = nn.Sequential(
                nn.Flatten(),  # 展平：256*14*14 = 50176
                nn.Linear(256 * 14 * 14, 512),  # 50176 -> 512
                nn.ReLU(),
                nn.Dropout(0.5),  # 50% dropout
                nn.Linear(512, num_classes)  # 512 -> 102
            )

        def forward(self, x):
            x = self.conv_layers(x)
            x = self.fc_layers(x)
            return x

    model = SimpleCNN(num_classes).to(config.DEVICE)

    # 统计参数量
    trainable_params = sum(p.numel() for p in model.parameters())
    print(f"   基础CNN总参数量: {trainable_params:,}")

    return model


def run_baseline_comparison(dataloaders, dataset_sizes, num_classes):
    """
    运行对照实验：比较迁移学习 vs 从头训练

    返回：
        baseline_acc: 基础CNN的验证准确率
        baseline_history: 训练历史记录
    """
    print("\n" + "=" * 60)
    print("对照实验：迁移学习 vs 从头训练")
    print("=" * 60)

    # 从头训练的CNN
    print("\n【实验组1：从头训练的基础CNN】")
    baseline_model = baseline_cnn(num_classes)
    baseline_history = TrainingHistory()

    # 确保所有层都可训练
    for param in baseline_model.parameters():
        param.requires_grad = True

    # 训练基础CNN
    baseline_model, baseline_acc, baseline_history = train_model(
        baseline_model, dataloaders, dataset_sizes,
        num_epochs=20, lr=0.001,
        phase_name="基础CNN训练",
        history=baseline_history
    )

    # 保存基础CNN模型
    baseline_save_path = os.path.join(config.RESULT_DIR, 'baseline_cnn_model.pth')
    torch.save(baseline_model.state_dict(), baseline_save_path)

    return baseline_acc, baseline_history


# ==================== 6. 可视化函数 ====================
def plot_training_curves(history, save_filename='training_curves.png'):
    """
    绘制训练曲线（损失曲线和准确率曲线）

    参数：
        history: TrainingHistory对象
        save_filename: 保存的文件名
    """
    save_path = os.path.join(config.RESULT_DIR, save_filename)

    # 创建2个子图：左图=损失曲线，右图=准确率曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # ----- 左图：损失曲线 -----
    epochs = range(1, len(history.train_losses) + 1)
    ax1.plot(epochs, history.train_losses, 'b-', label='训练损失', linewidth=2)
    ax1.plot(epochs, history.val_losses, 'r-', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('训练与验证损失曲线', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)  # 添加网格线

    # ----- 右图：准确率曲线 -----
    # 将tensor转换为普通数值（如果存在）
    train_accs = [acc.cpu() if torch.is_tensor(acc) else acc for acc in history.train_accs]
    val_accs = [acc.cpu() if torch.is_tensor(acc) else acc for acc in history.val_accs]
    ax2.plot(epochs, train_accs, 'b-', label='训练准确率', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='验证准确率', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('训练与验证准确率曲线', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ 训练曲线已保存: {save_path}")
    plt.show()


def visualize_predictions_by_class(model, dataloaders, cat_to_name, num_classes=5):
    """
    按类别展示预测结果（每个类别展示2张图片）

    参数：
        model: 训练好的模型
        dataloaders: 数据加载器
        cat_to_name: 类别名称映射
        num_classes: 展示的类别数量（默认前5类）
    """
    print("\n" + "=" * 60)
    print("可视化：各类别预测结果展示")
    print("=" * 60)

    model.eval()

    # 收集每个类别的样本（每个类别最多2张）
    class_samples = {i: [] for i in range(num_classes)}

    with torch.no_grad():
        for inputs, labels in dataloaders['valid']:
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            # 为每个类别收集样本
            for i in range(len(labels)):
                true_class = labels[i].item()
                if true_class < num_classes and len(class_samples[true_class]) < 2:
                    class_samples[true_class].append({
                        'image': inputs[i].cpu(),
                        'true_label': true_class,
                        'pred_label': preds[i].item(),
                        'correct': preds[i].item() == true_class
                    })

    # 创建2行 x num_classes列的子图
    fig, axes = plt.subplots(2, num_classes, figsize=(3 * num_classes, 6))

    for class_id in range(num_classes):
        samples = class_samples.get(class_id, [])

        for idx in range(2):  # 每个类别显示2张
            if idx < len(samples):
                sample = samples[idx]
                # 反标准化：将归一化的图像还原为可视化的RGB图像
                img = sample['image'].numpy().transpose(1, 2, 0)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                img = std * img + mean
                img = np.clip(img, 0, 1)  # 截断到[0,1]范围

                true_name = cat_to_name.get(str(sample['true_label'] + 1), str(sample['true_label']))
                pred_name = cat_to_name.get(str(sample['pred_label'] + 1), str(sample['pred_label']))

                ax = axes[idx, class_id]
                ax.imshow(img)
                title = f'真实:{true_name[:10]}\n预测:{pred_name[:10]}'
                color = 'green' if sample['correct'] else 'red'  # 正确为绿色，错误为红色
                ax.set_title(title, color=color, fontsize=8)
                ax.axis('off')
            else:
                # 空白子图
                axes[idx, class_id].axis('off')

    plt.suptitle('各类别预测结果展示（绿色=正确，红色=错误）', fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(config.RESULT_DIR, 'predictions_by_class.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ 预测结果图已保存: {save_path}")
    plt.show()


def analyze_mistakes(model, dataloaders, cat_to_name, class_names, top_k=10):
    """
    分析预测错误的典型案例

    参数：
        model: 训练好的模型
        dataloaders: 数据加载器
        cat_to_name: 类别名称映射
        class_names: 类别名称列表
        top_k: 显示的错误案例数量

    返回：
        mistakes: 错误样本列表
        all_preds: 所有预测结果
        all_labels: 所有真实标签
    """
    print("\n" + "=" * 60)
    print("错误案例分析")
    print("=" * 60)

    model.eval()
    mistakes = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloaders['valid']:
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)  # 计算各类别概率
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 收集错误样本
            for i in range(len(labels)):
                if preds[i] != labels[i]:
                    mistakes.append({
                        'image': inputs[i].cpu(),
                        'true_label': labels[i].item(),
                        'pred_label': preds[i].item(),
                        'confidence': probs[i][preds[i]].item()  # 预测置信度
                    })

    # 统计错误率
    error_rate = len(mistakes) / len(all_labels)
    print(f"\n📊 验证集统计:")
    print(f"   总样本数: {len(all_labels)}")
    print(f"   错误预测数: {len(mistakes)}")
    print(f"   错误率: {error_rate:.2%}")
    print(f"   准确率: {(1 - error_rate):.2%}")

    # 按置信度降序排序（显示置信度最高的错误）
    mistakes.sort(key=lambda x: x['confidence'], reverse=True)

    # 可视化前top_k个错误案例
    if len(mistakes) > 0:
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.flatten()

        for i in range(min(top_k, len(mistakes))):
            mistake = mistakes[i]
            # 反标准化
            img = mistake['image'].numpy().transpose(1, 2, 0)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = std * img + mean
            img = np.clip(img, 0, 1)

            true_name = cat_to_name.get(str(mistake['true_label'] + 1), str(mistake['true_label']))
            pred_name = cat_to_name.get(str(mistake['pred_label'] + 1), str(mistake['pred_label']))

            axes[i].imshow(img)
            axes[i].set_title(f'真:{true_name[:12]}\n预:{pred_name[:12]}\n置信:{mistake["confidence"]:.1%}',
                              color='red', fontsize=8)
            axes[i].axis('off')

        # 隐藏多余的子图
        for i in range(len(mistakes), top_k):
            axes[i].axis('off')

        plt.suptitle(f'错误案例分析（共{len(mistakes)}个错误，显示前{min(top_k, len(mistakes))}个）', fontsize=14)
        plt.tight_layout()

        save_path = os.path.join(config.RESULT_DIR, 'mistakes_analysis.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✅ 错误案例图已保存: {save_path}")
        plt.show()
    else:
        print("🎉 太棒了！验证集上没有错误预测！")

    # 计算并绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names[:min(10, len(class_names))],
                yticklabels=class_names[:min(10, len(class_names))])
    plt.title('混淆矩阵（前10个类别）', fontsize=14)
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.tight_layout()

    save_path = os.path.join(config.RESULT_DIR, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ 混淆矩阵已保存: {save_path}")
    plt.show()

    # 分析最常见的错误混淆对
    if len(mistakes) > 0:
        confusion_pairs = {}
        for mistake in mistakes:
            pair = (mistake['true_label'], mistake['pred_label'])
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

        print("\n🔍 最常见的错误混淆（真实类别 → 预测类别）：")
        sorted_pairs = sorted(confusion_pairs.items(), key=lambda x: x[1], reverse=True)[:5]
        for (true, pred), count in sorted_pairs:
            true_name = cat_to_name.get(str(true + 1), str(true))
            pred_name = cat_to_name.get(str(pred + 1), str(pred))
            print(f"   {true_name} → {pred_name}: {count}次 ({count / len(mistakes) * 100:.1f}%)")

    # 保存错误分析报告
    report_path = os.path.join(config.RESULT_DIR, 'error_analysis_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("错误分析报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"总样本数: {len(all_labels)}\n")
        f.write(f"错误预测数: {len(mistakes)}\n")
        f.write(f"错误率: {error_rate:.2%}\n")
        f.write(f"准确率: {(1 - error_rate):.2%}\n\n")
        f.write("最常见的错误混淆:\n")
        for (true, pred), count in sorted_pairs[:10]:
            true_name = cat_to_name.get(str(true + 1), str(true))
            pred_name = cat_to_name.get(str(pred + 1), str(pred))
            f.write(f"  {true_name} → {pred_name}: {count}次\n")

    print(f"✅ 错误分析报告已保存: {report_path}")

    return mistakes, all_preds, all_labels


def compute_detailed_metrics(model, dataloaders, class_names, cat_to_name):
    """
    计算详细的评估指标（每个类别的精确率、召回率、F1值）

    参数：
        model: 训练好的模型
        dataloaders: 数据加载器
        class_names: 类别名称列表
        cat_to_name: 类别名称映射
    """
    print("\n" + "=" * 60)
    print("详细评估指标计算")
    print("=" * 60)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloaders['valid']:
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 生成类别名称列表（全部102个类别）
    target_names = [cat_to_name.get(str(i + 1), f"Class_{i}") for i in range(len(class_names))]

    print("\n📊 各类别评估指标：")
    # 注意：由于控制台宽度限制，只显示前10个类别
    report = classification_report(all_labels, all_preds,
                                   target_names=target_names[:min(10, len(target_names))],
                                   digits=4)
    print(report)

    # 保存完整分类报告
    report_path = os.path.join(config.RESULT_DIR, 'classification_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("分类报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)

    print(f"✅ 分类报告已保存: {report_path}")

    return all_preds, all_labels


# ==================== 7. 模型保存 ====================
def save_model(model, acc, path):
    """
    保存模型权重和准确率

    参数：
        model: 要保存的模型
        acc: 模型准确率
        path: 保存路径
    """
    torch.save({
        'model_state_dict': model.state_dict(),
        'accuracy': acc,
        'num_classes': model.fc[-1].out_features if hasattr(model.fc, '__len__') else model.fc.out_features
    }, path)
    print(f"\n💾 模型已保存: {path}")


# ==================== 8. 单张图片预测 ====================
def predict_single_image(model, image_path, cat_to_name):
    """
    预测单张图片（示例功能）

    参数：
        model: 训练好的模型
        image_path: 图片路径
        cat_to_name: 类别名称映射
    """
    # 定义预处理流程
    transform = transforms.Compose([
        transforms.Resize(config.IMG_SIZE),
        transforms.CenterCrop(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(config.DEVICE)

    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        top5_prob, top5_idx = torch.topk(probs, 5)  # 取前5个最可能的类别

    print(f"\n🔍 单张图片预测结果:")
    print(f"   图片: {image_path}")
    print(f"   Top-5 预测:")
    for i in range(5):
        class_name = cat_to_name.get(str(top5_idx[0][i].item() + 1), str(top5_idx[0][i].item()))
        print(f"      {i + 1}. {class_name}: {top5_prob[0][i].item():.2%}")


# ==================== 9. 保存训练日志 ====================
def save_training_log(history, final_acc, config_info):
    """
    保存训练日志到文本文件

    参数：
        history: TrainingHistory对象
        final_acc: 最终准确率
        config_info: 配置信息
    """
    log_path = os.path.join(config.RESULT_DIR, 'training_log.txt')

    with open(log_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("花卉图像分类系统 - 训练日志\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")

        f.write("【配置参数】\n")
        f.write(f"  数据集路径: {config.DATA_DIR}\n")
        f.write(f"  批量大小: {config.BATCH_SIZE}\n")
        f.write(f"  第一阶段轮数: {config.NUM_EPOCHS_FIRST}\n")
        f.write(f"  第二阶段轮数: {config.NUM_EPOCHS_SECOND}\n")
        f.write(f"  第一阶段学习率: {config.LR_FIRST}\n")
        f.write(f"  第二阶段学习率: {config.LR_SECOND}\n")
        f.write(f"  权重衰减: {config.WEIGHT_DECAY}\n")
        f.write(f"  图片尺寸: {config.IMG_SIZE}\n")
        f.write(f"  设备: {config.DEVICE}\n")
        f.write(f"  随机种子: {config.SEED}\n\n")

        f.write("【训练结果】\n")
        f.write(f"  最终准确率: {final_acc:.4f} ({final_acc:.2%})\n\n")

        f.write("【训练过程】\n")
        f.write("  Epoch\t训练损失\t训练准确率\t验证损失\t验证准确率\n")
        for i in range(len(history.train_losses)):
            train_loss = history.train_losses[i]
            train_acc = history.train_accs[i]
            if i < len(history.val_losses):
                val_loss = history.val_losses[i]
                val_acc = history.val_accs[i]
                f.write(f"  {i + 1}\t{train_loss:.4f}\t{train_acc:.4f}\t{val_loss:.4f}\t{val_acc:.4f}\n")

    print(f"✅ 训练日志已保存: {log_path}")


# ==================== 10. 主程序 ====================
def main():
    """主函数：执行完整的训练、评估和可视化流程"""
    print("\n" + "🌺" * 25)
    print("   花卉图像分类系统 - 基于ResNet18的迁移学习")
    print("🌺" * 25)

    # 1. 加载数据
    dataloaders, dataset_sizes, class_names, num_classes = load_data()

    # 2. 加载类别名称映射
    cat_to_name = load_category_names()

    # 3. 构建模型（冻结卷积层）
    model = build_model(num_classes, feature_extract=True)

    # 4. 创建训练历史记录对象
    history = TrainingHistory()

    # 5. 第一阶段训练：只训练全连接层
    model, best_acc1, history = train_model(
        model, dataloaders, dataset_sizes,
        config.NUM_EPOCHS_FIRST, config.LR_FIRST,
        "第一阶段：训练全连接层（冻结卷积层）",
        history
    )

    # 6. 保存第一阶段模型
    stage1_path = os.path.join(config.RESULT_DIR, 'flower_model_stage1.pth')
    torch.save(model.state_dict(), stage1_path)
    print(f"💾 第一阶段模型已保存: {stage1_path}")

    # 7. 第二阶段：解冻所有层，微调
    print("\n" + "=" * 60)
    print("解冻所有层，准备微调...")
    print("=" * 60)
    for param in model.parameters():
        param.requires_grad = True  # 解冻所有层

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数量: {trainable_params:,}")

    # 使用更小的学习率进行微调
    model, best_acc2, history = train_model(
        model, dataloaders, dataset_sizes,
        config.NUM_EPOCHS_SECOND, config.LR_SECOND,
        "第二阶段：微调所有层",
        history
    )

    # 8. 保存最终模型
    final_acc = max(best_acc1, best_acc2)
    save_model(model, final_acc, config.SAVE_PATH)

    # 9. 绘制训练曲线
    plot_training_curves(history, 'training_curves.png')

    # 10. 运行对照实验（迁移学习 vs 从头训练）
    baseline_acc, baseline_history = run_baseline_comparison(dataloaders, dataset_sizes, num_classes)
    plot_training_curves(baseline_history, 'baseline_curves.png')

    # 11. 按类别可视化预测结果（前5个类别）
    visualize_predictions_by_class(model, dataloaders, cat_to_name,
                                   num_classes=min(5, num_classes))

    # 12. 错误案例分析
    mistakes, all_preds, all_labels = analyze_mistakes(model, dataloaders, cat_to_name, class_names)

    # 13. 计算详细评估指标
    compute_detailed_metrics(model, dataloaders, class_names, cat_to_name)

    # 14. 保存训练日志
    save_training_log(history, final_acc, config)

    # 15. 示例：预测单张图片（如果有测试图片，取消注释即可使用）
    # test_image_path = './test_flower.jpg'
    # if os.path.exists(test_image_path):
    #     predict_single_image(model, test_image_path, cat_to_name)

    # 16. 输出总结报告
    print("\n" + "=" * 60)
    print("实验总结报告")
    print("=" * 60)
    print(f"\n✅ 模型训练完成！")
    print(f"   最终模型准确率: {final_acc:.2%}")
    print(f"   训练总轮数: {config.NUM_EPOCHS_FIRST + config.NUM_EPOCHS_SECOND}")
    print(f"   模型保存路径: {config.SAVE_PATH}")

    print(f"\n📁 所有生成文件已保存到: {config.RESULT_DIR}/")
    print(f"   生成的文件列表：")
    for filename in os.listdir(config.RESULT_DIR):
        filepath = os.path.join(config.RESULT_DIR, filename)
        if os.path.isfile(filepath):
            size = os.path.getsize(filepath)
            print(f"   - {filename} ({size:,} bytes)")

    print("\n" + "🎉" * 25)
    print("   所有实验已完成！")
    print("🎉" * 25)


if __name__ == "__main__":
    main()