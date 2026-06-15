"""
单独生成分类报告脚本

功能说明：
加载已训练好的模型，对验证集进行预测，生成并打印分类报告。
不重新训练模型，仅用于快速生成报告。
"""

import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score
import warnings

warnings.filterwarnings("ignore")  # 忽略警告信息


# ==================== 配置参数类 ====================
class Config:
    """配置参数（与主程序保持一致）"""
    DATA_DIR = './flower_data'  # 数据集根目录
    CAT_TO_NAME_PATH = './cat_to_name.json'  # 类别名称映射文件
    RESULT_DIR = './result'  # 结果保存目录
    BATCH_SIZE = 32  # 批量大小
    IMG_SIZE = 224  # 图片尺寸
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42


config = Config()
print(f"使用设备: {config.DEVICE}")


# ==================== 加载类别名称 ====================
def load_category_names():
    """
    加载类别名称映射文件（将数字编号转换为可读的花卉名称）

    返回：
        cat_to_name: 字典，如 {"1": "pink primrose", ...}
    """
    cat_to_name = {}
    if os.path.exists(config.CAT_TO_NAME_PATH):
        with open(config.CAT_TO_NAME_PATH, 'r', encoding='utf-8') as f:
            cat_to_name = json.load(f)
        print(f"✅ 已加载 {len(cat_to_name)} 个类别名称")
    else:
        # 如果映射文件不存在，使用默认命名
        for i in range(102):
            cat_to_name[str(i + 1)] = f"花卉{i + 1}"
    return cat_to_name


# ==================== 数据预处理 ====================
def get_data_transforms():
    """
    定义验证集的数据预处理策略

    注意：验证集不进行数据增强，仅做尺寸统一和标准化
    """
    data_transforms = {
        'valid': transforms.Compose([
            transforms.Resize(config.IMG_SIZE),  # 缩放到224x224
            transforms.CenterCrop(config.IMG_SIZE),  # 中心裁剪
            transforms.ToTensor(),  # 转张量
            transforms.Normalize(  # 标准化（使用ImageNet参数）
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ]),
    }
    return data_transforms


# ==================== 构建模型 ====================
def build_model(num_classes):
    """
    构建与主程序相同结构的ResNet18模型

    注意：pretrained=False，因为我们要加载自己训练好的权重
    """
    model = models.resnet18(pretrained=False)  # 不加载预训练权重
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # 50% dropout
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),  # 30% dropout
        nn.Linear(512, num_classes)
    )
    return model


# ==================== 主程序 ====================
def main():
    """主函数：加载模型、预测、生成分类报告"""
    print("\n" + "=" * 60)
    print("生成分类报告（打印到控制台，不保存文件）")
    print("=" * 60)

    # ----- 1. 加载验证集数据 -----
    print("\n加载验证集...")
    data_transforms = get_data_transforms()

    valid_dataset = datasets.ImageFolder(
        os.path.join(config.DATA_DIR, 'valid'),
        data_transforms['valid']
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,  # 验证集不需要打乱
        num_workers=4,  # 4个并行进程
        pin_memory=False  # CPU环境不需要锁页内存
    )

    class_names = valid_dataset.classes
    num_classes = len(class_names)
    cat_to_name = load_category_names()

    print(f"   验证集: {len(valid_dataset)} 张图片")
    print(f"   类别数: {num_classes}")

    # ----- 2. 加载已训练好的模型 -----
    print("\n加载已训练的模型...")
    model = build_model(num_classes)

    checkpoint_path = os.path.join(config.RESULT_DIR, 'flower_model_best.pth')
    if not os.path.exists(checkpoint_path):
        print(f"❌ 模型文件不存在: {checkpoint_path}")
        print("   请先运行主程序完成训练")
        return

    # 加载模型权重
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    model.eval()  # 设置为评估模式

    acc = checkpoint.get('accuracy', '未知')
    print(f"✅ 模型加载成功！最佳准确率: {acc if acc == '未知' else f'{acc:.2%}'}")

    # ----- 3. 对验证集进行预测 -----
    print("\n进行预测...")
    all_preds = []
    all_labels = []

    with torch.no_grad():  # 不计算梯度，加快推理速度
        for i, (inputs, labels) in enumerate(valid_loader):
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)  # 获取预测类别

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # 每处理10个批次打印一次进度
            if (i + 1) % 10 == 0:
                print(f"   已处理 {i + 1}/{len(valid_loader)} 批次")

    # ----- 4. 生成分类报告 -----
    print("\n" + "=" * 60)
    print("分类报告（按类别）")
    print("=" * 60)

    # 生成类别名称列表（全部102个类别）
    target_names = [cat_to_name.get(str(i + 1), f"Class_{i + 1}") for i in range(num_classes)]

    # 生成分类报告（精确率、召回率、F1值）
    report = classification_report(all_labels, all_preds,
                                   target_names=target_names,
                                   digits=4)

    print(report)  # 打印到控制台

    # ----- 5. 计算并打印整体准确率 -----
    overall_acc = accuracy_score(all_labels, all_preds)
    print("\n" + "=" * 60)
    print(f"验证集整体准确率: {overall_acc:.4f} ({overall_acc:.2%})")
    print("=" * 60)


if __name__ == "__main__":
    main()