"""
只打印分类报告到控制台（不保存文件）
"""

import os
import json
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import warnings

warnings.filterwarnings("ignore")


# ==================== 配置参数 ====================
class Config:
    DATA_DIR = './flower_data'
    CAT_TO_NAME_PATH = './cat_to_name.json'
    RESULT_DIR = './result'
    BATCH_SIZE = 32
    IMG_SIZE = 224
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42


config = Config()
print(f"使用设备: {config.DEVICE}")


# ==================== 加载类别名称 ====================
def load_category_names():
    cat_to_name = {}
    if os.path.exists(config.CAT_TO_NAME_PATH):
        with open(config.CAT_TO_NAME_PATH, 'r') as f:
            cat_to_name = json.load(f)
        print(f"✅ 已加载 {len(cat_to_name)} 个类别名称")
    else:
        for i in range(102):
            cat_to_name[str(i + 1)] = f"花卉{i + 1}"
    return cat_to_name


# ==================== 数据预处理 ====================
def get_data_transforms():
    data_transforms = {
        'valid': transforms.Compose([
            transforms.Resize(config.IMG_SIZE),
            transforms.CenterCrop(config.IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }
    return data_transforms


# ==================== 构建模型 ====================
def build_model(num_classes):
    model = models.resnet18(pretrained=False)
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(512, num_classes)
    )
    return model


# ==================== 主程序 ====================
def main():
    print("\n" + "=" * 60)
    print("生成分类报告（打印到控制台，不保存文件）")
    print("=" * 60)

    # 1. 加载数据
    print("\n加载验证集...")
    data_transforms = get_data_transforms()

    valid_dataset = datasets.ImageFolder(
        os.path.join(config.DATA_DIR, 'valid'),
        data_transforms['valid']
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=False
    )

    class_names = valid_dataset.classes
    num_classes = len(class_names)
    cat_to_name = load_category_names()

    print(f"   验证集: {len(valid_dataset)} 张图片")
    print(f"   类别数: {num_classes}")

    # 2. 加载已训练的模型
    print("\n加载已训练的模型...")
    model = build_model(num_classes)

    checkpoint_path = os.path.join(config.RESULT_DIR, 'flower_model_best.pth')
    if not os.path.exists(checkpoint_path):
        print(f"❌ 模型文件不存在: {checkpoint_path}")
        return

    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(config.DEVICE)
    model.eval()

    acc = checkpoint.get('accuracy', '未知')
    print(f"✅ 模型加载成功！最佳准确率: {acc if acc == '未知' else f'{acc:.2%}'}")

    # 3. 预测验证集
    print("\n进行预测...")
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for i, (inputs, labels) in enumerate(valid_loader):
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if (i + 1) % 10 == 0:
                print(f"   已处理 {i + 1}/{len(valid_loader)} 批次")

    # 4. 生成分类报告
    print("\n" + "=" * 60)
    print("分类报告（按类别）")
    print("=" * 60)

    # 生成类别名称列表
    target_names = [cat_to_name.get(str(i + 1), f"Class_{i + 1}") for i in range(num_classes)]

    # 生成并打印完整报告
    report = classification_report(all_labels, all_preds,
                                   target_names=target_names,
                                   digits=4)

    print(report)

    # 5. 计算并打印整体准确率
    from sklearn.metrics import accuracy_score
    overall_acc = accuracy_score(all_labels, all_preds)
    print("\n" + "=" * 60)
    print(f"验证集整体准确率: {overall_acc:.4f} ({overall_acc:.2%})")
    print("=" * 60)


if __name__ == "__main__":
    main()