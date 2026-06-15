# 花卉图像分类系统 - 基于ResNet18的迁移学习

基于PyTorch和ResNet18预训练模型的花卉图像分类系统，在Oxford 102 Flowers数据集上达到95.97%的验证准确率。

## 项目结构

Flower-Classification-ResNet/
├── README.md # 项目说明文档
├── cat_to_name.json # 类别编号到名称的映射
├── requirements.txt # Python依赖包列表
├── 生成分类报告.py # 单独生成分类报告
└── 花卉识别.py # 主程序（训练+评估+可视化）

## 环境配置

### 1. 安装Python环境（推荐使用conda）

```bash
conda create -n flower_classify python=3.10 -y
conda activate flower_classify
```

### 2. 安装依赖包

pip install -r requirements.txt

requirements.txt 内容：
torch>=2.0.0
torchvision>=0.15.0
matplotlib>=3.5.0
numpy>=1.21.0
scikit-learn>=1.0.0
seaborn>=0.12.0
pillow>=9.0.0

## 数据准备

### 1. 下载数据集

使用 Oxford 102 Flowers 数据集，下载地址：
官方链接：https://www.robots.ox.ac.uk/~vgg/data/flowers/102/
下载后解压，得到图片文件夹。

### 2. 组织数据集结构

将图片按以下结构放置（数字编号为类别文件夹）：
flower_data/
├── train/
│   ├── 1/          # 第1类花卉的图片
│   ├── 2/          # 第2类花卉的图片
│   ├── ...
│   └── 102/        # 第102类花卉的图片
└── valid/
    ├── 1/
    ├── 2/
    ├── ...
    └── 102/

### 3. 准备类别映射文件

cat_to_name.json 内容示例（共102个类别）：

{
    "1": "pink primrose",
    "2": "coast penstemon",
    "3": "clematis",
    ...
    "102": "black-eyed susan"
}

完整文件已包含在仓库中。

## 运行方法

### 完整训练与评估

直接运行主程序：

python 花卉识别.py

程序将自动完成：

加载数据（训练集6552张，验证集818张）
第一阶段训练（15轮，仅训练全连接层）
第二阶段训练（10轮，微调所有层）
对照实验（基础CNN训练20轮）
生成所有结果图表和报告

### 单独生成分类报告

如果模型已训练完成，只需要重新生成分类报告：

python generate_report_only.py

## 实验结果

运行完成后，所有结果保存在 ./result/ 目录下：

training_curves.png	迁移学习模型训练曲线
baseline_curves.png	基础CNN对照实验曲线
confusion_matrix.png	混淆矩阵
predictions_by_class.png	各类别预测结果展示
mistakes_analysis.png	错误案例分析图
classification_report.txt	各类别精确率/召回率/F1值
error_analysis_report.txt	错误分析报告
training_log.txt	训练过程日志

## 核心结果

迁移学习模型准确率：95.97%
基础CNN准确率：24.21%
性能提升：+71.76个百分点

## 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。
