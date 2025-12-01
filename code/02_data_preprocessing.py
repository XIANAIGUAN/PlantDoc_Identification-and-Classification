import os
import torch
import json
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# -------------------------- 路径配置 --------------------------
DATA_ROOT = os.path.join("..", "data", "PlantDoc")
TRAIN_DIR = os.path.join(DATA_ROOT, "TRAIN")
TEST_DIR = os.path.join(DATA_ROOT, "TEST")
RESULTS_DIR = os.path.join("..", "results")
# ----------------------------------------------------------------------------------

# 配置参数
IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0  # Windows建议设为0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 数据预处理
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 加载数据集（自动识别你的文件夹名称作为类别）
train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)

# 验证类别是否匹配（与统计代码一致）
with open(os.path.join(RESULTS_DIR, "class_info.json"), "r", encoding="utf-8") as f:
    class_info = json.load(f)
assert train_dataset.classes == class_info["class_names"], "数据集类别与统计结果不一致！"

# 打印数据集信息
print(f"类别数量：{len(train_dataset.classes)}（与27类匹配）")
print(f"训练集样本数：{len(train_dataset)}，测试集样本数：{len(test_dataset)}")
print(f"前5个类别：{train_dataset.classes[:5]}")  # 显示你的文件夹名

# 创建DataLoader
train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
)

# 验证DataLoader
print("\nDataLoader验证：")
for images, labels in train_loader:
    print(f"图像形状：{images.shape}，标签形状：{labels.shape}")
    print(f"标签示例：{labels[:5].numpy()}（对应类别索引）")
    break

print("\nDataLoader创建完成，可直接用于模型训练。")