import os
import json
import torch

# ------------------------ 路径配置（修正根目录） ------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))  # transformer文件夹路径
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))  # 项目根目录（正确定位）
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "PlantDoc")  # 数据集路径（正确）
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")  # 项目根目录下的results（核心修正）

DATA_PATHS = {
    "train": os.path.join(DATA_ROOT, "TRAIN"),
    "test": os.path.join(DATA_ROOT, "TEST")
}

# -------------------------- 新路径配置（核心修改） --------------------------
# 1. 新结果路径：项目根目录/results/transformer_change（正确路径）
TRANSFORMER_RESULT_DIR = os.path.join(RESULTS_ROOT, "transformer_change")
# 2. 新缓存路径：results/transformer_change/cache
TRANSFORMER_CACHE_DIR = os.path.join(TRANSFORMER_RESULT_DIR, "cache")

# 子路径细分（模型、图表、日志等）
RESULT_PATHS = {
    "root": TRANSFORMER_RESULT_DIR,
    "models": os.path.join(TRANSFORMER_RESULT_DIR, "models"),  # 模型文件
    "plots": os.path.join(TRANSFORMER_RESULT_DIR, "plots"),    # 图表
    "logs": os.path.join(TRANSFORMER_RESULT_DIR, "logs"),      # 日志
    "cache": TRANSFORMER_CACHE_DIR                             # 数据集缓存
}

# 类别信息文件路径（项目根目录/results/class_info.json，与01代码保持一致）
CLASS_INFO_PATH = os.path.join(RESULTS_ROOT, "class_info.json")  # 修正路径

# -------------------------- 自动创建目录 --------------------------
for path in RESULT_PATHS.values():
    os.makedirs(path, exist_ok=True)
print(f"[路径初始化完成] 所有结果将保存至：{TRANSFORMER_RESULT_DIR}")
print(f"[缓存目录] 数据集缓存将保存至：{TRANSFORMER_CACHE_DIR}")

# ------------------------ 类别信息（补充num_classes） ------------------------
if not os.path.exists(CLASS_INFO_PATH):
    raise FileNotFoundError(
        f"未找到 {CLASS_INFO_PATH}，请先运行 code/01_class_distribution.py 生成类别映射。"
    )

with open(CLASS_INFO_PATH, "r", encoding="utf-8") as f:
    _class_info = json.load(f)

# 显式定义num_classes（关键：供05代码导入）
num_classes = len(_class_info["class_names"])  # 新增这一行
class_names = _class_info["class_names"]       # 新增这一行（供05代码导入类别名称）
class_to_idx = {name: idx for idx, name in enumerate(class_names)}  # 新增这一行（供05代码映射标签）
assert num_classes == len(class_to_idx), f"类别数不匹配：{num_classes} vs {len(class_to_idx)}"
print(f"[参数校验] 类别数: {num_classes}（正确）")
# 保留结果根目录的全局定义（供外部导入）
TRANSFORMER_RESULT_DIR = os.path.join(RESULTS_ROOT, "transformer_change")  # 已定义

# 训练配置
TRANSFORMER_CONFIG = {
    "image_size": 224,
    "patch_size": 16,
    "batch_size": 16,
    "num_epochs": 50,
    "learning_rate": 0.00005,
    "num_classes": num_classes,  # 可直接使用上面定义的num_classes
    "num_workers": 0,
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "class_names": class_names,  # 复用上面定义的class_names
    "idx_to_chinese": _class_info["idx_to_chinese"],
    "embed_dim": 768,
    "num_heads": 12,
    "num_layers": 12,
    "mlp_ratio": 4,
    "dropout": 0.1
}

# 数据增强配置
DATA_AUGMENTATION = {
    "train": {
        "resize": (TRANSFORMER_CONFIG["image_size"] + 32, TRANSFORMER_CONFIG["image_size"] + 32),
        "random_crop": TRANSFORMER_CONFIG["image_size"],
        "horizontal_flip": True,
        "rotation": 20,
        "color_jitter": {
            "brightness": 0.3,
            "contrast": 0.3,
            "saturation": 0.3,
            "hue": 0.1
        }
    },
    "test": {
        "resize": (TRANSFORMER_CONFIG["image_size"], TRANSFORMER_CONFIG["image_size"])
    }
}