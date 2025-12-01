import os
import json
import torch

# ------------------------ 路径配置 ------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data", "PlantDoc")
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")

DATA_PATHS = {
    "train": os.path.join(DATA_ROOT, "TRAIN"),
    "test": os.path.join(DATA_ROOT, "TEST")
}

RESULT_PATHS = {
    "cnn_base": os.path.join(RESULTS_ROOT, "cnn_models", "baseline_cnn"),
    "plots": os.path.join(RESULTS_ROOT, "cnn_models", "plots"),
    "models": os.path.join(RESULTS_ROOT, "cnn_models", "saved_models"),
    "visualizations": os.path.join(RESULTS_ROOT, "cnn_models", "visualizations")
}

CLASS_INFO_PATH = os.path.join(RESULTS_ROOT, "class_info.json")
CLASS_DISTRIBUTION_PATH = os.path.join(RESULTS_ROOT, "class_distribution.csv")

for path in RESULT_PATHS.values():
    os.makedirs(path, exist_ok=True)

# ------------------------ 类别信息 ------------------------
if not os.path.exists(CLASS_INFO_PATH):
    raise FileNotFoundError(
        f"未找到 {CLASS_INFO_PATH}，请先运行 code/01_class_distribution.py 生成类别映射。"
    )

with open(CLASS_INFO_PATH, "r", encoding="utf-8") as f:
    _class_info = json.load(f)

# 训练配置
CNN_CONFIG = {
    "image_size": 150,
    "batch_size": 32,
    "num_epochs": 50,
    "learning_rate": 0.001,
    "num_classes": len(_class_info["class_names"]),
    "num_workers": 0,  # Windows环境建议设为0
    "device": torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    "class_names": _class_info["class_names"],
    "idx_to_chinese": _class_info["idx_to_chinese"]
}

# 数据增强配置（增强版，减少过拟合）
DATA_AUGMENTATION = {
    "train": {
        "resize": (CNN_CONFIG["image_size"] + 32, CNN_CONFIG["image_size"] + 32),  # 先放大，再随机裁剪
        "random_crop": CNN_CONFIG["image_size"],
        "horizontal_flip": True,
        "vertical_flip": True,  # 添加垂直翻转
        "rotation": 1,
        "color_jitter": {
            "brightness": 0.3,  # 增强
            "contrast": 0.3,    # 增强
            "saturation": 0.3,  # 增强
            "hue": 0.15
        },
        "random_erasing": True,  # 随机擦除
        "erasing_prob": 0.5,
        "erasing_scale": (0.02, 0.33)
    },
    "test": {
        "resize": (CNN_CONFIG["image_size"], CNN_CONFIG["image_size"])
    }
}