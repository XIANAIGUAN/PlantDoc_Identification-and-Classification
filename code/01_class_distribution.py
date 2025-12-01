import os
import json
import matplotlib.pyplot as plt
import pandas as pd

# -------------------------- 路径配置（适配你的项目结构） --------------------------
DATA_ROOT = os.path.join("..", "data", "PlantDoc")  # 数据集根目录
TRAIN_DIR = os.path.join(DATA_ROOT, "TRAIN")       # 训练集路径
TEST_DIR = os.path.join(DATA_ROOT, "TEST")         # 测试集路径
RESULTS_DIR = os.path.join("..", "results")        # 结果保存目录
os.makedirs(RESULTS_DIR, exist_ok=True)
# ----------------------------------------------------------------------------------

# 类别映射
CLASS_MAPPING = {
    "apple leaf": "苹果叶 (健康)",
    "apple rust leaf": "苹果锈病叶",
    "Apple Scab Leaf": "苹果黑星病叶",
    "bell pepper leaf": "甜椒叶 (健康)",
    "bell pepper leaf spot": "甜椒叶斑病",
    "blueberry leaf": "蓝莓叶 (健康)",
    "cherry leaf": "樱桃叶 (健康)",
    "Corn Gray leaf spot": "玉米灰叶斑病",
    "corn rust leaf": "玉米锈病叶",
    "grape leaf": "葡萄叶 (健康)",
    "grape leaf black rot": "葡萄黑腐病",
    "leaf blight of corn": "玉米叶枯病",
    "peach leaf": "桃叶 (健康)",
    "Potato leaf early blight": "马铃薯早疫病叶",
    "Potato leaf late blight": "马铃薯晚疫病叶",
    "raspberry leaf": "覆盆子叶 (健康)",
    "soyabean leaf": "大豆叶 (健康)",
    "Squash Powdery mildew leaf": "西葫芦/南瓜白粉病叶",
    "strawberry leaf": "草莓叶 (健康)",
    "Tomato Early blight leaf": "番茄早疫病叶",
    "tomato leaf": "番茄叶 (健康)",
    "tomato leaf bacterial spot": "番茄叶细菌性斑点病",
    "tomato leaf late blight": "番茄晚疫病叶",
    "tomato leaf mosaic virus": "番茄叶花叶病毒病",
    "tomato leaf yellow virus": "番茄叶黄化病毒病",
    "tomato mold leaf": "番茄叶霉病",
    "Tomato Septoria leaf spot": "番茄叶斑病"
}

# 统计单个目录的类别数量（严格匹配你的文件夹名）
def count_classes(data_dir):
    # 获取所有类别（你的文件夹名，不区分大小写但严格匹配拼写）
    classes = [cls for cls in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, cls))]
    # 过滤掉不在映射表中的文件夹（避免错误）
    valid_classes = [cls for cls in classes if cls in CLASS_MAPPING]
    # 检查是否有缺失的类别
    missing_classes = [cls for cls in classes if cls not in CLASS_MAPPING]
    if missing_classes:
        print(f"警告：以下文件夹未在类别映射中，请检查：{missing_classes}")
    valid_classes.sort()  # 固定顺序
    counts = {cls: len([f for f in os.listdir(os.path.join(data_dir, cls))
                       if f.lower().endswith((".jpg", ".jpeg", ".png"))])
              for cls in valid_classes}
    return valid_classes, counts

# 统计训练集和测试集
train_classes, train_counts = count_classes(TRAIN_DIR)
test_classes, test_counts = count_classes(TEST_DIR)

# 验证类别一致性
assert train_classes == test_classes, "训练集和测试集的类别文件夹不一致！"
classes = train_classes

# 生成英文表头的统计表格
df = pd.DataFrame({
    "English Class": classes,  # 英文类别名（你的文件夹名）
    "Chinese Class": [CLASS_MAPPING[cls] for cls in classes],  # 中文名称
    "Train Count": [train_counts[cls] for cls in classes],     # 训练集数量
    "Test Count": [test_counts[cls] for cls in classes],       # 测试集数量
    "Total Count": [train_counts[cls] + test_counts[cls] for cls in classes]  # 总数量
})

# 保存统计表格（英文表头）
df.to_csv(os.path.join(RESULTS_DIR, "class_distribution.csv"), index=False, encoding="utf-8-sig")
print(f"类别分布表格已保存至：{os.path.join(RESULTS_DIR, 'class_distribution.csv')}")

# 绘制柱状图（保留中文类别便于报告阅读）
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12, 10))
x = range(len(classes))
width = 0.35

# 绘制训练集和测试集柱状图
ax.barh([i - width/2 for i in x], df["Train Count"], width, label="Train Set", color="#2a9d8f")
ax.barh([i + width/2 for i in x], df["Test Count"], width, label="Test Set", color="#e76f51")

# 标签和标题（中英文结合，便于报告）
ax.set_yticks(x)
ax.set_yticklabels(df["Chinese Class"], fontsize=9)  # 中文类别名（直观）
ax.set_xlabel("Number of Images", fontsize=12)       # 英文x轴
ax.set_title("PlantDoc Dataset Class Distribution", fontsize=14, pad=20)  # 英文标题
ax.legend(fontsize=10)

# 标注数量
def add_label(bars):
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2,
                f"{int(width)}", va="center", fontsize=8)

add_label(ax.containers[0])  # 训练集
add_label(ax.containers[1])  # 测试集

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "class_distribution.png"), dpi=300, bbox_inches="tight")
plt.show()
print(f"类别分布柱状图已保存至：{os.path.join(RESULTS_DIR, 'class_distribution.png')}")

# 保存类别映射（用于后续模型训练，键为你的文件夹名）
class_info = {
    "class_names": classes,  # 你的文件夹名（英文）
    "class_to_idx": {cls: idx for idx, cls in enumerate(classes)},  # 类别→索引
    "idx_to_chinese": {idx: CLASS_MAPPING[cls] for idx, cls in enumerate(classes)}
}
with open(os.path.join(RESULTS_DIR, "class_info.json"), "w", encoding="utf-8") as f:
    json.dump(class_info, f, ensure_ascii=False, indent=2)
print(f"类别映射信息已保存至：{os.path.join(RESULTS_DIR, 'class_info.json')}")