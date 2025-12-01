import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 先导入config，再定义消融实验路径（避免路径依赖错误）
from config import (
    TRANSFORMER_CONFIG as CONFIG,
    RESULT_PATHS,
    class_names,
    class_to_idx,
    num_classes,
    DATA_PATHS,
    TRANSFORMER_RESULT_DIR,
    DATA_AUGMENTATION
)
from training_utils import (
    save_training_curves, TrainingLogger,
    calculate_metrics, EarlyStopping, save_model, load_model
)
from transformer_models import create_model

# -------------------------- 消融实验配置（核心新增） --------------------------
# 消融实验结果保存路径（results/transformer_change/logs/ablation_study.csv）
ABLATION_RESULT_PATH = os.path.join(RESULT_PATHS["logs"], "ablation_study.csv")

# 简化版超参数组合（单参数变量，共9组实验）
FIXED_LR = 3e-4          # 测试Batch Size和优化器时固定的学习率
FIXED_BATCH_SIZE = 32    # 测试学习率和优化器时固定的Batch Size
FIXED_OPTIMIZER = "AdamW"# 测试学习率和Batch Size时固定的优化器

# -------------------------- 1. 数据集加载类（保持不变） --------------------------
class PlantDocDataLoader(Dataset):
    def __init__(self, data_type="train"):
        self.data_type = data_type
        self.cache_path = os.path.join(RESULT_PATHS["cache"], f"{data_type}_data.npz")
        self.image_size = CONFIG["image_size"]

        if os.path.exists(self.cache_path):
            print(f"[数据加载] 复用Transformer专属缓存：{self.cache_path}")
            cache_data = np.load(self.cache_path, allow_pickle=True)
            self.images = cache_data["images"]
            self.labels = cache_data["labels"]
            self.num_samples = len(self.images)
            print(f"[缓存加载成功] {data_type}集：{self.num_samples} 张图像")
        else:
            print(f"[数据加载] 未找到缓存，从原始文件夹加载并生成Transformer专属缓存...")
            self.data_dir = DATA_PATHS["train"] if data_type == "train" else DATA_PATHS["test"]
            self.image_paths = []
            for root, _, files in os.walk(self.data_dir):
                for f in files:
                    if f.lower().endswith(('png', 'jpg', 'jpeg', 'bmp')):
                        self.image_paths.append(os.path.join(root, f))
            self.labels = [class_to_idx[os.path.basename(os.path.dirname(p))] for p in self.image_paths]
            self.num_samples = len(self.image_paths)

            self.images = []
            corrupted_imgs = []
            for img_path in tqdm(self.image_paths, desc=f"预处理{data_type}集图像"):
                try:
                    # 读取图像（强制转为3通道RGB，适配Transformer输入）
                    img = Image.open(img_path).convert("RGB")
                    # 统一尺寸（按配置的224x224）
                    img = transforms.Resize((self.image_size, self.image_size))(img)
                    # 归一化到[0,1]，并强制转为float32（关键修复）
                    img = np.array(img, dtype=np.float32) / 255.0
                    self.images.append(img)
                except Exception as e:
                    print(f"\n处理图像 {img_path} 失败：{str(e)}")
                    corrupted_imgs.append(img_path)

            if corrupted_imgs:
                valid_indices = [i for i, path in enumerate(self.image_paths) if path not in corrupted_imgs]
                self.images = [self.images[i] for i in valid_indices]
                self.labels = [self.labels[i] for i in valid_indices]
                self.num_samples = len(self.images)
                corr_log_path = os.path.join(RESULT_PATHS["logs"], f"corrupted_{data_type}_imgs.txt")
                with open(corr_log_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(corrupted_imgs))
                print(f"[数据加载] {len(corrupted_imgs)} 张损坏图像已记录到：{corr_log_path}")

            np.savez_compressed(
                self.cache_path,
                images=self.images,
                labels=np.array(self.labels)
            )
            print(f"[缓存生成成功] 已保存{data_type}集缓存到：{self.cache_path}")

        if self.data_type == "train":
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.Resize(DATA_AUGMENTATION["train"]["resize"]),  # 从配置读取
                transforms.RandomCrop(DATA_AUGMENTATION["train"]["random_crop"]),  # 从配置读取
                transforms.RandomHorizontalFlip(p=0.5 if DATA_AUGMENTATION["train"]["horizontal_flip"] else 0),
                transforms.RandomRotation(DATA_AUGMENTATION["train"]["rotation"]),
                transforms.ColorJitter(
                    brightness=DATA_AUGMENTATION["train"]["color_jitter"]["brightness"],
                    contrast=DATA_AUGMENTATION["train"]["color_jitter"]["contrast"],
                    saturation=DATA_AUGMENTATION["train"]["color_jitter"]["saturation"],
                    hue=DATA_AUGMENTATION["train"]["color_jitter"]["hue"]
                )
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.Resize(DATA_AUGMENTATION["test"]["resize"])  # 仅 resize 和标准化
            ])

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        img = self.images[idx]
        img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, label

# -------------------------- 2. 辅助函数（保持不变） --------------------------
def create_snapshot_dir():
    snapshot_dir = os.path.join(RESULT_PATHS["models"], f"run_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(snapshot_dir, exist_ok=True)
    return snapshot_dir

def calculate_class_weights():
    train_dataset = PlantDocDataLoader(data_type="train")
    class_counts = np.bincount(train_dataset.labels, minlength=num_classes)  # 强制匹配类别数
    # 采用更合理的权重计算方式（避免样本数为0时的除零错误）
    class_weights = torch.FloatTensor(
        np.log1p(num_classes / (class_counts + 1e-6))  # 对数权重缓解极端值
    ).to(CONFIG["device"])
    print(f"[类别权重] 计算完成：{class_weights.tolist()}")
    return class_weights

# -------------------------- 3. 训练器类（保持不变） --------------------------
class TransformerTrainer:
    def __init__(self, model, criterion, optimizer, scheduler, device):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device

    def train_epoch(self, dataloader):
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        pbar = tqdm(dataloader, desc="Training")
        for inputs, targets in pbar:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            _, preds = outputs.max(1)
            total_correct += preds.eq(targets).sum().item()
            total_samples += inputs.size(0)
            pbar.set_postfix({"loss": total_loss / total_samples, "acc": total_correct / total_samples})
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        return avg_loss, avg_acc

    def validate(self, dataloader):
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Validating")
            for inputs, targets in pbar:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
                total_loss += loss.item() * inputs.size(0)
                _, preds = outputs.max(1)
                total_correct += preds.eq(targets).sum().item()
                total_samples += inputs.size(0)
                pbar.set_postfix({"loss": total_loss / total_samples, "acc": total_correct / total_samples})
        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        return avg_loss, avg_acc

# -------------------------- 4. 评估函数（保持不变） --------------------------
def evaluate_and_analyze(model, dataloader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Evaluating"):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

    # -------------------------- 手动绘制混淆矩阵（不依赖training_utils） --------------------------
    cm = confusion_matrix(all_labels, all_preds)
    cm_save_path = os.path.join(RESULT_PATHS["plots"],
                                f"confusion_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")

    # 设置绘图风格
    plt.figure(figsize=(12, 10))
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]  # 支持中文
    plt.rcParams["axes.unicode_minus"] = False

    # 绘制热力图
    sns.heatmap(
        cm,
        annot=True,  # 显示数值
        fmt="d",  # 数值格式为整数
        cmap="Blues",
        xticklabels=class_names,  # x轴标签（类别名称）
        yticklabels=class_names,  # y轴标签（类别名称）
        cbar_kws={"label": "样本数量"}
    )

    # 设置标题和坐标轴标签
    plt.title("混淆矩阵", fontsize=16, fontweight="bold")
    plt.xlabel("预测类别", fontsize=12)
    plt.ylabel("真实类别", fontsize=12)
    plt.xticks(rotation=45, ha="right")  # x轴标签旋转45度，避免重叠
    plt.yticks(rotation=0)

    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(cm_save_path, dpi=300, bbox_inches="tight")
    plt.close()  # 关闭图像，避免内存占用
    print(f"混淆矩阵已保存至：{cm_save_path}")

    # -------------------------- 分类报告生成（保持不变） --------------------------
    report = calculate_metrics(all_labels, all_preds, class_names)
    report_save_path = os.path.join(RESULT_PATHS["logs"],
                                    f"classification_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    report.to_csv(report_save_path, encoding="utf-8-sig", index=False)
    print(f"分类报告已保存至：{report_save_path}")

    # 计算总体准确率
    overall_acc = np.sum(all_preds == all_labels) / len(all_labels)
    print(f"测试集总体准确率：{overall_acc:.4f}")
    return overall_acc, report

# -------------------------- 5. 消融实验核心函数（新增） --------------------------
def train_with_hyperparams(lr, batch_size, optimizer_name):
    """单组超参数训练：接收3个超参数，训练后记录结果"""
    print("="*80)
    print(f"开始消融实验：学习率={lr} | Batch Size={batch_size} | 优化器={optimizer_name}")
    print("="*80)

    # 固定随机种子（保证实验可复现）
    torch.manual_seed(42)
    if CONFIG["device"] == "cuda":
        torch.cuda.manual_seed_all(42)

    # 加载数据集（复用缓存）
    train_dataset = PlantDocDataLoader(data_type="train")
    test_dataset = PlantDocDataLoader(data_type="test")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True
    )

    model_name = "simple_vit"

    # 创建轻量模型（simple_vit，加速训练）
    model = create_model(
        model_name="simple_vit",
        num_classes=CONFIG["num_classes"],
        image_size=CONFIG["image_size"],
        patch_size=CONFIG["patch_size"],
        embed_dim=CONFIG["embed_dim"],
        num_heads=CONFIG["num_heads"],
        num_layers=CONFIG["num_layers"],
        mlp_ratio=CONFIG["mlp_ratio"],
        dropout=CONFIG["dropout"]
    )

    if model_name == "simple_vit":
        total_layers = CONFIG["num_layers"]
        freeze_until = total_layers // 2  # 冻结前一半层
        for i, layer in enumerate(model.transformer.layers):
            if i < freeze_until:
                for param in layer.parameters():
                    param.requires_grad = False
        print(f"[层冻结] 已冻结前 {freeze_until}/{total_layers} 层 Transformer")

    # 损失函数和优化器
    class_weights = calculate_class_weights()
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        # SGD需要更大学习率（放大10倍），否则几乎不收敛
        optimizer = optim.SGD(model.parameters(), lr=lr * 10, momentum=0.9)
    elif optimizer_name == "AdamW":
        optimizer = optim.AdamW(model.parameters(), lr=lr)
    else:
        raise ValueError("优化器仅支持 Adam/SGD/AdamW")

    # 创建当前组实验的专属目录（保存最优模型）
    best_model_dir = os.path.join(RESULT_PATHS["models"], f"lr_{lr}_bs_{batch_size}_opt_{optimizer_name}")
    os.makedirs(best_model_dir, exist_ok=True)
    best_model_path = os.path.join(best_model_dir, "best_model.pth")

    # 学习率调度器和早停
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    early_stopping = EarlyStopping(patience=5)  # 缩短早停，加速训练
    trainer = TransformerTrainer(model, criterion, optimizer, scheduler, CONFIG["device"])

    # 训练循环（固定20个epoch，或早停）
    # 初始化早停时记录最佳值（准确率越大越好）
    best_val_acc = 0.0
    early_stopping_counter = 0  # 早停计数器
    patience = 1

    # 训练循环（固定20个epoch，或早停）
    for epoch in range(1, 21):
        print(f"\nEpoch {epoch}/20")
        train_loss, train_acc = trainer.train_epoch(train_loader)
        val_loss, val_acc = trainer.validate(test_loader)
        scheduler.step()

        # 早停判断（准确率提升则更新最佳值，否则计数）
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stopping_counter = 0  # 重置计数器
            # 保存最优模型的参数
            torch.save(model.state_dict(), best_model_path)
            print(f"✅ 验证准确率提升至：{best_val_acc:.4f}，已保存最优模型")
        else:
            early_stopping_counter += 1  # 计数器+1
            print(f"⚠️  验证准确率未提升，计数器：{early_stopping_counter}/{patience}")

        # 达到早停耐心值，停止训练
        if early_stopping_counter >= patience:
            print(f"早停触发，在Epoch {epoch} 停止训练（连续1个epoch未提升）")
            break

    # 测试集评估时，加载最优模型（而非最后一个epoch的模型）
    print(f"\n加载最优模型（验证准确率：{best_val_acc:.4f}）进行测试集评估")
    model.load_state_dict(torch.load(best_model_path, map_location=CONFIG["device"]))
    test_acc, _ = evaluate_and_analyze(model, test_loader, CONFIG["device"])

    # 记录实验结果（追加到CSV）
    result_df = pd.DataFrame({
        "学习率": [lr],
        "Batch Size": [batch_size],
        "优化器": [optimizer_name],
        "最佳验证准确率": [best_val_acc],
        "测试集准确率": [test_acc],
        "训练时间": [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    })
    if not os.path.exists(ABLATION_RESULT_PATH):
        result_df.to_csv(ABLATION_RESULT_PATH, index=False, encoding="utf-8-sig")
    else:
        result_df.to_csv(ABLATION_RESULT_PATH, index=False, mode="a", header=False, encoding="utf-8-sig")

    print(f"\n✅ 当前组实验完成：测试集准确率={test_acc:.4f}")
    print("="*80 + "\n")
    return test_acc

def plot_ablation_results():
    """绘制3张指定图表：LR-准确率折线图、Batch Size-准确率柱状图、优化器-准确率比较图"""
    df = pd.read_csv(ABLATION_RESULT_PATH)
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]  # 支持中文
    plt.rcParams["axes.unicode_minus"] = False

    # 创建1行3列子图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Transformer超参数消融实验结果（简化版）", fontsize=16, fontweight="bold")

    # -------------------------- 图1：学习率 vs 准确率 折线图 --------------------------
    lr_data = df[df["Batch Size"] == FIXED_BATCH_SIZE]  # 筛选固定Batch Size的数据
    lr_data = lr_data[lr_data["优化器"] == FIXED_OPTIMIZER]  # 筛选固定优化器的数据
    # 按学习率排序（1e-4 → 3e-4 → 1e-3）
    lr_data["学习率"] = pd.Categorical(lr_data["学习率"], categories=[1e-4, 3e-4, 1e-3], ordered=True)
    lr_data = lr_data.sort_values("学习率")
    # 绘制折线图
    axes[0].plot(lr_data["学习率"].astype(str), lr_data["测试集准确率"],
                 marker="o", linewidth=3, markersize=8, color="#2E86AB")
    axes[0].set_xlabel("学习率（LR）", fontsize=12)
    axes[0].set_ylabel("测试集准确率", fontsize=12)
    axes[0].set_title(f"学习率 vs 准确率（Batch={FIXED_BATCH_SIZE}，Opt={FIXED_OPTIMIZER}）", fontsize=11, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    # 标注准确率
    for i, row in lr_data.iterrows():
        axes[0].annotate(f"{row['测试集准确率']:.3f}",
                        xy=(i - lr_data.index.min(), row["测试集准确率"]),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=10)

    # -------------------------- 图2：Batch Size vs 准确率 柱状图 --------------------------
    bs_data = df[df["学习率"] == FIXED_LR]  # 筛选固定学习率的数据
    bs_data = bs_data[bs_data["优化器"] == FIXED_OPTIMIZER]  # 筛选固定优化器的数据
    # 按Batch Size排序（16 → 32 → 64）
    bs_data["Batch Size"] = pd.Categorical(bs_data["Batch Size"], categories=[16, 32, 64], ordered=True)
    bs_data = bs_data.sort_values("Batch Size")
    # 绘制柱状图
    bars = axes[1].bar(bs_data["Batch Size"].astype(str), bs_data["测试集准确率"],
                       color="#A23B72", alpha=0.8, edgecolor="black")
    axes[1].set_xlabel("Batch Size", fontsize=12)
    axes[1].set_ylabel("测试集准确率", fontsize=12)
    axes[1].set_title(f"Batch Size vs 准确率（LR={FIXED_LR}，Opt={FIXED_OPTIMIZER}）", fontsize=11, fontweight="bold")
    axes[1].grid(True, alpha=0.3, axis="y")
    # 标注准确率
    for bar in bars:
        height = bar.get_height()
        axes[1].annotate(f"{height:.3f}",
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=10)

    # -------------------------- 图3：优化器 vs 准确率 柱状图 --------------------------
    opt_data = df[df["学习率"] == FIXED_LR]  # 筛选固定学习率的数据
    opt_data = opt_data[opt_data["Batch Size"] == FIXED_BATCH_SIZE]  # 筛选固定Batch Size的数据
    # 绘制柱状图
    bars = axes[2].bar(opt_data["优化器"], opt_data["测试集准确率"],
                       color="#F18F01", alpha=0.8, edgecolor="black")
    axes[2].set_xlabel("优化器", fontsize=12)
    axes[2].set_ylabel("测试集准确率", fontsize=12)
    axes[2].set_title(f"优化器 vs 准确率（LR={FIXED_LR}，Batch={FIXED_BATCH_SIZE}）", fontsize=11, fontweight="bold")
    axes[2].grid(True, alpha=0.3, axis="y")
    # 标注准确率
    for bar in bars:
        height = bar.get_height()
        axes[2].annotate(f"{height:.3f}",
                        xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=10)

    # 保存图表
    plt.tight_layout()
    plot_save_path = os.path.join(RESULT_PATHS["plots"], "ablation_study_results.png")
    plt.savefig(plot_save_path, dpi=300, bbox_inches="tight")
    plt.show()
    print(f"\n📊 消融实验图表已保存至：{plot_save_path}")

# -------------------------- 6. 消融实验主函数（新增） --------------------------
def ablation_study_main():
    """简化版消融实验：单参数变量，共9组实验"""
    # 1. 测试学习率（固定Batch Size=32，优化器=AdamW）
    print("="*60)
    print("开始第一组实验：测试学习率影响")
    print("="*60)
    for lr in [1e-4, 3e-4, 1e-3]:
        # 跳过已训练的组合
        if os.path.exists(ABLATION_RESULT_PATH):
            existing_df = pd.read_csv(ABLATION_RESULT_PATH)
            if not existing_df[
                (existing_df["学习率"] == lr) &
                (existing_df["Batch Size"] == FIXED_BATCH_SIZE) &
                (existing_df["优化器"] == FIXED_OPTIMIZER)
            ].empty:
                print(f"⚠️  组合（LR={lr}, BS={FIXED_BATCH_SIZE}, Opt={FIXED_OPTIMIZER}）已训练，跳过...")
                continue
        train_with_hyperparams(lr=lr, batch_size=FIXED_BATCH_SIZE, optimizer_name=FIXED_OPTIMIZER)

    # 2. 测试Batch Size（固定学习率=3e-4，优化器=AdamW）
    print("="*60)
    print("开始第二组实验：测试Batch Size影响")
    print("="*60)
    for bs in [16, 32, 64]:
        if os.path.exists(ABLATION_RESULT_PATH):
            existing_df = pd.read_csv(ABLATION_RESULT_PATH)
            if not existing_df[
                (existing_df["学习率"] == FIXED_LR) &
                (existing_df["Batch Size"] == bs) &
                (existing_df["优化器"] == FIXED_OPTIMIZER)
            ].empty:
                print(f"⚠️  组合（LR={FIXED_LR}, BS={bs}, Opt={FIXED_OPTIMIZER}）已训练，跳过...")
                continue
        train_with_hyperparams(lr=FIXED_LR, batch_size=bs, optimizer_name=FIXED_OPTIMIZER)

    # 3. 测试优化器（固定学习率=3e-4，Batch Size=32）
    print("="*60)
    print("开始第三组实验：测试优化器影响")
    print("="*60)
    for opt in ["Adam", "SGD", "AdamW"]:
        if os.path.exists(ABLATION_RESULT_PATH):
            existing_df = pd.read_csv(ABLATION_RESULT_PATH)
            if not existing_df[
                (existing_df["学习率"] == FIXED_LR) &
                (existing_df["Batch Size"] == FIXED_BATCH_SIZE) &
                (existing_df["优化器"] == opt)
            ].empty:
                print(f"⚠️  组合（LR={FIXED_LR}, BS={FIXED_BATCH_SIZE}, Opt={opt}）已训练，跳过...")
                continue
        train_with_hyperparams(lr=FIXED_LR, batch_size=FIXED_BATCH_SIZE, optimizer_name=opt)

    # 所有实验完成后绘制图表
    print("="*60)
    print("所有消融实验完成，开始绘制图表...")
    print("="*60)
    plot_ablation_results()

# -------------------------- 7. 程序入口（修改为执行消融实验） --------------------------
if __name__ == "__main__":
    # 执行简化版超参数消融实验
    ablation_study_main()