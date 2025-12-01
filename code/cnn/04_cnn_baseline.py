import os
import sys
import time
import json
import numpy as np

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

# 添加路径
sys.path.append('..')
sys.path.append('../utils')

# 导入自定义模块
from cnn_models import create_model, SimpleCNN
from training_utils import (
    save_training_curves,
    TrainingLogger,
    EarlyStopping,
    save_model,
    plot_confusion_matrix,
    calculate_metrics,
)
from config import (
    CNN_CONFIG,
    DATA_PATHS,
    RESULT_PATHS,
    DATA_AUGMENTATION,
    CLASS_DISTRIBUTION_PATH,
)

FAILURE_ANALYSIS_PAIRS = [
    ("tomato leaf late blight", "Tomato Septoria leaf spot")
]


class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失"""

    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred, target):
        log_prob = F.log_softmax(pred, dim=-1)
        nll_loss = -log_prob.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -log_prob.mean(dim=-1)
        loss = (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


def mixup_data(x, y, alpha=0.2):
    """MixUp数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp损失计算"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class AccuracyEarlyStopping:
    """基于准确率的早停策略"""

    def __init__(self, patience=7, min_delta=0.5):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_accuracy = 0.0
        self.early_stop = False

    def __call__(self, val_accuracy):
        if val_accuracy > self.best_accuracy + self.min_delta:
            self.best_accuracy = val_accuracy
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def create_model_with_dropout(model_name, num_classes, pretrained=True, dropout_rate=0.5):
    """创建带Dropout的模型"""
    if model_name == 'resnet18':
        import torchvision.models as models
        model = models.resnet18(pretrained=pretrained)
        # 在最后全连接层前添加Dropout
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == 'simple_cnn':
        model = SimpleCNN(num_classes=num_classes)
        # 在SimpleCNN的最后添加Dropout
        if hasattr(model, 'classifier'):
            original_layer = model.classifier
            if isinstance(original_layer, nn.Linear):
                model.classifier = nn.Sequential(
                    nn.Dropout(dropout_rate),
                    nn.Linear(original_layer.in_features, num_classes)
                )
    else:
        model = create_model(model_name, num_classes, pretrained)

    return model


def get_config_snapshot():
    """生成可序列化的配置快照，便于在summary中保存"""
    snapshot = {}
    for key, value in CNN_CONFIG.items():
        if isinstance(value, torch.device):
            snapshot[key] = str(value)
        elif isinstance(value, (list, dict, str, int, float, bool)) or value is None:
            snapshot[key] = value
        else:
            snapshot[key] = str(value)
    return snapshot


def load_class_counts(csv_path, class_names):
    """从class_distribution.csv加载训练集样本数量"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"未找到 {csv_path}，请先运行 code/01_class_distribution.py 生成该文件。"
        )
    df = pd.read_csv(csv_path)
    counts_map = df.set_index("English Class")["Train Count"].to_dict()
    missing = [name for name in class_names if name not in counts_map]
    if missing:
        raise ValueError(f"类别 {missing} 未出现在 class_distribution.csv 中")
    return [counts_map[name] for name in class_names]


def compute_class_weights(class_counts):
    """根据样本数量计算类别权重（样本越少权重越大）"""
    counts_tensor = torch.tensor(class_counts, dtype=torch.float32)
    weights = counts_tensor.sum() / (len(class_counts) * counts_tensor)
    return weights


class PlantDocDataLoader:
    """PlantDoc数据加载器"""

    def __init__(self, train_dir, test_dir, class_names, batch_size=32, num_workers=0, device=torch.device("cpu")):
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.class_names = class_names
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device

    def get_dataloaders(self):
        """获取训练和测试数据加载器"""
        image_size = DATA_AUGMENTATION["train"]["resize"]

        # 构建数据增强（减弱版，帮助模型收敛）
        aug_config = DATA_AUGMENTATION["train"]
        transform_list = [
            transforms.Resize(aug_config.get("resize", image_size)),
        ]

        # 随机裁剪（如果配置了）
        if aug_config.get("random_crop"):
            transform_list.append(transforms.RandomCrop(aug_config["random_crop"]))

        # 水平翻转
        if aug_config.get("horizontal_flip"):
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))

        # 垂直翻转（如果配置了）- 植物图像通常不需要
        if aug_config.get("vertical_flip", False):
            transform_list.append(transforms.RandomVerticalFlip(p=0.3))

        # 旋转（减小角度）
        rotation_angle = min(aug_config.get("rotation", 0), 15)  # 最大15度
        if rotation_angle > 0:
            transform_list.append(transforms.RandomRotation(rotation_angle))

        # 颜色抖动（减弱）
        if aug_config.get("color_jitter"):
            cj = aug_config["color_jitter"]
            transform_list.append(transforms.ColorJitter(
                brightness=cj.get("brightness", 0.2),
                contrast=cj.get("contrast", 0.2),
                saturation=cj.get("saturation", 0.2),
                hue=cj.get("hue", 0.05),
            ))

        # ToTensor和归一化
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # 随机擦除（移除，初期训练干扰大）
        if aug_config.get("random_erasing", False):
            transform_list.append(transforms.RandomErasing(
                p=aug_config.get("erasing_prob", 0.5),
                scale=aug_config.get("erasing_scale", (0.02, 0.33))
            ))

        train_transform = transforms.Compose(transform_list)

        test_transform = transforms.Compose([
            transforms.Resize(DATA_AUGMENTATION["test"]["resize"]),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        try:
            train_dataset = ImageFolder(
                root=self.train_dir,
                transform=train_transform
            )

            test_dataset = ImageFolder(
                root=self.test_dir,
                transform=test_transform
            )

            if train_dataset.classes != self.class_names:
                raise ValueError(
                    "ImageFolder解析的类别顺序与class_info.json不一致，请检查数据文件夹命名。"
                )

            pin_memory = self.device.type == "cuda"

            train_loader = DataLoader(
                train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=pin_memory
            )

            test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=pin_memory
            )

            print(f"训练集: {len(train_dataset)} 张图片, {len(train_dataset.classes)} 个类别")
            print(f"测试集: {len(test_dataset)} 张图片")
            print(f"类别顺序已与 class_info.json 校验一致")

            return train_loader, test_loader, train_dataset.classes

        except Exception as e:
            print(f"数据加载错误: {e}")
            print("请检查数据路径是否正确")
            return None, None, None


class CNNTrainer:
    """CNN训练器（带抗过拟合功能）"""

    def __init__(self, model, device, config, class_weights=None, use_mixup=True):
        self.model = model
        self.device = device
        self.config = config
        self.use_mixup = use_mixup

        # 使用标签平滑损失
        self.criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        # 如果需要加权损失，可以这样组合：
        # self.criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    def train_epoch(self, train_loader, optimizer, epoch):
        """训练一个epoch（带MixUp和梯度裁剪）"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} Training')
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            # MixUp数据增强（降低使用频率，减少训练/验证分布差异）
            if self.use_mixup and np.random.random() < 0.5:  # 50%概率使用MixUp（从80%降低）
                inputs, targets_a, targets_b, lam = mixup_data(inputs, targets, alpha=0.2)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = mixup_criterion(self.criterion, outputs, targets_a, targets_b, lam)

                # MixUp下的准确率计算（近似）
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += (lam * predicted.eq(targets_a).sum().item() +
                            (1 - lam) * predicted.eq(targets_b).sum().item())
            else:
                # 普通训练
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                # 普通准确率计算
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{running_loss / (batch_idx + 1):.3f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self, test_loader):
        """验证模型"""
        self.model.eval()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                test_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()

        test_loss /= len(test_loader)
        test_acc = 100. * correct / total

        return test_loss, test_acc


def evaluate_and_analyze(model, device, test_loader, class_names, result_paths):
    """加载最佳模型后在测试集上评估，并输出混淆矩阵、分类报告、失败案例"""
    best_model_path = os.path.join(result_paths['models'], 'best_cnn_model.pth')
    if not os.path.exists(best_model_path):
        print("未找到最佳模型权重，跳过评估。")
        return None

    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    predictions = []
    true_labels = []
    paths = [p for p, _ in test_loader.dataset.samples]
    path_cursor = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            batch_size = inputs.size(0)
            batch_paths = paths[path_cursor:path_cursor + batch_size]
            path_cursor += batch_size

            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            _, preds = outputs.max(1)

            predictions.extend(preds.cpu().tolist())
            true_labels.extend(targets.cpu().tolist())

    # 混淆矩阵
    cm_path = os.path.join(result_paths['plots'], 'confusion_matrix.png')
    plot_confusion_matrix(true_labels, predictions, class_names, cm_path)

    # 分类报告
    report_df = calculate_metrics(true_labels, predictions, class_names)
    report_path = os.path.join(result_paths['cnn_base'], 'classification_report.csv')
    report_df.to_csv(report_path, encoding='utf-8-sig')

    # 失败案例
    failure_records = []
    idx_to_class = {idx: name for idx, name in enumerate(class_names)}
    for path, true_idx, pred_idx in zip(paths, true_labels, predictions):
        true_name = idx_to_class[true_idx]
        pred_name = idx_to_class[pred_idx]
        for a, b in FAILURE_ANALYSIS_PAIRS:
            if ((true_name.lower() == a.lower() and pred_name.lower() == b.lower()) or
                    (true_name.lower() == b.lower() and pred_name.lower() == a.lower())):
                failure_records.append({
                    'image_path': path,
                    'true_label': true_name,
                    'predicted_label': pred_name
                })
                break

    failure_path = os.path.join(result_paths['cnn_base'], 'failure_cases.csv')
    if failure_records:
        pd.DataFrame(failure_records).to_csv(failure_path, index=False, encoding='utf-8-sig')
        print(f"已保存失败案例 {len(failure_records)} 条 -> {failure_path}")
    else:
        pd.DataFrame(columns=['image_path', 'true_label', 'predicted_label']).to_csv(
            failure_path, index=False, encoding='utf-8-sig'
        )
        print("未检测到设定类别的失败案例，已生成空表。")

    print(f"混淆矩阵保存至：{cm_path}")
    print(f"分类报告保存至：{report_path}")
    return {
        'confusion_matrix_path': cm_path,
        'classification_report_path': report_path,
        'failure_cases_path': failure_path
    }


def main():
    print("=== PlantDoc CNN基线模型训练（抗过拟合版）===")

    # 设备设置
    device = CNN_CONFIG['device']
    print(f"使用设备: {device}")

    # 数据加载
    print("加载数据...")
    data_loader = PlantDocDataLoader(
        train_dir=DATA_PATHS['train'],
        test_dir=DATA_PATHS['test'],
        class_names=CNN_CONFIG["class_names"],
        batch_size=CNN_CONFIG['batch_size'],
        num_workers=CNN_CONFIG['num_workers'],
        device=device
    )

    train_loader, test_loader, class_names = data_loader.get_dataloaders()

    if train_loader is None:
        print("数据加载失败，退出程序")
        return

    # 类别权重
    class_counts = load_class_counts(CLASS_DISTRIBUTION_PATH, class_names)
    class_weights = compute_class_weights(class_counts)
    print("类别权重:", {name: round(weight.item(), 4) for name, weight in zip(class_names, class_weights)})

    # 创建带Dropout的模型
    print("创建模型...")
    model = create_model_with_dropout('resnet18',
                                      num_classes=CNN_CONFIG['num_classes'],
                                      pretrained=True,
                                      dropout_rate=0.5)
    model = model.to(device)

    # 计算参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")

    # 训练设置（稳定配置，减少震荡）
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CNN_CONFIG['learning_rate'],  # 使用配置文件中的学习率（0.001）
        weight_decay=0.05,  # 降低权重衰减（从0.1降到0.05，减少过度正则化）
        betas=(0.9, 0.999)  # 使用标准AdamW的betas（更稳定）
    )

    # 使用更平滑的学习率调度（减少震荡）
    # 方案1：CosineAnnealingLR（推荐，更平滑）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CNN_CONFIG['num_epochs'],
        eta_min=1e-6
    )
    
    # 方案2：如果要用ReduceLROnPlateau，使用更保守的参数
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    #     optimizer,
    #     mode='min',
    #     factor=0.7,  # 更温和的衰减（从0.5改为0.7）
    #     patience=7,  # 更长的耐心（从3改为7，减少频繁调整）
    #     min_lr=1e-6,
    #     verbose=True
    # )

    # 训练器（启用MixUp）
    trainer = CNNTrainer(model, device, CNN_CONFIG,
                         class_weights=class_weights,
                         use_mixup=True)

    # 日志记录
    logger = TrainingLogger(os.path.join(RESULT_PATHS['cnn_base'], 'training_log.csv'))
    # 使用基于验证loss的早停（更稳定）
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)  # 基于loss，更稳定
    # early_stopping = AccuracyEarlyStopping(patience=10, min_delta=0.3)  # 基于准确率

    # 训练记录
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []

    print("开始训练...")
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, CNN_CONFIG['num_epochs'] + 1):
        # 训练
        train_loss, train_acc = trainer.train_epoch(train_loader, optimizer, epoch)

        # 验证
        val_loss, val_acc = trainer.validate(test_loader)

        # 学习率调度
        current_lr = optimizer.param_groups[0]['lr']
        # CosineAnnealingLR不需要传入参数
        scheduler.step()
        # 如果使用ReduceLROnPlateau，取消上面的注释，使用：scheduler.step(val_loss)

        # 记录结果
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        logger.log_epoch(epoch, train_loss, train_acc, val_loss, val_acc, current_lr)

        print(f'Epoch {epoch:3d}/{CNN_CONFIG["num_epochs"]}: '
              f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% | '
              f'LR: {current_lr:.6f}')

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            save_model(
                model, optimizer, epoch, val_acc,
                os.path.join(RESULT_PATHS['models'], 'best_cnn_model.pth')
            )
            print(f"新的最佳模型已保存，准确率: {val_acc:.2f}%")

        # 早停检查（基于验证loss，更稳定）
        early_stopping(val_loss)  # 改为基于loss而不是准确率，减少震荡
        if early_stopping.early_stop:
            print(f"早停触发，在epoch {epoch}停止训练")
            break

    # 训练完成
    training_time = time.time() - start_time
    print(f"\n训练完成! 总时间: {training_time / 60:.2f} 分钟")
    print(f"最佳验证准确率: {best_acc:.2f}%")

    # 保存训练曲线
    save_training_curves(
        train_losses, train_accs, val_losses, val_accs,
        os.path.join(RESULT_PATHS['plots'], 'training_curves.png')
    )

    evaluation_artifacts = evaluate_and_analyze(
        model, device, test_loader, class_names, RESULT_PATHS
    )

    # 保存训练摘要
    summary = {
        'best_accuracy': best_acc,
        'total_training_time': training_time,
        'total_epochs': len(train_losses),
        'model_parameters': total_params,
        'trainable_parameters': trainable_params,
        'final_train_accuracy': train_accs[-1],
        'final_val_accuracy': val_accs[-1],
        'config_snapshot': get_config_snapshot(),
        'evaluation_artifacts': evaluation_artifacts,
        'anti_overfitting_measures': {
            'dropout_rate': 0.5,
            'label_smoothing': 0.1,
            'mixup_alpha': 0.2,
            'gradient_clip': 1.0,
            'weight_decay': 0.1
        }
    }

    with open(os.path.join(RESULT_PATHS['cnn_base'], 'training_summary.json'), 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"\n训练结果已保存到: {RESULT_PATHS['cnn_base']}")
    return summary


if __name__ == "__main__":
    summary = main()