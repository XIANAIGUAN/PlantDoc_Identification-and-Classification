import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


def save_training_curves(train_losses, train_accs, val_losses, val_accs, save_path):
    """保存训练曲线"""
    plt.figure(figsize=(15, 5))

    # Loss曲线
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    if val_losses:
        plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Accuracy曲线
    plt.subplot(1, 3, 2)
    plt.plot(train_accs, label='Train Accuracy', linewidth=2)
    if val_accs:
        plt.plot(val_accs, label='Val Accuracy', linewidth=2)
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 学习率曲线（如果有）
    if len(train_losses) > 1:
        plt.subplot(1, 3, 3)
        epochs = range(1, len(train_losses) + 1)
        plt.plot(epochs, train_losses, label='Train Loss', alpha=0.7)
        plt.title('Loss Trend')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


class TrainingLogger:
    """训练日志记录器"""

    def __init__(self, log_file):
        self.log_file = log_file
        self.columns = ['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'learning_rate']

        # 初始化CSV文件
        if not os.path.exists(log_file):
            pd.DataFrame(columns=self.columns).to_csv(log_file, index=False)

    def log_epoch(self, epoch, train_loss, train_acc, val_loss, val_acc, lr):
        """记录每个epoch的结果"""
        log_data = {
            'epoch': epoch,
            'train_loss': round(train_loss, 4),
            'train_acc': round(train_acc, 4),
            'val_loss': round(val_loss, 4) if val_loss is not None else None,
            'val_acc': round(val_acc, 4) if val_acc is not None else None,
            'learning_rate': lr
        }

        # 读取现有数据并追加新数据
        if os.path.exists(self.log_file):
            df = pd.read_csv(self.log_file)
        else:
            df = pd.DataFrame(columns=self.columns)

        df = pd.concat([df, pd.DataFrame([log_data])], ignore_index=True)
        df.to_csv(self.log_file, index=False)
        # 强制刷新文件缓冲区
        with open(self.log_file, 'a') as f:
            f.flush()


def plot_confusion_matrix(true_labels, predictions, class_names, save_path):
    """绘制混淆矩阵"""
    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(16, 14))
    
    # 使用中文类别名（如果可用）
    if isinstance(class_names[0], str) and any('\u4e00' <= char <= '\u9fff' for char in str(class_names[0])):
        # 已经是中文
        labels = class_names
    else:
        # 假设是英文，可以在这里添加映射
        labels = class_names

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, 
                annot_kws={'size': 6})
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def calculate_metrics(true_labels, predictions, class_names):
    """计算评估指标"""
    report = classification_report(true_labels, predictions,
                                   target_names=class_names, output_dict=True)

    # 转换为DataFrame便于保存
    report_df = pd.DataFrame(report).transpose()
    return report_df


class EarlyStopping:
    """早停类"""

    def __init__(self, patience=10, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def save_model(model, optimizer, epoch, accuracy, path):
    """保存模型检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy
    }
    torch.save(checkpoint, path)


def load_model(model, optimizer, path):
    """加载模型检查点"""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['accuracy']


