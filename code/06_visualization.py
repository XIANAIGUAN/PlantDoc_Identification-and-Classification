import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import sys
import json

# 添加父目录到路径，以便导入队友的模块
sys.path.append('../../../..')
from data_utils import PlantDocDataset  # 假设队友已经实现了数据加载


class SimpleCNN(nn.Module):
    """自定义4-5层CNN基线模型"""

    def __init__(self, num_classes=27):
        super(SimpleCNN, self).__init__()
        # 你的CNN模型代码...


def train_cnn_baseline():
    """训练基线CNN模型"""
    # 你的训练代码...


if __name__ == "__main__":
    train_cnn_baseline()