import torch.nn as nn
import torchvision.models as models


class SimpleCNN(nn.Module):
    """自定义4-5层CNN基线模型"""

    def __init__(self, num_classes=27):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            # 卷积层1: 224x224x3 -> 112x112x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 卷积层2: 112x112x32 -> 56x56x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 卷积层3: 56x56x64 -> 28x28x128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 卷积层4: 28x28x128 -> 14x14x256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 全局平均池化: 14x14x256 -> 1x1x256
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def get_feature_maps(self, x):
        """获取中间特征图用于可视化"""
        features = []
        for layer in self.features:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                features.append(x)
        return features


class AdvancedCNN(nn.Module):
    """更深的CNN模型"""

    def __init__(self, num_classes=27):
        super(AdvancedCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def get_resnet18(num_classes=27, pretrained=True):
    """获取预训练的ResNet18"""
    if pretrained:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    else:
        model = models.resnet18(weights=None)

    # 修改第一层卷积适应小尺寸图像
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # 移除第一个maxpool

    # 修改分类层
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_mobilenet_v2(num_classes=27, pretrained=True):
    """获取预训练的MobileNetV2"""
    if pretrained:
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    else:
        model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def get_efficientnet_b0(num_classes=27, pretrained=True):
    """获取预训练的EfficientNet-B0"""
    if pretrained:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    else:
        model = models.efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


# 模型工厂函数
def create_model(model_name='simple_cnn', num_classes=27, pretrained=True):
    """创建模型工厂"""
    models_dict = {
        'simple_cnn': SimpleCNN,
        'advanced_cnn': AdvancedCNN,
        'resnet18': lambda: get_resnet18(num_classes, pretrained),
        'mobilenet_v2': lambda: get_mobilenet_v2(num_classes, pretrained),
        'efficientnet_b0': lambda: get_efficientnet_b0(num_classes, pretrained)
    }

    if model_name not in models_dict:
        raise ValueError(f"未知模型: {model_name}")

    return models_dict[model_name]()