import argparse
import os
import sys
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

sys.path.append("..")

from cnn_models import create_model  # noqa: E402
from config import (  # noqa: E402
    CNN_CONFIG,
    DATA_AUGMENTATION,
    RESULT_PATHS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="可视化CNN中间特征与Grad-CAM，结果输出到 results/cnn_models/visualizations/"
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="待可视化的图片路径（建议来自 PlantDoc 数据集）",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(RESULT_PATHS["models"], "best_cnn_model.pth"),
        help="训练中保存的最佳模型权重（.pth 文件）",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="simple_cnn",
        choices=["simple_cnn", "advanced_cnn", "resnet18", "mobilenet_v2", "efficientnet_b0"],
        help="与训练时一致的模型名称",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default="visualization",
        help="输出文件名前缀，最终会生成 *_feature_maps.png 与 *_gradcam.png",
    )
    return parser.parse_args()


def load_image(image_path: str, image_size: Tuple[int, int]) -> Tuple[torch.Tensor, Image.Image]:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"找不到图片：{image_path}")

    pil_img = Image.open(image_path).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    tensor_img = transform(pil_img).unsqueeze(0)
    return tensor_img, pil_img.resize(image_size)


def load_checkpoint(model: nn.Module, checkpoint_path: str) -> None:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"找不到checkpoint：{checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    print(f"已加载权重：{checkpoint_path}")


def get_last_conv_layer(model: nn.Module) -> nn.Module:
    conv_layers = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            conv_layers.append(module)
    if not conv_layers:
        raise ValueError("模型中未找到卷积层，无法计算Grad-CAM。")
    return conv_layers[-1]


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.forward_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __del__(self):
        self.forward_handle.remove()
        self.backward_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1))

        score = output[:, class_idx]
        score.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=0))

        cam -= cam.min()
        cam /= cam.max() + 1e-8
        return cam.cpu().numpy()


def visualize_feature_maps(feature_maps: torch.Tensor, save_path: str, num_maps: int = 4):
    feature_maps = feature_maps.detach().cpu().numpy()
    channels = min(num_maps, feature_maps.shape[1])

    plt.figure(figsize=(12, 3))
    for idx in range(channels):
        plt.subplot(1, channels, idx + 1)
        fmap = feature_maps[0, idx]
        plt.imshow(fmap, cmap="viridis")
        plt.axis("off")
        plt.title(f"Channel {idx}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"特征图已保存至：{save_path}")


def overlay_gradcam(original_img: Image.Image, cam: np.ndarray, save_path: str):
    cam = np.uint8(255 * cam)
    cam = Image.fromarray(cam).resize(original_img.size, Image.BICUBIC)
    cam = np.array(cam)

    heatmap = plt.get_cmap("jet")(cam / 255.0)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    overlay = (0.5 * np.array(original_img) + 0.5 * heatmap).astype(np.uint8)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(original_img)
    plt.axis("off")
    plt.title("Original")

    plt.subplot(1, 3, 2)
    plt.imshow(cam, cmap="jet")
    plt.axis("off")
    plt.title("Grad-CAM")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.axis("off")
    plt.title("Overlay")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grad-CAM 已保存至：{save_path}")


def main():
    args = parse_args()
    os.makedirs(RESULT_PATHS["visualizations"], exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(args.model_name, num_classes=CNN_CONFIG["num_classes"], pretrained=False)
    model.to(device)
    model.eval()

    load_checkpoint(model, args.checkpoint)

    input_tensor, original_img = load_image(args.image_path, DATA_AUGMENTATION["test"]["resize"])
    input_tensor = input_tensor.to(device)

    target_layer = get_last_conv_layer(model)
    grad_cam = GradCAM(model, target_layer)

    with torch.no_grad():
        output = model(input_tensor)
        predicted_idx = int(output.argmax(dim=1))
        predicted_name = CNN_CONFIG["class_names"][predicted_idx]
        print(f"模型预测：{predicted_name} (index={predicted_idx})")

    # Forward once to collect feature maps（使用最后一个卷积层输出）
    def forward_hook(module, inp, out):
        forward_hook.feature = out

    hook_handle = target_layer.register_forward_hook(forward_hook)
    _ = model(input_tensor)
    hook_handle.remove()
    feature_maps = forward_hook.feature

    cam = grad_cam.generate(input_tensor, predicted_idx)

    feature_map_path = os.path.join(
        RESULT_PATHS["visualizations"], f"{args.output_name}_feature_maps.png"
    )
    gradcam_path = os.path.join(
        RESULT_PATHS["visualizations"], f"{args.output_name}_gradcam.png"
    )

    visualize_feature_maps(feature_maps, feature_map_path)
    overlay_gradcam(original_img, cam, gradcam_path)


if __name__ == "__main__":
    main()



