import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights


class VisionTransformer(nn.Module):
    """Vision Transformer (ViT) 模型包装类"""

    def __init__(self, num_classes=27, pretrained=True, image_size=224, patch_size=16):
        super(VisionTransformer, self).__init__()
        
        if pretrained:
            self.vit = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
        else:
            self.vit = vit_b_16(weights=None)
        
        # 修改分类头
        # 获取原始 heads 的输入维度（兼容不同版本的 torchvision）
        if isinstance(self.vit.heads, nn.Linear):
            in_features = self.vit.heads.in_features
        elif isinstance(self.vit.heads, nn.Sequential):
            # 如果是 Sequential，找到最后一个 Linear 层
            for layer in reversed(self.vit.heads):
                if isinstance(layer, nn.Linear):
                    in_features = layer.in_features
                    break
            else:
                raise ValueError("无法从 heads 中找到 Linear 层")
        else:
            # 尝试直接访问 in_features 属性
            in_features = self.vit.heads.in_features
        
        # 替换分类头，添加Dropout以减少过拟合
        self.vit.heads = nn.Sequential(
            nn.Dropout(0.3),  # 添加Dropout
            nn.Linear(in_features, num_classes)
        )
        
    def forward(self, x):
        return self.vit(x)
    
    def get_attention_weights(self, x):
        """获取注意力权重（用于可视化）"""
        # 注意：torchvision 的 ViT 实现可能不直接暴露注意力权重
        # 这里返回模型输出，实际可视化需要自定义实现
        return self.forward(x)


class SimpleViT(nn.Module):
    """简化的 Vision Transformer（用于实验对比）"""
    
    def __init__(self, num_classes=27, image_size=224, patch_size=16, 
                 embed_dim=768, num_heads=12, num_layers=12, mlp_ratio=4, dropout=0.1):
        super(SimpleViT, self).__init__()
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        
        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Position embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head（添加Dropout以减少过拟合）
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(0.3),  # 添加Dropout
            nn.Linear(embed_dim, num_classes)
        )
        
        # 初始化
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding: [B, 3, H, W] -> [B, num_patches, embed_dim]
        x = self.patch_embed(x)  # [B, embed_dim, H/patch_size, W/patch_size]
        x = x.flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        
        # 添加 class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, embed_dim]
        x = torch.cat([cls_tokens, x], dim=1)  # [B, num_patches+1, embed_dim]
        
        # 添加 position embedding
        x = x + self.pos_embed
        
        # Transformer encoder
        x = self.transformer(x)
        
        # 使用 class token 进行分类
        x = self.norm(x[:, 0])
        # head 现在是 Sequential，包含 Dropout 和 Linear
        x = self.head(x)
        
        return x


def create_model(model_name='vit_b_16', num_classes=27, pretrained=True, **kwargs):
    """创建 Transformer 模型的工厂函数"""
    models_dict = {
        'vit_b_16': lambda: VisionTransformer(
            num_classes=num_classes, 
            pretrained=pretrained,
            image_size=kwargs.get('image_size', 224),
            patch_size=kwargs.get('patch_size', 16)
        ),
        'simple_vit': lambda: SimpleViT(
            num_classes=num_classes,
            image_size=kwargs.get('image_size', 224),
            patch_size=kwargs.get('patch_size', 16),
            embed_dim=kwargs.get('embed_dim', 768),
            num_heads=kwargs.get('num_heads', 12),
            num_layers=kwargs.get('num_layers', 12),
            mlp_ratio=kwargs.get('mlp_ratio', 4),
            dropout=kwargs.get('dropout', 0.1)
        )
    }
    
    if model_name not in models_dict:
        raise ValueError(f"未知模型: {model_name}。可选: {list(models_dict.keys())}")
    
    return models_dict[model_name]()


