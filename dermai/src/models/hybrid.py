"""
DermAI — Hybrid CNN-Transformer Architecture (Primary Model)
Multi-scale fusion of EfficientNet CNN features with Transformer self-attention.

Architecture:
    CNN Branch: EfficientNet-B5 (features_only) → 4 scale feature maps
    Transformer Branch: PatchEmbedding → 6× TransformerEncoderBlock
    Fusion: MultiScaleAttentionFusion (cross-attention across scales)
    Heads: disease (24), attributes (7), fitzpatrick (6), segmentation (1)

Usage:
    from src.models.hybrid import SkinDiseaseHybridModel

    model = SkinDiseaseHybridModel(num_classes=24, img_size=384)
    disease_logits, attr_logits = model(images)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dermai.models.hybrid")


# ============================================================
# Model Config
# ============================================================

@dataclass
class ModelConfig:
    """Hybrid model architecture hyperparameters."""

    num_classes: int = 24
    num_attributes: int = 7
    num_fitzpatrick: int = 6
    img_size: int = 384
    cnn_backbone: str = "efficientnet_b5"
    pretrained: bool = True
    num_transformer_layers: int = 6
    embed_dim: int = 768
    num_heads: int = 12
    mlp_ratio: float = 4.0
    drop_rate: float = 0.1
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    fusion_dim: int = 512
    head_hidden_dim: int = 512

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "ModelConfig":
        """Load config from YAML file."""
        import yaml
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
        model_cfg = data.get("model", data)
        return cls(**{k: v for k, v in model_cfg.items() if k in cls.__dataclass_fields__})


# ============================================================
# 1. Patch Embedding
# ============================================================

class PatchEmbedding(nn.Module):
    """Convert CNN feature map to transformer token sequence.

    Takes (B, C, H, W) spatial features and produces (B, N+1, embed_dim)
    token sequence with learnable positional embeddings and [CLS] token.

    Args:
        in_channels: CNN output channels.
        embed_dim: Transformer embedding dimension.
        max_seq_len: Maximum sequence length for positional embeddings.
    """

    def __init__(self, in_channels: int, embed_dim: int, max_seq_len: int = 1024) -> None:
        super().__init__()
        self.projection = nn.Linear(in_channels, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len + 1, embed_dim) * 0.02)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: CNN feature map (B, C, H, W).

        Returns:
            Token sequence (B, H*W + 1, embed_dim) with CLS token at position 0.
        """
        B, C, H, W = x.shape

        # Flatten spatial → sequence: (B, C, H, W) → (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)

        # Project to embed_dim
        x = self.projection(x)  # (B, H*W, embed_dim)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, H*W + 1, embed_dim)

        # Add positional embedding (interpolate if sequence length differs)
        seq_len = x.size(1)
        if seq_len <= self.pos_embedding.size(1):
            x = x + self.pos_embedding[:, :seq_len, :]
        else:
            pos = F.interpolate(
                self.pos_embedding.transpose(1, 2),
                size=seq_len,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            x = x + pos

        return self.norm(x)


# ============================================================
# 2. Multi-Head Self-Attention
# ============================================================

class MultiHeadSelfAttention(nn.Module):
    """Efficient multi-head self-attention with optional Flash Attention.

    Args:
        embed_dim: Embedding dimension.
        num_heads: Number of attention heads.
        attn_drop: Dropout on attention weights.
        proj_drop: Dropout on output projection.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tokens (B, N, D).
            return_attention: Whether to return attention weights.

        Returns:
            output: (B, N, D).
            attn_weights: (B, heads, N, N) or None.
        """
        B, N, D = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)

        # Try Flash Attention (PyTorch 2.0+)
        attn_weights = None
        try:
            if not return_attention and hasattr(F, "scaled_dot_product_attention"):
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                )
            else:
                raise AttributeError("Use manual attention")
        except (AttributeError, RuntimeError):
            # Manual attention
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn_weights = attn.softmax(dim=-1)
            attn_weights = self.attn_drop(attn_weights)
            out = attn_weights @ v

        out = out.transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        return out, attn_weights


# ============================================================
# 3. Transformer Encoder Block
# ============================================================

class DropPath(nn.Module):
    """Stochastic depth (drop path) regularization."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return x / keep_prob * random_tensor


class TransformerEncoderBlock(nn.Module):
    """Pre-norm Transformer encoder block.

    Architecture:
        LayerNorm → MHSA → DropPath → Residual →
        LayerNorm → FFN → DropPath → Residual

    Args:
        embed_dim: Embedding dimension.
        num_heads: Number of attention heads.
        mlp_ratio: FFN hidden dim multiplier.
        drop: Dropout rate.
        attn_drop: Attention dropout rate.
        drop_path: Stochastic depth rate.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, attn_drop, drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(drop),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Pre-norm MHSA + residual
        attn_out, attn_weights = self.attn(self.norm1(x), return_attention)
        x = x + self.drop_path(attn_out)

        # Pre-norm FFN + residual
        x = x + self.drop_path(self.ffn(self.norm2(x)))

        return x, attn_weights


# ============================================================
# 4. Multi-Scale Attention Fusion
# ============================================================

class MultiScaleAttentionFusion(nn.Module):
    """Fuse CNN multi-scale features with transformer output via cross-attention.

    Takes CNN features at multiple spatial scales and the transformer CLS token,
    projects each to a common dimension, then uses cross-attention where the
    transformer attends to each CNN scale.

    Args:
        cnn_channels: List of channel dims from CNN feature maps.
        transformer_dim: Dimension of transformer CLS token.
        fusion_dim: Common projection dimension.
    """

    def __init__(
        self,
        cnn_channels: list[int],
        transformer_dim: int,
        fusion_dim: int = 512,
    ) -> None:
        super().__init__()
        self.num_scales = len(cnn_channels)
        self.fusion_dim = fusion_dim

        # Project each CNN scale to fusion_dim
        self.cnn_projections = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(ch, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
            )
            for ch in cnn_channels
        ])

        # Project transformer output
        self.trans_projection = nn.Sequential(
            nn.Linear(transformer_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )

        # Cross-attention: transformer query, CNN keys/values
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=fusion_dim,
            num_heads=8,
            batch_first=True,
        )

        # Final fusion
        total_dim = fusion_dim * 2  # cross-attention output + transformer
        self.fusion_head = nn.Sequential(
            nn.Linear(total_dim, fusion_dim * 2),
            nn.LayerNorm(fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
        )

    def forward(
        self,
        cnn_features: list[torch.Tensor],
        transformer_cls: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            cnn_features: List of CNN feature maps [(B, C_i, H_i, W_i), ...].
            transformer_cls: Transformer CLS token (B, transformer_dim).

        Returns:
            Fused feature vector (B, fusion_dim * 2).
        """
        B = transformer_cls.size(0)

        # Project CNN features to common dim
        cnn_tokens = []
        for i, feat in enumerate(cnn_features):
            proj = self.cnn_projections[i](feat)  # (B, fusion_dim)
            cnn_tokens.append(proj)

        # Stack CNN tokens as key/value sequence: (B, num_scales, fusion_dim)
        kv = torch.stack(cnn_tokens, dim=1)

        # Project transformer CLS as query: (B, 1, fusion_dim)
        query = self.trans_projection(transformer_cls).unsqueeze(1)

        # Cross-attention
        attended, _ = self.cross_attn(query, kv, kv)  # (B, 1, fusion_dim)
        attended = attended.squeeze(1)  # (B, fusion_dim)

        # Concatenate and fuse
        fused = torch.cat([attended, self.trans_projection(transformer_cls)], dim=1)
        return self.fusion_head(fused)


# ============================================================
# 5. SkinDiseaseHybridModel (Main)
# ============================================================

class SkinDiseaseHybridModel(nn.Module):
    """Hybrid CNN-Transformer model for skin disease classification.

    Architecture:
        1. CNN Branch: EfficientNet-B5 (features_only) → multi-scale feature maps
        2. Transformer Branch: PatchEmbedding → N × TransformerEncoderBlock
        3. Fusion: MultiScaleAttentionFusion (cross-attention)
        4. Heads: disease, attributes, fitzpatrick, segmentation

    Args:
        config: ModelConfig or individual parameters.
    """

    def __init__(
        self,
        num_classes: int = 24,
        img_size: int = 384,
        cnn_backbone: str = "efficientnet_b5",
        num_transformer_layers: int = 6,
        embed_dim: int = 768,
        num_heads: int = 12,
        pretrained: bool = True,
        config: Optional[ModelConfig] = None,
    ) -> None:
        super().__init__()

        # Use config if provided, else use kwargs
        if config is not None:
            num_classes = config.num_classes
            img_size = config.img_size
            cnn_backbone = config.cnn_backbone
            num_transformer_layers = config.num_transformer_layers
            embed_dim = config.embed_dim
            num_heads = config.num_heads
            pretrained = config.pretrained
            mlp_ratio = config.mlp_ratio
            drop_rate = config.drop_rate
            attn_drop_rate = config.attn_drop_rate
            drop_path_rate = config.drop_path_rate
            fusion_dim = config.fusion_dim
            num_attributes = config.num_attributes
            num_fitzpatrick = config.num_fitzpatrick
        else:
            mlp_ratio = 4.0
            drop_rate = 0.1
            attn_drop_rate = 0.0
            drop_path_rate = 0.1
            fusion_dim = 512
            num_attributes = 7
            num_fitzpatrick = 6

        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # === CNN Branch ===
        self.cnn = timm.create_model(
            cnn_backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),  # 4 scale outputs
        )
        cnn_channels = [info["num_chs"] for info in self.cnn.feature_info.info]

        # === Patch Embedding (from highest-resolution CNN feature) ===
        self.patch_embed = PatchEmbedding(
            in_channels=cnn_channels[-1],
            embed_dim=embed_dim,
        )

        # === Transformer Branch ===
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_transformer_layers)]
        self.transformer_blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
            )
            for i in range(num_transformer_layers)
        ])
        self.transformer_norm = nn.LayerNorm(embed_dim)

        # === Multi-Scale Fusion ===
        self.fusion = MultiScaleAttentionFusion(
            cnn_channels=cnn_channels,
            transformer_dim=embed_dim,
            fusion_dim=fusion_dim,
        )

        fused_dim = fusion_dim * 2

        # === Classification Heads ===
        self.disease_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.3),
            nn.Linear(fused_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

        self.attribute_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_attributes),
        )

        self.fitzpatrick_head = nn.Sequential(
            nn.Linear(fused_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_fitzpatrick),
        )

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(cnn_channels[-1], 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize custom layers with Xavier/Kaiming."""
        for m in [self.disease_head, self.attribute_head, self.fitzpatrick_head]:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> tuple:
        """Forward pass.

        Args:
            x: Input images (B, 3, H, W).
            return_attention: Whether to return attention maps.

        Returns:
            If return_attention=False:
                (disease_logits, attribute_logits)
            If return_attention=True:
                (disease_logits, attribute_logits, attention_maps)
        """
        # CNN branch — multi-scale features
        cnn_features = self.cnn(x)  # List of 4 feature maps

        # Patch embedding from highest-res CNN feature
        tokens = self.patch_embed(cnn_features[-1])  # (B, N+1, embed_dim)

        # Transformer branch
        attention_maps = []
        for block in self.transformer_blocks:
            tokens, attn_w = block(tokens, return_attention=return_attention)
            if attn_w is not None:
                attention_maps.append(attn_w)

        tokens = self.transformer_norm(tokens)
        cls_token = tokens[:, 0]  # CLS token (B, embed_dim)

        # Multi-scale fusion
        fused = self.fusion(cnn_features, cls_token)  # (B, fused_dim)

        # Classification heads
        disease_logits = self.disease_head(fused)
        attr_logits = self.attribute_head(fused)

        if return_attention:
            return disease_logits, attr_logits, attention_maps
        return disease_logits, attr_logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract fused feature vector.

        Returns:
            Feature tensor (B, fused_dim).
        """
        cnn_features = self.cnn(x)
        tokens = self.patch_embed(cnn_features[-1])

        for block in self.transformer_blocks:
            tokens, _ = block(tokens)

        tokens = self.transformer_norm(tokens)
        cls_token = tokens[:, 0]

        return self.fusion(cnn_features, cls_token)

    def forward_all_heads(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward through all heads including fitzpatrick and segmentation.

        Returns:
            Dict with disease, attribute, fitzpatrick, and segmentation predictions.
        """
        cnn_features = self.cnn(x)
        tokens = self.patch_embed(cnn_features[-1])

        for block in self.transformer_blocks:
            tokens, _ = block(tokens)

        tokens = self.transformer_norm(tokens)
        cls_token = tokens[:, 0]
        fused = self.fusion(cnn_features, cls_token)

        return {
            "disease": self.disease_head(fused),
            "attributes": self.attribute_head(fused),
            "fitzpatrick": self.fitzpatrick_head(fused),
            "segmentation": self.segmentation_head(cnn_features[-1]),
        }

    def get_attention_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Extract attention maps from all transformer layers.

        Returns:
            List of attention weight tensors (B, heads, N, N).
        """
        _, _, attention_maps = self.forward(x, return_attention=True)
        return attention_maps

    def get_feature_dim(self) -> int:
        """Return fused feature dimension."""
        return self.fusion.fusion_dim * 2


# ============================================================
# 6. Model Summary
# ============================================================

def print_hybrid_summary(model: SkinDiseaseHybridModel, img_size: int = 384) -> None:
    """Print detailed architecture summary."""
    print("=" * 70)
    print("SkinDiseaseHybridModel — Architecture Summary")
    print("=" * 70)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Component breakdown
    components = {
        "CNN Backbone": model.cnn,
        "Patch Embedding": model.patch_embed,
        "Transformer Blocks": model.transformer_blocks,
        "Multi-Scale Fusion": model.fusion,
        "Disease Head": model.disease_head,
        "Attribute Head": model.attribute_head,
        "Fitzpatrick Head": model.fitzpatrick_head,
        "Segmentation Head": model.segmentation_head,
    }

    for name, module in components.items():
        params = sum(p.numel() for p in module.parameters())
        pct = params / total * 100
        print(f"  {name:<25} {params / 1e6:>8.2f}M  ({pct:>5.1f}%)")

    print("-" * 70)
    print(f"  {'Total':<25} {total / 1e6:>8.2f}M")
    print(f"  {'Trainable':<25} {trainable / 1e6:>8.2f}M")
    print(f"  {'Feature dim':<25} {model.get_feature_dim():>8d}")

    # Shape test
    print("-" * 70)
    try:
        x = torch.randn(2, 3, img_size, img_size)
        model.eval()
        with torch.no_grad():
            outputs = model.forward_all_heads(x)
        print(f"  Input:         {(2, 3, img_size, img_size)}")
        for name, tensor in outputs.items():
            print(f"  {name:<15} {tuple(tensor.shape)}")
        print("  Shape test: PASSED ✓")
    except Exception as e:
        print(f"  Shape test: FAILED ✗ ({e})")
    print("=" * 70)
