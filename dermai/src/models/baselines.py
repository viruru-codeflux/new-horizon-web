"""
DermAI — Baseline Model Architectures
Unified model factory producing ResNet-50, EfficientNet-B5, ViT-Base, and Swin-Base
baselines with identical interfaces.

All models inherit from BaseModel ABC and provide:
    - forward(x) → (disease_logits, attribute_logits)
    - forward_features(x) → feature_vector
    - freeze_backbone() / unfreeze_all()

Usage:
    from src.models.baselines import ModelFactory

    model = ModelFactory.create_model("efficientnet_b5", num_classes=24)
    disease_logits, attr_logits = model(images)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

import timm
import torch
import torch.nn as nn

logger = logging.getLogger("dermai.models.baselines")

NUM_ATTRIBUTES = 7  # asymmetry, border, color, diameter, elevation, texture, distribution


# ============================================================
# Abstract Base Model
# ============================================================

class BaseModel(ABC, nn.Module):
    """Abstract base class for all DermAI models.

    Every model must implement:
        - forward_features(x) → feature vector
        - get_feature_dim() → int

    Provides concrete utilities:
        - count_parameters()
        - freeze_backbone()
        - unfreeze_all()
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature vector before classification head.

        Args:
            x: Input images (B, C, H, W).

        Returns:
            Feature tensor (B, feature_dim).
        """
        ...

    @abstractmethod
    def get_feature_dim(self) -> int:
        """Return the dimensionality of the feature vector."""
        ...

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters.

        Args:
            trainable_only: If True, count only trainable parameters.

        Returns:
            Number of parameters.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def freeze_backbone(self, num_layers: Optional[int] = None) -> None:
        """Freeze backbone parameters for transfer learning.

        Args:
            num_layers: Number of layers to freeze from the start.
                If None, freezes the entire backbone.
        """
        if not hasattr(self, "backbone"):
            logger.warning("No 'backbone' attribute found.")
            return

        params = list(self.backbone.parameters())
        freeze_count = num_layers if num_layers is not None else len(params)
        freeze_count = min(freeze_count, len(params))

        for i, param in enumerate(params):
            if i < freeze_count:
                param.requires_grad = False

        frozen = sum(1 for p in self.backbone.parameters() if not p.requires_grad)
        total = sum(1 for _ in self.backbone.parameters())
        logger.info(f"Frozen {frozen}/{total} backbone parameters")

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen")


# ============================================================
# Classification Head (shared)
# ============================================================

class ClassificationHead(nn.Module):
    """Multi-layer classification head.

    Architecture: feature_dim → 1024 → ReLU → Drop → 512 → ReLU → Drop → num_classes
    """

    def __init__(self, feature_dim: int, num_classes: int, dropout1: float = 0.3, dropout2: float = 0.2) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout1),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class AttributeHead(nn.Module):
    """Auxiliary head for lesion attribute prediction.

    Predicts 7 attributes: asymmetry, border, color, diameter, elevation, texture, distribution.
    """

    def __init__(self, feature_dim: int, num_attributes: int = NUM_ATTRIBUTES) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_attributes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ============================================================
# 1. ResNet-50 Baseline
# ============================================================

class ResNet50Baseline(BaseModel):
    """ResNet-50 baseline with pretrained ImageNet weights.

    Feature dim: 2048.
    """

    def __init__(self, num_classes: int = 24, pretrained: bool = True, **kwargs) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "resnet50", pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        self._feature_dim = 2048

        self.disease_head = ClassificationHead(self._feature_dim, num_classes)
        self.attribute_head = AttributeHead(self._feature_dim)

    def get_feature_dim(self) -> int:
        return self._feature_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits


# ============================================================
# 2. EfficientNet-B5 Baseline
# ============================================================

class EfficientNetB5Baseline(BaseModel):
    """EfficientNet-B5 baseline with pretrained ImageNet weights.

    Feature dim: 2048.
    """

    def __init__(self, num_classes: int = 24, pretrained: bool = True, **kwargs) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b5", pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        self._feature_dim = 2048

        self.disease_head = ClassificationHead(self._feature_dim, num_classes)
        self.attribute_head = AttributeHead(self._feature_dim)

    def get_feature_dim(self) -> int:
        return self._feature_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits


# ============================================================
# 3. ViT-Base Baseline
# ============================================================

class ViTBaseBaseline(BaseModel):
    """Vision Transformer (ViT-Base/16) baseline.

    CLS token used as feature vector. Feature dim: 768.
    Supports 224×224 and 384×384 input.
    """

    def __init__(
        self,
        num_classes: int = 24,
        pretrained: bool = True,
        img_size: int = 224,
        **kwargs,
    ) -> None:
        super().__init__()
        model_name = "vit_base_patch16_224" if img_size <= 224 else "vit_base_patch16_384"
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, img_size=img_size
        )
        self._feature_dim = 768

        self.disease_head = ClassificationHead(self._feature_dim, num_classes)
        self.attribute_head = AttributeHead(self._feature_dim)

    def get_feature_dim(self) -> int:
        return self._feature_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits


# ============================================================
# 4. Swin Transformer Baseline
# ============================================================

class SwinTransformerBaseline(BaseModel):
    """Swin Transformer baseline (Swin-Base).

    Feature dim: 1024.
    """

    def __init__(
        self,
        num_classes: int = 24,
        pretrained: bool = True,
        img_size: int = 224,
        **kwargs,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        self._feature_dim = 1024

        self.disease_head = ClassificationHead(self._feature_dim, num_classes)
        self.attribute_head = AttributeHead(self._feature_dim)

    def get_feature_dim(self) -> int:
        return self._feature_dim

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.forward_features(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits


# ============================================================
# 5. Model Factory
# ============================================================

_MODEL_REGISTRY: dict[str, dict] = {
    "resnet50": {
        "class": ResNet50Baseline,
        "feature_dim": 2048,
        "params_M": 25.6,
        "recommended_lr": 1e-4,
        "recommended_img_size": 224,
    },
    "efficientnet_b5": {
        "class": EfficientNetB5Baseline,
        "feature_dim": 2048,
        "params_M": 30.4,
        "recommended_lr": 5e-5,
        "recommended_img_size": 456,
    },
    "vit_base": {
        "class": ViTBaseBaseline,
        "feature_dim": 768,
        "params_M": 86.6,
        "recommended_lr": 3e-5,
        "recommended_img_size": 384,
    },
    "swin_base": {
        "class": SwinTransformerBaseline,
        "feature_dim": 1024,
        "params_M": 87.8,
        "recommended_lr": 3e-5,
        "recommended_img_size": 224,
    },
}


class ModelFactory:
    """Factory for creating and managing DermAI models."""

    @staticmethod
    def create_model(
        model_name: str,
        num_classes: int = 24,
        pretrained: bool = True,
        img_size: int = 224,
        **kwargs,
    ) -> BaseModel:
        """Create a model by name.

        Args:
            model_name: One of 'resnet50', 'efficientnet_b5', 'vit_base', 'swin_base'.
            num_classes: Number of disease classes.
            pretrained: Use pretrained ImageNet weights.
            img_size: Input image size.

        Returns:
            Instantiated model.
        """
        if model_name not in _MODEL_REGISTRY:
            available = list(_MODEL_REGISTRY.keys())
            raise ValueError(f"Unknown model: {model_name}. Available: {available}")

        model_cls = _MODEL_REGISTRY[model_name]["class"]
        model = model_cls(
            num_classes=num_classes,
            pretrained=pretrained,
            img_size=img_size,
            **kwargs,
        )

        total_params = model.count_parameters(trainable_only=False) / 1e6
        logger.info(f"Created {model_name}: {total_params:.1f}M params, {num_classes} classes")
        return model

    @staticmethod
    def load_model(
        model_name: str,
        checkpoint_path: str,
        num_classes: int = 24,
        map_location: str = "cpu",
        **kwargs,
    ) -> BaseModel:
        """Load a model from checkpoint.

        Args:
            model_name: Model architecture name.
            checkpoint_path: Path to .pth checkpoint file.
            num_classes: Number of disease classes.
            map_location: Device for loading.

        Returns:
            Model with loaded weights.
        """
        model = ModelFactory.create_model(
            model_name, num_classes=num_classes, pretrained=False, **kwargs
        )

        checkpoint = torch.load(checkpoint_path, map_location=map_location)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
        else:
            state_dict = checkpoint

        # Remove 'module.' prefix if saved from DataParallel
        state_dict = {
            k.replace("module.", ""): v for k, v in state_dict.items()
        }

        model.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded {model_name} from {checkpoint_path}")
        return model

    @staticmethod
    def get_model_info(model_name: str) -> dict:
        """Get model architecture information.

        Returns:
            Dict with: params_M, feature_dim, recommended_lr, recommended_img_size.
        """
        if model_name not in _MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")

        info = _MODEL_REGISTRY[model_name].copy()
        info.pop("class", None)
        return info

    @staticmethod
    def list_available_models() -> list[str]:
        """List all available model names."""
        return list(_MODEL_REGISTRY.keys())


# ============================================================
# Model Summary Utility
# ============================================================

def print_model_summary(model: BaseModel, input_size: tuple = (2, 3, 224, 224)) -> None:
    """Print model architecture summary with parameter counts.

    Args:
        model: BaseModel instance.
        input_size: Input tensor shape for verification.
    """
    total = model.count_parameters(trainable_only=False)
    trainable = model.count_parameters(trainable_only=True)

    print("=" * 65)
    print(f"Model: {model.__class__.__name__}")
    print(f"Feature dim: {model.get_feature_dim()}")
    print(f"Total params: {total / 1e6:.2f}M")
    print(f"Trainable params: {trainable / 1e6:.2f}M")
    print(f"Frozen params: {(total - trainable) / 1e6:.2f}M")
    print("-" * 65)

    # Component breakdown
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"  {name:<25} {params / 1e6:>8.2f}M")

    # Shape test
    print("-" * 65)
    try:
        x = torch.randn(*input_size)
        model.eval()
        with torch.no_grad():
            disease, attr = model(x)
        print(f"  Input:    {tuple(x.shape)}")
        print(f"  Disease:  {tuple(disease.shape)}")
        print(f"  Attr:     {tuple(attr.shape)}")
        print("  Shape test: PASSED ✓")
    except Exception as e:
        print(f"  Shape test: FAILED ✗ ({e})")
    print("=" * 65)
