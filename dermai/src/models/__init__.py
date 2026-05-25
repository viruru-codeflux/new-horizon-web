"""DermAI Models Package.

Modules:
    - baselines: ResNet-50, EfficientNet-B5, ViT-Base, Swin-Base with ModelFactory
    - hybrid: SkinDiseaseHybridModel (CNN-Transformer fusion, primary model)
    - ensemble: Simple, Weighted, Stacked ensemble strategies
    - mobile: MobileViT, EfficientFormer, knowledge distillation, model export
"""

__all__ = [
    "baselines",
    "hybrid",
    "ensemble",
    "mobile",
]
