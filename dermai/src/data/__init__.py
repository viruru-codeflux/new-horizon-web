"""DermAI Data Package.

Modules:
    - dataset: PyTorch Dataset classes and DataModule
    - augmentation: Augmentation profiles, CutMix, MixUp, AugmentationFactory
    - sampling: Samplers, DataConfig, DataLoader factory, benchmarks
    - label_mapping: Label taxonomy and medical metadata
"""

__all__ = [
    "dataset",
    "augmentation",
    "sampling",
    "label_mapping",
]
