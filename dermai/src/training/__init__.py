"""DermAI Training Package.

Modules:
    - losses: FocalLoss, MultiTaskLoss, LabelSmoothing, SupConLoss, LossManager
    - optimizers: Optimizer/scheduler factories, WarmupCosine, GradientManager
    - trainer: DermAILightningModule, callbacks (Fairness, GradCAM, Checkpoint)
    - multitask: MultiTaskDataset, MultiTaskLossWithMasking, MultiTaskEvaluator
    - pretraining: MaskedAutoencoder, MAELoss, pretraining_pipeline, TransferUtility
"""

__all__ = [
    "losses",
    "optimizers",
    "trainer",
    "multitask",
    "pretraining",
]
