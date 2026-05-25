"""
DermAI — Optimizers & Learning Rate Schedulers
Layer-wise LR, WarmupCosine scheduler, gradient management, and TrainingConfig.

Usage:
    from src.training.optimizers import create_optimizer, create_scheduler, TrainingConfig

    config = TrainingConfig(lr=1e-4, optimizer_name='adamw')
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, num_training_steps=10000)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    LambdaLR,
    OneCycleLR,
    ReduceLROnPlateau,
)

logger = logging.getLogger("dermai.training.optimizers")


# ============================================================
# Training Config
# ============================================================

@dataclass
class TrainingConfig:
    """All training hyperparameters with validation."""

    # Optimizer
    optimizer_name: str = "adamw"  # 'adamw', 'sgd', 'lion'
    lr: float = 1e-4
    backbone_lr_multiplier: float = 0.1
    weight_decay: float = 1e-4
    momentum: float = 0.9  # For SGD
    betas: tuple[float, float] = (0.9, 0.999)  # For Adam/AdamW

    # Scheduler
    scheduler_name: str = "cosine_warmup"  # 'cosine_warmup', 'onecycle', 'plateau', 'cosine_restarts'
    warmup_epochs: int = 5
    warmup_steps: int = 0  # If >0, overrides warmup_epochs
    min_lr: float = 1e-7
    T_max: Optional[int] = None  # For cosine; defaults to total epochs
    T_0: int = 10  # For cosine restarts
    T_mult: int = 2  # For cosine restarts
    plateau_patience: int = 5
    plateau_factor: float = 0.5

    # Gradient
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 1

    # Training
    num_epochs: int = 50
    batch_size: int = 32

    # Misc
    compile_model: bool = False  # torch.compile (PyTorch 2.0+)
    mixed_precision: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        assert self.lr > 0, "Learning rate must be positive"
        assert self.optimizer_name in ("adamw", "sgd", "lion"), \
            f"Unknown optimizer: {self.optimizer_name}"
        assert 0 < self.backbone_lr_multiplier <= 1.0

    def validate(self) -> list[str]:
        """Check config for common issues."""
        warnings = []
        if self.lr > 1e-2:
            warnings.append(f"Very high LR ({self.lr}). Consider < 1e-3.")
        if self.num_epochs < 10:
            warnings.append(f"Few epochs ({self.num_epochs}). May underfit.")
        if self.warmup_epochs >= self.num_epochs:
            warnings.append("Warmup >= total epochs. No actual training occurs.")
        return warnings

    def estimated_training_time(
        self,
        num_samples: int,
        batch_size: Optional[int] = None,
        num_epochs: Optional[int] = None,
        sec_per_step: float = 0.3,
    ) -> float:
        """Estimate total training time in hours."""
        bs = batch_size or self.batch_size
        ep = num_epochs or self.num_epochs
        steps_per_epoch = num_samples // bs
        total_steps = steps_per_epoch * ep
        return total_steps * sec_per_step / 3600

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "TrainingConfig":
        import yaml
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        train_cfg = data.get("training", data)
        valid_fields = cls.__dataclass_fields__
        filtered = {k: v for k, v in train_cfg.items() if k in valid_fields}
        return cls(**filtered)


# ============================================================
# 1. Parameter Group Builder
# ============================================================

def get_parameter_groups(
    model: nn.Module,
    base_lr: float,
    backbone_lr_multiplier: float = 0.1,
    weight_decay: float = 1e-4,
    no_decay_keywords: tuple = ("bias", "LayerNorm", "layernorm", "layer_norm", "bn", "BatchNorm"),
) -> list[dict]:
    """Build optimizer parameter groups with layer-wise learning rates.

    Rules:
        - Backbone parameters: lr * backbone_lr_multiplier
        - Head parameters: lr * 1.0
        - No weight decay on biases, LayerNorm, and BatchNorm

    Args:
        model: Neural network.
        base_lr: Base learning rate for head parameters.
        backbone_lr_multiplier: LR multiplier for backbone.
        weight_decay: Weight decay for eligible parameters.
        no_decay_keywords: Parameter name keywords to exclude from decay.

    Returns:
        List of param group dicts for optimizer.
    """
    backbone_decay = []
    backbone_no_decay = []
    head_decay = []
    head_no_decay = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_backbone = "backbone" in name or "cnn" in name or "encoder" in name
        is_no_decay = any(kw in name for kw in no_decay_keywords)

        if is_backbone:
            if is_no_decay:
                backbone_no_decay.append(param)
            else:
                backbone_decay.append(param)
        else:
            if is_no_decay:
                head_no_decay.append(param)
            else:
                head_decay.append(param)

    groups = [
        {
            "params": backbone_decay,
            "lr": base_lr * backbone_lr_multiplier,
            "weight_decay": weight_decay,
            "name": "backbone_decay",
        },
        {
            "params": backbone_no_decay,
            "lr": base_lr * backbone_lr_multiplier,
            "weight_decay": 0.0,
            "name": "backbone_no_decay",
        },
        {
            "params": head_decay,
            "lr": base_lr,
            "weight_decay": weight_decay,
            "name": "head_decay",
        },
        {
            "params": head_no_decay,
            "lr": base_lr,
            "weight_decay": 0.0,
            "name": "head_no_decay",
        },
    ]

    # Filter empty groups
    groups = [g for g in groups if len(g["params"]) > 0]

    for g in groups:
        count = len(g["params"])
        total = sum(p.numel() for p in g["params"])
        logger.info(f"  {g['name']}: {count} params ({total/1e6:.2f}M), lr={g['lr']:.2e}, wd={g['weight_decay']}")

    return groups


# ============================================================
# 2. Optimizer Factory
# ============================================================

def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
) -> torch.optim.Optimizer:
    """Create optimizer with layer-wise learning rates.

    Args:
        model: Neural network.
        config: TrainingConfig.

    Returns:
        Configured optimizer.
    """
    param_groups = get_parameter_groups(
        model,
        base_lr=config.lr,
        backbone_lr_multiplier=config.backbone_lr_multiplier,
        weight_decay=config.weight_decay,
    )

    if config.optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
    elif config.optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            param_groups,
            lr=config.lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=True,
        )
    elif config.optimizer_name == "lion":
        try:
            from lion_pytorch import Lion
            optimizer = Lion(
                param_groups,
                lr=config.lr,
                weight_decay=config.weight_decay,
            )
        except ImportError:
            logger.warning("lion_pytorch not installed. Falling back to AdamW.")
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=config.lr,
                betas=config.betas,
                weight_decay=config.weight_decay,
            )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer_name}")

    logger.info(f"Created {config.optimizer_name} optimizer: lr={config.lr}, wd={config.weight_decay}")
    return optimizer


# ============================================================
# 3. WarmupCosineScheduler
# ============================================================

class WarmupCosineScheduler:
    """Linear warmup followed by cosine annealing.

    LR schedule:
        - Steps [0, warmup_steps): linear warmup from 0 → base_lr
        - Steps [warmup_steps, total_steps]: cosine decay base_lr → min_lr

    Optional: cyclical restarts (SGDR-style).

    Args:
        optimizer: Optimizer.
        warmup_steps: Number of warmup steps.
        total_steps: Total training steps.
        min_lr: Minimum learning rate.
        num_cycles: Number of cosine cycles (1 = no restart).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr: float = 1e-7,
        num_cycles: int = 1,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.num_cycles = num_cycles
        self._step_count = 0

        # Store initial LRs per group
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def get_lr(self, step: Optional[int] = None) -> list[float]:
        """Compute LR at given step."""
        if step is None:
            step = self._step_count

        if step < self.warmup_steps:
            # Linear warmup
            scale = step / max(self.warmup_steps, 1)
            return [base * scale for base in self.base_lrs]

        # Cosine decay
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)

        if self.num_cycles > 1:
            progress = progress * self.num_cycles
            progress = progress - int(progress)

        cosine_scale = 0.5 * (1 + math.cos(math.pi * progress))
        return [
            self.min_lr + (base - self.min_lr) * cosine_scale
            for base in self.base_lrs
        ]

    def step(self) -> None:
        """Advance one step and update optimizer LRs."""
        lrs = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        self._step_count += 1

    def state_dict(self) -> dict:
        return {"step_count": self._step_count}

    def load_state_dict(self, state: dict) -> None:
        self._step_count = state["step_count"]


# ============================================================
# 4. Scheduler Factory
# ============================================================

def create_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    num_training_steps: int,
    num_warmup_steps: Optional[int] = None,
) -> Any:
    """Create learning rate scheduler.

    Args:
        optimizer: Optimizer.
        config: TrainingConfig.
        num_training_steps: Total training steps.
        num_warmup_steps: Override warmup steps (else computed from epochs).

    Returns:
        LR scheduler (or WarmupCosineScheduler).
    """
    warmup = num_warmup_steps or config.warmup_steps
    if warmup == 0 and config.warmup_epochs > 0:
        steps_per_epoch = num_training_steps // max(config.num_epochs, 1)
        warmup = config.warmup_epochs * steps_per_epoch

    name = config.scheduler_name

    if name == "cosine_warmup":
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_steps=warmup,
            total_steps=num_training_steps,
            min_lr=config.min_lr,
        )
    elif name == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=[g["lr"] for g in optimizer.param_groups],
            total_steps=num_training_steps,
            pct_start=warmup / max(num_training_steps, 1),
            anneal_strategy="cos",
        )
    elif name == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.plateau_factor,
            patience=config.plateau_patience,
            min_lr=config.min_lr,
        )
    elif name == "cosine_restarts":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.T_0,
            T_mult=config.T_mult,
            eta_min=config.min_lr,
        )
    else:
        raise ValueError(f"Unknown scheduler: {name}")

    logger.info(f"Created {name} scheduler: warmup={warmup}, total={num_training_steps}")
    return scheduler


# ============================================================
# 5. Gradient Manager
# ============================================================

class GradientManager:
    """Gradient clipping, anomaly detection, and statistics."""

    @staticmethod
    def clip_gradients(
        model: nn.Module,
        max_norm: float = 1.0,
    ) -> float:
        """Clip gradients and return the total norm.

        Args:
            model: Neural network.
            max_norm: Maximum gradient norm.

        Returns:
            Total gradient norm before clipping.
        """
        total_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm
        )
        return float(total_norm)

    @staticmethod
    def detect_gradient_anomaly(model: nn.Module) -> bool:
        """Check for NaN or Inf in gradients.

        Returns:
            True if anomaly detected.
        """
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                    logger.error(f"Gradient anomaly in {name}")
                    return True
        return False

    @staticmethod
    def log_gradient_stats(model: nn.Module) -> dict[str, float]:
        """Compute per-layer gradient norms.

        Returns:
            Dict mapping layer_name → gradient L2 norm.
        """
        stats = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                stats[name] = float(param.grad.data.norm(2))
        return stats
