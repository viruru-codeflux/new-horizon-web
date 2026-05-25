"""
DermAI — Custom Loss Functions
Focal, multi-task, label smoothing, supervised contrastive, and loss management.

Mathematical formulations in docstrings.

Usage:
    from src.training.losses import LossManager

    loss_mgr = LossManager.from_config(config)
    total_loss, breakdown = loss_mgr.compute(outputs, labels)
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dermai.training.losses")


# ============================================================
# 1. Focal Loss
# ============================================================

class FocalLoss(nn.Module):
    r"""Focal Loss for handling class imbalance.

    Focal Loss down-weights well-classified examples and focuses
    on hard, misclassified ones.

    .. math::
        FL(p_t) = -\alpha_t \cdot (1 - p_t)^{\gamma} \cdot \log(p_t)

    where:
        - p_t = softmax probability of the correct class
        - α_t = per-class weight (handles class frequency imbalance)
        - γ = focusing parameter (γ=0 → standard CE; γ=2 → recommended)

    Reference: Lin et al. (2017) — "Focal Loss for Dense Object Detection"

    Args:
        alpha: Per-class weight tensor of shape (num_classes,).
            If None, all classes are equally weighted.
        gamma: Focusing parameter. Higher → more focus on hard examples.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits (B, C).
            targets: Ground truth class indices (B,).

        Returns:
            Focal loss scalar (if reduction='mean' or 'sum').
        """
        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Gather probabilities for correct class: p_t
        targets_one_hot = F.one_hot(targets, num_classes).float()
        p_t = (probs * targets_one_hot).sum(dim=1)  # (B,)
        log_p_t = (log_probs * targets_one_hot).sum(dim=1)  # (B,)

        # Focal modulation: (1 - p_t)^gamma
        focal_weight = (1 - p_t) ** self.gamma

        # Per-class alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_weight = alpha_t * focal_weight

        # FL = -alpha_t * (1 - p_t)^gamma * log(p_t)
        loss = -focal_weight * log_p_t

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ============================================================
# 2. Dice Loss (for segmentation)
# ============================================================

class DiceLoss(nn.Module):
    r"""Dice Loss for binary segmentation.

    .. math::
        DL = 1 - \frac{2 |P \cap G| + \epsilon}{|P| + |G| + \epsilon}

    where P = predicted mask, G = ground truth mask.

    Args:
        smooth: Smoothing constant to prevent division by zero.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds: Predicted probabilities (B, 1, H, W) in [0, 1].
            targets: Ground truth masks (B, 1, H, W) in {0, 1}.
        """
        preds = preds.contiguous().view(-1)
        targets = targets.contiguous().view(-1).float()

        intersection = (preds * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            preds.sum() + targets.sum() + self.smooth
        )
        return 1 - dice


# ============================================================
# 3. Multi-Task Loss with Uncertainty Weighting
# ============================================================

class MultiTaskLoss(nn.Module):
    r"""Multi-task loss with automatic task-uncertainty weighting.

    Uses the homoscedastic uncertainty method from Kendall et al. (2018)
    to learn optimal task weights during training:

    .. math::
        L_{total} = \sum_i \frac{1}{2\sigma_i^2} L_i + \log(\sigma_i)

    where σ_i are learnable per-task uncertainty parameters.
    Higher uncertainty → lower weight for that task.

    Reference: Kendall, Gal, Cipolla (2018) — "Multi-Task Learning Using
    Uncertainty to Weigh Losses for Scene Geometry and Semantics"

    Args:
        lambda_class: Initial weight for disease classification loss.
        lambda_attr: Initial weight for attribute prediction loss.
        lambda_seg: Initial weight for segmentation loss.
        lambda_tone: Initial weight for Fitzpatrick prediction loss.
        use_uncertainty: If True, learn task weights via log_sigma².
        num_classes: Number of disease classes.
    """

    def __init__(
        self,
        lambda_class: float = 1.0,
        lambda_attr: float = 0.3,
        lambda_seg: float = 0.2,
        lambda_tone: float = 0.1,
        use_uncertainty: bool = True,
        num_classes: int = 24,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()

        self.initial_lambdas = {
            "class": lambda_class,
            "attr": lambda_attr,
            "seg": lambda_seg,
            "tone": lambda_tone,
        }

        self.use_uncertainty = use_uncertainty

        # Learnable log(σ²) per task (initialized to 0 → σ=1)
        if use_uncertainty:
            self.log_sigma_sq = nn.ParameterDict({
                "class": nn.Parameter(torch.zeros(1)),
                "attr": nn.Parameter(torch.zeros(1)),
                "seg": nn.Parameter(torch.zeros(1)),
                "tone": nn.Parameter(torch.zeros(1)),
            })

        # Individual task losses
        self.class_loss = FocalLoss(gamma=focal_gamma)
        self.attr_loss = nn.BCEWithLogitsLoss()
        self.seg_loss = DiceLoss()
        self.tone_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(
        self,
        disease_logits: torch.Tensor,
        attr_logits: Optional[torch.Tensor],
        seg_logits: Optional[torch.Tensor],
        tone_logits: Optional[torch.Tensor],
        disease_labels: torch.Tensor,
        attr_labels: Optional[torch.Tensor] = None,
        seg_masks: Optional[torch.Tensor] = None,
        tone_labels: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute multi-task loss.

        Missing tasks (None inputs) are skipped.

        Returns:
            (total_loss, loss_breakdown_dict)
        """
        breakdown = {}
        total = torch.tensor(0.0, device=disease_logits.device, requires_grad=True)

        # --- Disease classification (always present) ---
        l_class = self.class_loss(disease_logits, disease_labels)
        breakdown["loss_class"] = l_class.item()
        total = total + self._weight_loss(l_class, "class")

        # --- Attribute prediction ---
        if attr_logits is not None and attr_labels is not None:
            l_attr = self.attr_loss(attr_logits, attr_labels.float())
            breakdown["loss_attr"] = l_attr.item()
            total = total + self._weight_loss(l_attr, "attr")

        # --- Segmentation ---
        if seg_logits is not None and seg_masks is not None:
            l_seg = self.seg_loss(seg_logits, seg_masks)
            breakdown["loss_seg"] = l_seg.item()
            total = total + self._weight_loss(l_seg, "seg")

        # --- Fitzpatrick skin tone ---
        if tone_logits is not None and tone_labels is not None:
            l_tone = self.tone_loss(tone_logits, tone_labels)
            breakdown["loss_tone"] = l_tone.item()
            total = total + self._weight_loss(l_tone, "tone")

        breakdown["loss_total"] = total.item()

        # Log effective weights if using uncertainty
        if self.use_uncertainty:
            for task, param in self.log_sigma_sq.items():
                sigma = torch.exp(param * 0.5)
                breakdown[f"sigma_{task}"] = sigma.item()

        return total, breakdown

    def _weight_loss(self, loss: torch.Tensor, task: str) -> torch.Tensor:
        """Apply task weighting (uncertainty or fixed)."""
        if self.use_uncertainty:
            log_s = self.log_sigma_sq[task]
            # L_weighted = (1 / 2σ²) * L + log(σ) = (1/2) * exp(-log_σ²) * L + (1/2) * log_σ²
            return 0.5 * torch.exp(-log_s) * loss + 0.5 * log_s
        else:
            return self.initial_lambdas[task] * loss


# ============================================================
# 4. Label Smoothing Cross-Entropy
# ============================================================

class LabelSmoothingCrossEntropy(nn.Module):
    r"""Cross-entropy with label smoothing for noisy medical labels.

    Instead of hard targets (one-hot), uses softened targets:

    .. math::
        y_{smooth} = (1 - \epsilon) \cdot y_{one\_hot} + \frac{\epsilon}{C}

    Then computes: L = -sum(y_smooth * log_softmax(logits))

    This prevents the model from becoming over-confident on potentially
    noisy annotations (common in medical datasets with inter-rater disagreement).

    Args:
        smoothing: Label smoothing factor ε ∈ [0, 1). 0 = no smoothing.
        reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(self, smoothing: float = 0.1, reduction: str = "mean") -> None:
        super().__init__()
        assert 0 <= smoothing < 1, "smoothing must be in [0, 1)"
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) predicted logits.
            targets: (B,) ground truth class indices.
        """
        num_classes = logits.size(1)
        log_probs = F.log_softmax(logits, dim=1)

        # Smooth targets
        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / num_classes)
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing + self.smoothing / num_classes)

        loss = -(smooth_targets * log_probs).sum(dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


# ============================================================
# 5. Supervised Contrastive Loss
# ============================================================

class SupConLoss(nn.Module):
    r"""Supervised Contrastive Loss.

    Pulls together features of the same class and pushes apart features
    of different classes in the embedding space.

    .. math::
        L_{SupCon} = -\sum_{i} \frac{1}{|P(i)|} \sum_{p \in P(i)}
            \log \frac{\exp(z_i \cdot z_p / \tau)}{\sum_{a \neq i} \exp(z_i \cdot z_a / \tau)}

    where P(i) = set of positives (same class), τ = temperature.

    Reference: Khosla et al. (2020) — "Supervised Contrastive Learning"

    Args:
        temperature: Scaling temperature τ.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: L2-normalized feature vectors (B, D).
            labels: Class labels (B,).
        """
        device = features.device
        batch_size = features.size(0)

        # L2 normalize
        features = F.normalize(features, dim=1)

        # Similarity matrix: (B, B)
        similarity = torch.mm(features, features.t()) / self.temperature

        # Mask for positives (same class, excluding self)
        labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)  # (B, B)
        self_mask = ~torch.eye(batch_size, dtype=torch.bool, device=device)
        positive_mask = labels_eq & self_mask

        # Count positives per sample
        num_positives = positive_mask.sum(dim=1).float().clamp(min=1)

        # Numerical stability: subtract max
        logits_max, _ = similarity.max(dim=1, keepdim=True)
        similarity = similarity - logits_max.detach()

        # Denominator: exp(sim) for all non-self pairs
        exp_sim = torch.exp(similarity) * self_mask.float()
        log_prob = similarity - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # SupCon loss: mean log-prob of positives
        mean_log_prob = (positive_mask.float() * log_prob).sum(dim=1) / num_positives
        loss = -mean_log_prob.mean()

        return loss


# ============================================================
# 6. Loss Manager
# ============================================================

class LossManager:
    """Centralized loss computation and logging.

    Holds all loss functions, computes total loss, and supports
    step-based scheduling of loss weights.

    Args:
        config: Dict with loss hyperparameters.
    """

    def __init__(
        self,
        num_classes: int = 24,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
        lambda_class: float = 1.0,
        lambda_attr: float = 0.3,
        lambda_seg: float = 0.2,
        lambda_tone: float = 0.1,
        lambda_contrastive: float = 0.05,
        use_uncertainty: bool = True,
        contrastive_temperature: float = 0.07,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        self.multi_task = MultiTaskLoss(
            lambda_class=lambda_class,
            lambda_attr=lambda_attr,
            lambda_seg=lambda_seg,
            lambda_tone=lambda_tone,
            use_uncertainty=use_uncertainty,
            num_classes=num_classes,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing,
        )

        if class_weights is not None:
            self.multi_task.class_loss = FocalLoss(
                alpha=class_weights, gamma=focal_gamma
            )

        self.contrastive = SupConLoss(temperature=contrastive_temperature)
        self.lambda_contrastive = lambda_contrastive

        self._current_epoch = 0
        self._warmup_epochs = 5

    def compute(
        self,
        outputs: dict[str, torch.Tensor],
        labels: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute all losses.

        Args:
            outputs: Dict with 'disease', 'attributes', 'segmentation',
                     'fitzpatrick', 'features'.
            labels: Dict with 'disease', 'attributes', 'segmentation',
                    'fitzpatrick'.

        Returns:
            (total_loss, breakdown_dict)
        """
        total, breakdown = self.multi_task(
            disease_logits=outputs["disease"],
            attr_logits=outputs.get("attributes"),
            seg_logits=outputs.get("segmentation"),
            tone_logits=outputs.get("fitzpatrick"),
            disease_labels=labels["disease"],
            attr_labels=labels.get("attributes"),
            seg_masks=labels.get("segmentation"),
            tone_labels=labels.get("fitzpatrick"),
        )

        # Contrastive loss (if features provided)
        if "features" in outputs and self.lambda_contrastive > 0:
            con_loss = self.contrastive(outputs["features"], labels["disease"])
            breakdown["loss_contrastive"] = con_loss.item()
            total = total + self.lambda_contrastive * con_loss

        breakdown["loss_total"] = total.item()
        return total, breakdown

    def set_epoch(self, epoch: int) -> None:
        """Update epoch for scheduling."""
        self._current_epoch = epoch

        # Increase attribute weight after warmup
        if epoch >= self._warmup_epochs and not self.multi_task.use_uncertainty:
            self.multi_task.initial_lambdas["attr"] = min(
                0.5, self.multi_task.initial_lambdas["attr"] * 1.1
            )

    def parameters(self):
        """Return learnable parameters (uncertainty weights)."""
        if self.multi_task.use_uncertainty:
            return self.multi_task.log_sigma_sq.parameters()
        return iter([])

    @classmethod
    def from_config(cls, config: dict) -> "LossManager":
        """Create LossManager from config dict."""
        loss_cfg = config.get("loss", config)
        return cls(
            num_classes=loss_cfg.get("num_classes", 24),
            focal_gamma=loss_cfg.get("focal_gamma", 2.0),
            label_smoothing=loss_cfg.get("label_smoothing", 0.1),
            lambda_class=loss_cfg.get("lambda_class", 1.0),
            lambda_attr=loss_cfg.get("lambda_attr", 0.3),
            lambda_seg=loss_cfg.get("lambda_seg", 0.2),
            lambda_tone=loss_cfg.get("lambda_tone", 0.1),
            lambda_contrastive=loss_cfg.get("lambda_contrastive", 0.05),
            use_uncertainty=loss_cfg.get("use_uncertainty", True),
        )
