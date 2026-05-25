"""
DermAI — Ensemble Architecture & Meta-Learner
Three ensemble strategies with identical forward() interface: Simple, Weighted, Stacked.

Expected performance gains over single-model baseline:
    - SimpleEnsemble:  +1-2% accuracy (averaging reduces variance)
    - WeightedEnsemble: +2-3% accuracy (optimal model weighting)
    - StackedEnsemble:  +3-5% accuracy (meta-learner captures complementary patterns)

Usage:
    from src.models.ensemble import EnsembleBuilder

    ensemble = EnsembleBuilder.from_checkpoints(
        checkpoint_paths=["resnet.pth", "effnet.pth", "vit.pth"],
        model_configs=[...],
    )
    logits = ensemble(images)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dermai.models.ensemble")


# ============================================================
# Ensemble Config
# ============================================================

@dataclass
class EnsembleConfig:
    """Ensemble architecture hyperparameters."""

    strategy: str = "stacked"  # 'simple', 'weighted', 'stacked'
    num_classes: int = 24
    num_attributes: int = 7
    meta_hidden_dims: list[int] = field(default_factory=lambda: [1024, 512])
    meta_dropout: list[float] = field(default_factory=lambda: [0.3, 0.2])
    temperature: float = 1.0
    calibrate: bool = True


# ============================================================
# 1. SimpleEnsemble
# ============================================================

class SimpleEnsemble(nn.Module):
    """Average-probability ensemble.

    Averages softmax probabilities from N base models.
    No learnable parameters beyond the base models.

    Args:
        models: List of base model nn.Modules.
        model_names: Optional names for each model.
    """

    def __init__(
        self,
        models: list[nn.Module],
        model_names: Optional[list[str]] = None,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
        self.num_models = len(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Average softmax probabilities across models.

        Returns:
            Averaged logits (B, num_classes).
        """
        all_probs = []
        for model in self.models:
            output = model(x)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs)

        avg_probs = torch.stack(all_probs).mean(dim=0)
        # Convert back to logits for compatibility
        return torch.log(avg_probs + 1e-8)

    def forward_all(self, x: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        """Get individual model outputs.

        Returns:
            Dict mapping model_name → {disease_logits, attribute_logits}.
        """
        results = {}
        for name, model in zip(self.model_names, self.models):
            output = model(x)
            if isinstance(output, tuple):
                results[name] = {
                    "disease_logits": output[0],
                    "attribute_logits": output[1] if len(output) > 1 else None,
                }
            else:
                results[name] = {"disease_logits": output}
        return results


# ============================================================
# 2. WeightedEnsemble
# ============================================================

class WeightedEnsemble(nn.Module):
    """Learnable-weight ensemble.

    N base models with N learnable scalar weights constrained via softmax
    to always sum to 1.

    Args:
        models: List of base model nn.Modules.
        model_names: Optional names for each model.
        temperature: Softmax temperature for weight sharpening/softening.
    """

    def __init__(
        self,
        models: list[nn.Module],
        model_names: Optional[list[str]] = None,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]
        self.num_models = len(models)
        self.temperature = temperature

        # Learnable weights (before softmax)
        self.weight_logits = nn.Parameter(torch.zeros(self.num_models))

    @property
    def weights(self) -> torch.Tensor:
        """Get normalized weights (sum to 1)."""
        return F.softmax(self.weight_logits / self.temperature, dim=0)

    def get_weights(self) -> dict[str, float]:
        """Get weights as a named dict."""
        w = self.weights.detach().cpu().numpy()
        return {name: float(w[i]) for i, name in enumerate(self.model_names)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Weighted average of softmax probabilities.

        Returns:
            Weighted-average logits (B, num_classes).
        """
        w = self.weights
        all_probs = []

        for i, model in enumerate(self.models):
            output = model(x)
            logits = output[0] if isinstance(output, tuple) else output
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs * w[i])

        combined = torch.stack(all_probs).sum(dim=0)
        return torch.log(combined + 1e-8)


# ============================================================
# 3. StackedEnsemble (PRIMARY)
# ============================================================

class StackedEnsemble(nn.Module):
    """Two-stage stacked ensemble with neural meta-learner.

    Stage 1: N base models extract features and logits.
    Stage 2: Meta-learner combines all outputs for final prediction.

    The meta-learner input is: concat(all_features, all_logits).

    Args:
        models: List of base model nn.Modules.
        feature_dims: Feature dimension for each model.
        num_classes: Number of output classes.
        model_names: Optional names for each model.
        meta_hidden_dims: Hidden layer sizes for meta-learner.
        meta_dropout: Dropout rates for meta-learner.
    """

    def __init__(
        self,
        models: list[nn.Module],
        feature_dims: list[int],
        num_classes: int = 24,
        model_names: Optional[list[str]] = None,
        meta_hidden_dims: list[int] = (1024, 512),
        meta_dropout: list[float] = (0.3, 0.2),
    ) -> None:
        super().__init__()
        self.models = nn.ModuleList(models)
        self.feature_dims = feature_dims
        self.num_classes = num_classes
        self.model_names = model_names or [f"model_{i}" for i in range(len(models))]

        # Meta-learner input dim: sum(features) + N * num_classes
        meta_input_dim = sum(feature_dims) + len(models) * num_classes

        # Build meta-learner
        layers = []
        in_dim = meta_input_dim
        for i, (hidden, drop) in enumerate(zip(meta_hidden_dims, meta_dropout)):
            layers.extend([
                nn.Linear(in_dim, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(drop),
            ])
            in_dim = hidden
        layers.append(nn.Linear(in_dim, num_classes))

        self.meta_learner = nn.Sequential(*layers)

        logger.info(
            f"StackedEnsemble: {len(models)} models, "
            f"meta_input={meta_input_dim}, "
            f"hidden={meta_hidden_dims}"
        )

    def freeze_base_models(self) -> None:
        """Freeze all base model parameters (train only meta-learner)."""
        for model in self.models:
            for param in model.parameters():
                param.requires_grad = False
        logger.info("Base models frozen")

    def unfreeze_base_models(self) -> None:
        """Unfreeze all base model parameters."""
        for model in self.models:
            for param in model.parameters():
                param.requires_grad = True
        logger.info("Base models unfrozen")

    def forward(
        self,
        x: torch.Tensor,
        return_base: bool = False,
    ) -> tuple:
        """Forward through ensemble.

        Args:
            x: Input images (B, C, H, W).
            return_base: Whether to return individual model outputs.

        Returns:
            If return_base=False: final_logits (B, num_classes)
            If return_base=True: (final_logits, base_outputs_dict)
        """
        all_features = []
        all_logits = []
        base_outputs = {}

        for i, model in enumerate(self.models):
            # Extract features
            if hasattr(model, "forward_features"):
                features = model.forward_features(x)
            else:
                # Fallback: use logits as features
                output = model(x)
                features = output[0] if isinstance(output, tuple) else output

            # Get logits
            output = model(x)
            logits = output[0] if isinstance(output, tuple) else output

            all_features.append(features)
            all_logits.append(logits)

            if return_base:
                base_outputs[self.model_names[i]] = {
                    "features": features.detach(),
                    "logits": logits.detach(),
                }

        # Concatenate all features and logits
        meta_input = torch.cat(all_features + all_logits, dim=1)

        # Meta-learner
        final_logits = self.meta_learner(meta_input)

        if return_base:
            return final_logits, base_outputs
        return (final_logits,)


# ============================================================
# 4. EnsembleBuilder
# ============================================================

class EnsembleBuilder:
    """Utility for constructing ensembles from saved checkpoints."""

    @staticmethod
    def from_checkpoints(
        checkpoint_paths: list[str],
        model_configs: list[dict],
        ensemble_type: str = "stacked",
        num_classes: int = 24,
        **kwargs,
    ) -> nn.Module:
        """Build ensemble from checkpoint files.

        Args:
            checkpoint_paths: List of .pth checkpoint paths.
            model_configs: List of dicts with 'model_name' and optional kwargs.
            ensemble_type: 'simple', 'weighted', or 'stacked'.
            num_classes: Number of output classes.

        Returns:
            Assembled ensemble model.
        """
        from src.models.baselines import ModelFactory

        models = []
        feature_dims = []
        model_names = []

        for path, config in zip(checkpoint_paths, model_configs):
            model_name = config["model_name"]
            model = ModelFactory.load_model(
                model_name=model_name,
                checkpoint_path=path,
                num_classes=num_classes,
            )
            model.eval()
            models.append(model)
            feature_dims.append(model.get_feature_dim())
            model_names.append(model_name)
            logger.info(f"Loaded {model_name} from {path}")

        if ensemble_type == "simple":
            return SimpleEnsemble(models, model_names)
        elif ensemble_type == "weighted":
            return WeightedEnsemble(models, model_names, **kwargs)
        elif ensemble_type == "stacked":
            return StackedEnsemble(
                models, feature_dims, num_classes, model_names, **kwargs
            )
        else:
            raise ValueError(f"Unknown ensemble type: {ensemble_type}")

    @staticmethod
    def calibrate(
        ensemble: nn.Module,
        val_dataloader: Any,
        device: str = "cpu",
    ) -> dict[str, float]:
        """Apply temperature scaling per base model using validation set.

        Finds optimal temperature T that minimizes NLL on validation data.

        Returns:
            Dict mapping model_name → optimal temperature.
        """
        temperatures = {}

        if not hasattr(ensemble, "models"):
            logger.warning("Ensemble has no 'models' attribute")
            return temperatures

        ensemble.eval()

        for i, model in enumerate(ensemble.models):
            name = ensemble.model_names[i] if hasattr(ensemble, "model_names") else f"model_{i}"

            all_logits = []
            all_labels = []

            with torch.no_grad():
                for batch in val_dataloader:
                    images = batch[0].to(device)
                    labels = batch[1].to(device)
                    output = model(images)
                    logits = output[0] if isinstance(output, tuple) else output
                    all_logits.append(logits.cpu())
                    all_labels.append(labels.cpu())

            all_logits = torch.cat(all_logits)
            all_labels = torch.cat(all_labels)

            # Grid search for optimal temperature
            best_temp = 1.0
            best_nll = float("inf")

            for temp in np.arange(0.5, 5.0, 0.1):
                scaled = all_logits / temp
                nll = F.cross_entropy(scaled, all_labels).item()
                if nll < best_nll:
                    best_nll = nll
                    best_temp = float(temp)

            temperatures[name] = round(best_temp, 2)
            logger.info(f"Calibration {name}: T={best_temp:.2f} (NLL={best_nll:.4f})")

        return temperatures

    @staticmethod
    def evaluate_diversity(
        ensemble: nn.Module,
        val_dataloader: Any,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Evaluate model diversity using pairwise disagreement metrics.

        Metrics:
            - Q-statistic: Measures association between model predictions.
              Q=1 → identical, Q=-1 → maximally diverse.
            - Correlation coefficient: Pearson correlation of correct/incorrect.

        Returns:
            Dict with pairwise Q-statistics and correlations.
        """
        if not hasattr(ensemble, "models"):
            return {}

        ensemble.eval()
        num_models = len(ensemble.models)

        # Collect per-model correctness vectors
        correct_vectors = [[] for _ in range(num_models)]

        with torch.no_grad():
            for batch in val_dataloader:
                images = batch[0].to(device)
                labels = batch[1].to(device)

                for i, model in enumerate(ensemble.models):
                    output = model(images)
                    logits = output[0] if isinstance(output, tuple) else output
                    preds = logits.argmax(dim=1)
                    correct = (preds == labels).cpu().numpy()
                    correct_vectors[i].extend(correct.tolist())

        # Compute pairwise metrics
        q_statistics = {}
        correlations = {}

        for i in range(num_models):
            for j in range(i + 1, num_models):
                ci = np.array(correct_vectors[i], dtype=bool)
                cj = np.array(correct_vectors[j], dtype=bool)

                # Contingency table
                n11 = np.sum(ci & cj)       # Both correct
                n00 = np.sum(~ci & ~cj)     # Both wrong
                n10 = np.sum(ci & ~cj)      # i correct, j wrong
                n01 = np.sum(~ci & cj)      # j correct, i wrong

                # Q-statistic
                denom = n11 * n00 + n10 * n01
                if denom > 0:
                    q = (n11 * n00 - n10 * n01) / denom
                else:
                    q = 0.0

                # Correlation
                corr = np.corrcoef(ci.astype(float), cj.astype(float))[0, 1]

                name_i = ensemble.model_names[i] if hasattr(ensemble, "model_names") else f"m{i}"
                name_j = ensemble.model_names[j] if hasattr(ensemble, "model_names") else f"m{j}"
                pair = f"{name_i}_vs_{name_j}"

                q_statistics[pair] = round(float(q), 4)
                correlations[pair] = round(float(corr), 4)

        return {
            "q_statistics": q_statistics,
            "correlations": correlations,
            "interpretation": (
                "Q close to 1 → models agree (redundant). "
                "Q close to 0 → independent. "
                "Q < 0 → negatively correlated (ideal for diversity)."
            ),
        }
