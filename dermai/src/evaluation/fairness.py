"""
DermAI — Fairness Audit Framework
Ensures equal accuracy across all 6 Fitzpatrick skin tone types.
CRITICAL component: max accuracy gap must be < 5%.

Usage:
    from src.evaluation.fairness import FairnessAuditor
    auditor = FairnessAuditor(num_classes=24)
    report = auditor.audit(model, test_loader)
    if not report.passes_fairness_threshold:
        raise FairnessViolationException(report)
"""
from __future__ import annotations
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
logger = logging.getLogger("dermai.evaluation.fairness")

FITZPATRICK_TYPES = ["I", "II", "III", "IV", "V", "VI"]
MAX_DISPARITY_THRESHOLD = 0.05  # 5% max accuracy gap


@dataclass
class FairnessReport:
    """Comprehensive fairness audit report."""
    per_skin_tone_metrics: dict = field(default_factory=dict)
    disparity_metrics: dict = field(default_factory=dict)
    worst_performing_tone: str = ""
    best_performing_tone: str = ""
    passes_fairness_threshold: bool = False
    max_accuracy_gap: float = 0.0
    recommendations: list = field(default_factory=list)
    num_samples_per_tone: dict = field(default_factory=dict)


class FairnessViolationException(Exception):
    """Raised when accuracy gap exceeds threshold during training."""
    def __init__(self, report: FairnessReport):
        self.report = report
        self.gap = report.max_accuracy_gap
        self.worst_tone = report.worst_performing_tone
        super().__init__(
            f"Fairness violation: accuracy gap {self.gap:.3f} > {MAX_DISPARITY_THRESHOLD} "
            f"(worst: Fitzpatrick {self.worst_tone})"
        )


class FairnessAuditor:
    """Audit model fairness across Fitzpatrick skin tone types."""
    def __init__(self, num_classes: int = 24, class_names: Optional[list[str]] = None,
                 tone_key: str = "skin_tone", threshold: float = MAX_DISPARITY_THRESHOLD):
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.tone_key = tone_key
        self.threshold = threshold

    @torch.no_grad()
    def audit(self, model: nn.Module, dataloader: DataLoader,
              device: str = "cpu") -> FairnessReport:
        """Run full fairness audit.
        Returns FairnessReport with per-tone metrics and disparity analysis.
        """
        model.eval(); model.to(device)

        # Accumulators per skin tone
        tone_data: dict[str, dict] = {t: {"preds": [], "labels": [], "probs": []} for t in FITZPATRICK_TYPES}

        for batch in dataloader:
            if isinstance(batch, dict):
                images = batch["image"].to(device)
                labels = batch["disease_label"]
                metadata = batch.get("metadata", [{}] * len(images))
            else:
                images, labels = batch[0].to(device), batch[1]
                metadata = batch[2] if len(batch) > 2 else [{}] * len(images)

            out = model(images)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=1).cpu()
            preds = logits.argmax(dim=1).cpu()

            for i in range(len(images)):
                meta = metadata[i] if isinstance(metadata, list) else metadata
                tone = str(meta.get(self.tone_key, "") if isinstance(meta, dict) else "")
                if tone not in FITZPATRICK_TYPES:
                    continue
                tone_data[tone]["preds"].append(int(preds[i]))
                tone_data[tone]["labels"].append(int(labels[i]))
                tone_data[tone]["probs"].append(probs[i].numpy())

        # Compute per-tone metrics
        report = FairnessReport()
        tone_accuracies = {}

        for tone in FITZPATRICK_TYPES:
            data = tone_data[tone]
            n = len(data["labels"])
            report.num_samples_per_tone[tone] = n
            if n == 0:
                continue

            preds_arr = np.array(data["preds"])
            labels_arr = np.array(data["labels"])
            probs_arr = np.stack(data["probs"])

            acc = float((preds_arr == labels_arr).mean())
            tone_accuracies[tone] = acc

            # Per-class metrics for this tone
            per_class = {}
            for c in range(self.num_classes):
                mask = labels_arr == c
                if mask.sum() == 0:
                    continue
                tp = ((preds_arr == c) & mask).sum()
                fp = ((preds_arr == c) & ~mask).sum()
                fn = ((preds_arr != c) & mask).sum()
                tn = ((preds_arr != c) & ~mask).sum()

                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)  # sensitivity
                specificity = tn / max(tn + fp, 1)
                f1 = 2 * precision * recall / max(precision + recall, 1e-8)

                per_class[self.class_names[c] if c < len(self.class_names) else f"class_{c}"] = {
                    "precision": round(float(precision), 4),
                    "recall": round(float(recall), 4),
                    "specificity": round(float(specificity), 4),
                    "f1": round(float(f1), 4),
                    "support": int(mask.sum()),
                }

            report.per_skin_tone_metrics[tone] = {
                "accuracy": round(acc, 4),
                "num_samples": n,
                "per_class": per_class,
            }

        # Disparity metrics
        if len(tone_accuracies) >= 2:
            accs = list(tone_accuracies.values())
            tones = list(tone_accuracies.keys())
            max_gap = max(accs) - min(accs)
            worst = tones[np.argmin(accs)]
            best = tones[np.argmax(accs)]

            report.max_accuracy_gap = round(max_gap, 4)
            report.worst_performing_tone = worst
            report.best_performing_tone = best
            report.passes_fairness_threshold = max_gap <= self.threshold

            # Demographic parity ratio
            if max(accs) > 0:
                dp_ratio = min(accs) / max(accs)
            else:
                dp_ratio = 0.0

            report.disparity_metrics = {
                "max_accuracy_gap": round(max_gap, 4),
                "demographic_parity_ratio": round(dp_ratio, 4),
                "per_tone_accuracy": {t: round(a, 4) for t, a in tone_accuracies.items()},
            }

            # Recommendations
            if not report.passes_fairness_threshold:
                report.recommendations = [
                    f"Accuracy gap ({max_gap:.1%}) exceeds {self.threshold:.0%} threshold.",
                    f"Worst performing: Fitzpatrick {worst} ({tone_accuracies[worst]:.1%}).",
                    f"Best performing: Fitzpatrick {best} ({tone_accuracies[best]:.1%}).",
                    f"Consider: augmenting type {worst} images (2-3× oversampling).",
                    f"Consider: up-weighting type {worst} in loss function.",
                    f"Consider: collecting more type {worst} training data.",
                ]
                low_data = [t for t, n in report.num_samples_per_tone.items() if n < 100]
                if low_data:
                    report.recommendations.append(f"Low data tones ({', '.join(low_data)}): need more samples.")

        logger.info(
            f"Fairness audit: gap={report.max_accuracy_gap:.3f}, "
            f"passes={'YES' if report.passes_fairness_threshold else 'NO'}, "
            f"worst={report.worst_performing_tone}"
        )
        return report


class FairnessMitigationStrategies:
    """Actionable strategies to fix fairness violations."""
    @staticmethod
    def augment_underperforming(tone: str, dataset, multiplier: float = 2.0):
        """Return indices of samples to oversample for the given tone."""
        indices = []
        for i in range(len(dataset)):
            row = dataset.df.iloc[i]
            if str(row.get("skin_tone", "")) == tone:
                indices.extend([i] * int(multiplier))
        logger.info(f"Oversampling tone {tone}: {len(indices)} additional indices")
        return indices

    @staticmethod
    def reweight_loss(fairness_report: FairnessReport, base_weights: Optional[torch.Tensor] = None,
                      num_classes: int = 24) -> torch.Tensor:
        """Adjust class weights based on fairness report."""
        weights = base_weights.clone() if base_weights is not None else torch.ones(num_classes)
        worst = fairness_report.worst_performing_tone
        if worst and worst in fairness_report.per_skin_tone_metrics:
            worst_classes = fairness_report.per_skin_tone_metrics[worst].get("per_class", {})
            for cls_name, metrics in worst_classes.items():
                if metrics.get("recall", 1.0) < 0.5:
                    # Boost weight for classes with low recall in worst tone
                    for i, name in enumerate([f"class_{j}" for j in range(num_classes)]):
                        if name == cls_name:
                            weights[i] *= 1.5
        return weights

    @staticmethod
    def recommend_data_collection(report: FairnessReport) -> list[str]:
        """Specific data gaps to fill."""
        recs = []
        for tone, n in report.num_samples_per_tone.items():
            if n < 50: recs.append(f"CRITICAL: Tone {tone} has only {n} samples. Need 200+ minimum.")
            elif n < 200: recs.append(f"Low data: Tone {tone} has {n} samples. Target: 500+.")
        if report.worst_performing_tone:
            worst = report.worst_performing_tone
            recs.append(f"Priority: collect more Fitzpatrick {worst} images across all disease classes.")
        return recs


class VisualizeFairness:
    """Fairness visualization tools."""
    @staticmethod
    def plot_accuracy_by_skin_tone(report: FairnessReport, save_path: str = "outputs/fairness_by_tone.png"):
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            tones = [t for t in FITZPATRICK_TYPES if t in report.per_skin_tone_metrics]
            accs = [report.per_skin_tone_metrics[t]["accuracy"] for t in tones]
            counts = [report.per_skin_tone_metrics[t]["num_samples"] for t in tones]

            fig, ax1 = plt.subplots(figsize=(8, 5))
            bars = ax1.bar(tones, accs, color=["#2ecc71" if a >= 0.8 else "#e74c3c" for a in accs], edgecolor="black")
            ax1.axhline(y=min(accs) + report.max_accuracy_gap if accs else 0, color="red", linestyle="--", alpha=0.5, label=f"Gap: {report.max_accuracy_gap:.1%}")
            ax1.set_ylabel("Accuracy"); ax1.set_xlabel("Fitzpatrick Type")
            ax1.set_title(f"Accuracy by Skin Tone (Gap: {report.max_accuracy_gap:.1%})")
            ax1.set_ylim(0, 1); ax1.legend()

            ax2 = ax1.twinx()
            ax2.plot(tones, counts, "ko--", markersize=6, label="Samples")
            ax2.set_ylabel("Sample Count"); ax2.legend(loc="upper left")

            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
            logger.info(f"Fairness plot saved: {save_path}")
        except ImportError: pass

    @staticmethod
    def plot_disparity_heatmap(report: FairnessReport, save_path: str = "outputs/fairness_heatmap.png"):
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            tones = [t for t in FITZPATRICK_TYPES if t in report.per_skin_tone_metrics]
            if not tones: return
            all_classes = set()
            for t in tones:
                all_classes.update(report.per_skin_tone_metrics[t].get("per_class", {}).keys())
            classes = sorted(all_classes)[:15]  # Top 15 for readability
            if not classes: return

            matrix = np.zeros((len(classes), len(tones)))
            for j, t in enumerate(tones):
                pc = report.per_skin_tone_metrics[t].get("per_class", {})
                for i, c in enumerate(classes):
                    matrix[i, j] = pc.get(c, {}).get("f1", 0)

            fig, ax = plt.subplots(figsize=(8, max(4, len(classes) * 0.4)))
            im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(len(tones))); ax.set_xticklabels(tones)
            ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
            ax.set_xlabel("Fitzpatrick Type"); ax.set_ylabel("Disease Class")
            ax.set_title("F1 Score: Class × Skin Tone")
            fig.colorbar(im, ax=ax, label="F1 Score")
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
        except ImportError: pass


# Lightning Callback
try:
    import pytorch_lightning as pl

    class FairnessCallback(pl.Callback):
        """Run fairness audit every N epochs, log to wandb, alert if gap > threshold."""
        def __init__(self, every_n_epochs: int = 5, threshold: float = MAX_DISPARITY_THRESHOLD,
                     class_names: Optional[list[str]] = None):
            self.every_n_epochs = every_n_epochs
            self.auditor = FairnessAuditor(threshold=threshold, class_names=class_names or [])

        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.current_epoch % self.every_n_epochs != 0 or trainer.current_epoch == 0:
                return
            val_loader = trainer.val_dataloaders
            if val_loader is None: return
            try:
                report = self.auditor.audit(pl_module.model, val_loader, device=str(pl_module.device))
                pl_module.log("fairness/max_gap", report.max_accuracy_gap)
                pl_module.log("fairness/passes", float(report.passes_fairness_threshold))
                for tone, metrics in report.per_skin_tone_metrics.items():
                    pl_module.log(f"fairness/acc_{tone}", metrics["accuracy"])
                if not report.passes_fairness_threshold:
                    logger.warning(f"FAIRNESS ALERT epoch {trainer.current_epoch}: gap={report.max_accuracy_gap:.3f}")
            except Exception as e:
                logger.warning(f"Fairness audit failed: {e}")
except ImportError:
    pass
