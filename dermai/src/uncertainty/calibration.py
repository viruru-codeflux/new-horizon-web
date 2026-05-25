"""
DermAI — Model Calibration & Conformal Prediction
Temperature scaling, reliability diagrams, ECE, and conformal prediction sets.

Usage:
    from src.uncertainty.calibration import TemperatureScaling, ConformalPredictor
    ts = TemperatureScaling()
    ts.calibrate(model, val_loader)
    cp = ConformalPredictor()
    cp.calibrate(model, cal_loader, alpha=0.05)
    pred_set = cp.predict(image)  # guaranteed 95% coverage
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
logger = logging.getLogger("dermai.uncertainty.calibration")


class TemperatureScaling(nn.Module):
    """Post-hoc temperature scaling calibration (Guo et al., 2017).
    Learns a single scalar T > 0 that rescales logits: calibrated = logits / T.
    """
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def calibrate(self, model: nn.Module, val_dataloader: DataLoader,
                  lr: float = 0.01, max_iter: int = 200, device: str = "cpu") -> float:
        """Find optimal temperature on validation data."""
        model.eval(); model.to(device)
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in val_dataloader:
                images, labels = batch[0].to(device), batch[1].to(device)
                out = model(images)
                logits = out[0] if isinstance(out, tuple) else out
                all_logits.append(logits.cpu()); all_labels.append(labels.cpu())
        logits_cat = torch.cat(all_logits); labels_cat = torch.cat(all_labels)

        # Optimize temperature
        self.to("cpu")
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        def closure():
            optimizer.zero_grad()
            scaled = logits_cat / self.temperature.clamp(min=0.01)
            loss = F.cross_entropy(scaled, labels_cat)
            loss.backward()
            return loss
        optimizer.step(closure)
        T = float(self.temperature.item())
        logger.info(f"Temperature scaling: T = {T:.4f}")
        return T

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.01)

    @staticmethod
    def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
        """Expected Calibration Error."""
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        correct = (predictions == labels).astype(float)
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            if mask.sum() > 0:
                avg_conf = confidences[mask].mean()
                avg_acc = correct[mask].mean()
                ece += mask.sum() / len(labels) * abs(avg_acc - avg_conf)
        return float(ece)


class ReliabilityDiagram:
    """Generate reliability diagrams and calibration metrics."""
    @staticmethod
    def generate(model: nn.Module, dataloader: DataLoader, n_bins: int = 15,
                 title: str = "Reliability Diagram", save_path: Optional[str] = None,
                 device: str = "cpu", temperature: float = 1.0) -> dict:
        model.eval(); model.to(device)
        all_probs, all_labels = [], []
        with torch.no_grad():
            for batch in dataloader:
                images, labels = batch[0].to(device), batch[1]
                out = model(images)
                logits = out[0] if isinstance(out, tuple) else out
                probs = F.softmax(logits / temperature, dim=1).cpu().numpy()
                all_probs.append(probs); all_labels.append(labels.numpy())

        probs = np.concatenate(all_probs); labels = np.concatenate(all_labels)
        confidences = probs.max(axis=1); predictions = probs.argmax(axis=1)
        correct = (predictions == labels).astype(float)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_accs, bin_confs, bin_counts = [], [], []
        for i in range(n_bins):
            mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            if mask.sum() > 0:
                bin_accs.append(correct[mask].mean())
                bin_confs.append(confidences[mask].mean())
                bin_counts.append(int(mask.sum()))
            else:
                bin_accs.append(0); bin_confs.append(0); bin_counts.append(0)

        ece = TemperatureScaling.compute_ece(probs, labels, n_bins)
        mce = max(abs(a - c) for a, c in zip(bin_accs, bin_confs)) if bin_accs else 0
        brier = float(np.mean(np.sum((probs - np.eye(probs.shape[1])[labels]) ** 2, axis=1)))

        # Save plot if matplotlib available
        if save_path:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 1, figsize=(6, 6))
                centers = [(bin_boundaries[i] + bin_boundaries[i+1])/2 for i in range(n_bins)]
                ax.bar(centers, bin_accs, width=1/n_bins, alpha=0.7, label="Accuracy", edgecolor="black")
                ax.plot([0, 1], [0, 1], "r--", label="Perfect calibration")
                ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
                ax.set_title(f"{title}\nECE={ece:.4f}, MCE={mce:.4f}, Brier={brier:.4f}")
                ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close(fig)
                logger.info(f"Reliability diagram saved: {save_path}")
            except ImportError:
                pass

        return {"ece": round(ece, 4), "mce": round(mce, 4), "brier_score": round(brier, 4),
                "bin_accuracies": bin_accs, "bin_confidences": bin_confs, "bin_counts": bin_counts}


class ConformalPredictor:
    """Split conformal prediction with marginal coverage guarantee.
    Produces prediction sets: small set = confident, large set = uncertain.
    """
    def __init__(self): self.threshold = 0.0

    def calibrate(self, model: nn.Module, cal_dataloader: DataLoader,
                  alpha: float = 0.05, device: str = "cpu") -> float:
        """Calibrate conformal threshold on holdout calibration set.
        alpha=0.05 → 95% coverage guarantee.
        """
        model.eval(); model.to(device)
        scores = []
        with torch.no_grad():
            for batch in cal_dataloader:
                images, labels = batch[0].to(device), batch[1].to(device)
                out = model(images)
                logits = out[0] if isinstance(out, tuple) else out
                probs = F.softmax(logits, dim=1)
                # Non-conformity score: 1 - probability of true class
                true_probs = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
                scores.extend((1 - true_probs).cpu().numpy().tolist())

        scores = np.array(scores)
        n = len(scores)
        # Quantile with finite-sample correction
        q = np.ceil((n + 1) * (1 - alpha)) / n
        self.threshold = float(np.quantile(scores, min(q, 1.0)))
        logger.info(f"Conformal threshold: {self.threshold:.4f} (alpha={alpha}, n={n})")
        return self.threshold

    def predict(self, model: nn.Module, image: torch.Tensor, device: str = "cpu") -> list[int]:
        """Return prediction set (list of class indices)."""
        if image.dim() == 3: image = image.unsqueeze(0)
        model.eval(); model.to(device); image = image.to(device)
        with torch.no_grad():
            out = model(image)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        # Include classes where 1 - prob <= threshold
        return [int(i) for i, p in enumerate(probs) if (1 - p) <= self.threshold]

    def evaluate_coverage(self, model: nn.Module, test_dataloader: DataLoader,
                          device: str = "cpu") -> dict:
        """Evaluate empirical coverage (should be >= 1-alpha)."""
        model.eval(); model.to(device)
        covered, total, set_sizes = 0, 0, []
        with torch.no_grad():
            for batch in test_dataloader:
                images, labels = batch[0].to(device), batch[1]
                out = model(images)
                logits = out[0] if isinstance(out, tuple) else out
                probs = F.softmax(logits, dim=1).cpu().numpy()
                for i in range(len(images)):
                    pred_set = [j for j, p in enumerate(probs[i]) if (1-p) <= self.threshold]
                    set_sizes.append(len(pred_set))
                    if int(labels[i]) in pred_set: covered += 1
                    total += 1
        coverage = covered / max(total, 1)
        avg_size = np.mean(set_sizes) if set_sizes else 0
        logger.info(f"Conformal coverage: {coverage:.4f}, avg set size: {avg_size:.2f}")
        return {"coverage": round(coverage, 4), "avg_set_size": round(avg_size, 2),
                "median_set_size": int(np.median(set_sizes)) if set_sizes else 0, "total": total}


@dataclass
class CalibrationReport:
    """Full calibration report."""
    ece: float = 0.0; mce: float = 0.0; brier_score: float = 0.0
    temperature: float = 1.0; ece_after_calibration: float = 0.0
    conformal_coverage: float = 0.0; conformal_avg_set_size: float = 0.0

    @staticmethod
    def generate_full_report(model, dataloader, device="cpu", save_dir="outputs/calibration"):
        """Generate comprehensive calibration report."""
        save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
        # Before calibration
        before = ReliabilityDiagram.generate(model, dataloader, save_path=str(save_dir/"reliability_before.png"), device=device)
        # Temperature scaling
        ts = TemperatureScaling()
        T = ts.calibrate(model, dataloader, device=device)
        after = ReliabilityDiagram.generate(model, dataloader, temperature=T,
                                            title="After Temperature Scaling",
                                            save_path=str(save_dir/"reliability_after.png"), device=device)
        report = CalibrationReport(ece=before["ece"], mce=before["mce"], brier_score=before["brier_score"],
                                   temperature=T, ece_after_calibration=after["ece"])
        logger.info(f"Calibration: ECE {before['ece']:.4f} → {after['ece']:.4f} (T={T:.2f})")
        return report
