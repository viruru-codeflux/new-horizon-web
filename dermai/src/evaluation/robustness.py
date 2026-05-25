"""
DermAI — Robustness Testing
15 corruption types × 5 severity levels, adversarial attacks (PGD/FGSM),
distribution shift evaluation, and robustness-augmentation loop.

Usage:
    from src.evaluation.robustness import CorruptionBenchmark, AdversarialRobustness
    bench = CorruptionBenchmark()
    report = bench.evaluate_all(model, clean_loader)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
logger = logging.getLogger("dermai.evaluation.robustness")


# ============================================================
# 1. Image Corruptions (15 types × 5 severity)
# ============================================================

def gaussian_noise(img: np.ndarray, severity: int) -> np.ndarray:
    sigma = [0.04, 0.08, 0.12, 0.18, 0.26][severity - 1]
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32)/255 + noise, 0, 1) * 255

def shot_noise(img: np.ndarray, severity: int) -> np.ndarray:
    lam = [60, 25, 12, 5, 3][severity - 1]
    return np.clip(np.random.poisson(img.astype(np.float32)/255 * lam) / lam, 0, 1) * 255

def impulse_noise(img: np.ndarray, severity: int) -> np.ndarray:
    p = [0.01, 0.03, 0.06, 0.1, 0.15][severity - 1]
    out = img.copy().astype(np.float32)
    mask = np.random.random(img.shape[:2])
    out[mask < p/2] = 0; out[mask > 1-p/2] = 255
    return out

def jpeg_compression(img: np.ndarray, severity: int) -> np.ndarray:
    quality = [80, 60, 40, 20, 10][severity - 1]
    _, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR).astype(np.float32)

def pixelate(img: np.ndarray, severity: int) -> np.ndarray:
    factor = [0.9, 0.7, 0.5, 0.3, 0.15][severity - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1,int(w*factor)), max(1,int(h*factor))), interpolation=cv2.INTER_NEAREST)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)

def motion_blur(img: np.ndarray, severity: int) -> np.ndarray:
    k = [5, 10, 15, 20, 30][severity - 1]
    kernel = np.zeros((k, k)); kernel[k//2, :] = 1.0/k
    return cv2.filter2D(img, -1, kernel).astype(np.float32)

def defocus_blur(img: np.ndarray, severity: int) -> np.ndarray:
    k = [3, 5, 7, 11, 15][severity - 1]
    return cv2.GaussianBlur(img, (k, k), 0).astype(np.float32)

def glass_blur(img: np.ndarray, severity: int) -> np.ndarray:
    sigma = [0.5, 0.7, 0.9, 1.1, 1.5][severity - 1]
    out = cv2.GaussianBlur(img, (0, 0), sigma)
    dx = np.random.randint(-2, 3, img.shape[:2]); dy = np.random.randint(-2, 3, img.shape[:2])
    h, w = img.shape[:2]
    for _ in range(severity):
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        nx = np.clip(x + dx, 0, w-1); ny = np.clip(y + dy, 0, h-1)
        out = out[ny.astype(int), nx.astype(int)]
    return out.astype(np.float32)

def brightness(img: np.ndarray, severity: int) -> np.ndarray:
    delta = [0.1, 0.2, 0.3, 0.4, 0.5][severity - 1]
    return np.clip(img.astype(np.float32) + delta * 255, 0, 255)

def contrast(img: np.ndarray, severity: int) -> np.ndarray:
    factor = [0.8, 0.6, 0.4, 0.3, 0.15][severity - 1]
    mean = img.astype(np.float32).mean()
    return np.clip((img.astype(np.float32) - mean) * factor + mean, 0, 255)

def saturate(img: np.ndarray, severity: int) -> np.ndarray:
    factor = [1.5, 2.0, 2.5, 3.0, 4.0][severity - 1]
    hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:,:,1] = np.clip(hsv[:,:,1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

def elastic_transform(img: np.ndarray, severity: int) -> np.ndarray:
    alpha = [20, 40, 60, 80, 120][severity - 1]
    sigma = [3, 4, 5, 6, 7][severity - 1]
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(np.random.uniform(-1,1,(h,w)).astype(np.float32), (0,0), sigma) * alpha
    dy = cv2.GaussianBlur(np.random.uniform(-1,1,(h,w)).astype(np.float32), (0,0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), (x+dx).astype(np.float32), (y+dy).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)

def shadow_overlay(img: np.ndarray, severity: int) -> np.ndarray:
    """Realistic shadow for skin photos."""
    h, w = img.shape[:2]; factor = [0.85, 0.7, 0.55, 0.4, 0.25][severity - 1]
    mask = np.ones((h, w), np.float32)
    cx, cy = np.random.randint(w//4, 3*w//4), np.random.randint(h//4, 3*h//4)
    cv2.circle(mask, (cx, cy), max(h, w)//3, factor, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(h, w)//6)
    return np.clip(img.astype(np.float32) * mask[:,:,None], 0, 255)

def low_resolution(img: np.ndarray, severity: int) -> np.ndarray:
    factor = [0.7, 0.5, 0.35, 0.2, 0.1][severity - 1]
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(4,int(w*factor)), max(4,int(h*factor))))
    return cv2.resize(small, (w, h)).astype(np.float32)

ALL_CORRUPTIONS = {
    "gaussian_noise": gaussian_noise, "shot_noise": shot_noise, "impulse_noise": impulse_noise,
    "jpeg_compression": jpeg_compression, "pixelate": pixelate,
    "motion_blur": motion_blur, "defocus_blur": defocus_blur, "glass_blur": glass_blur,
    "brightness": brightness, "contrast": contrast, "saturate": saturate,
    "elastic_transform": elastic_transform,
    "shadow_overlay": shadow_overlay, "low_resolution": low_resolution,
}


# ============================================================
# 2. Corruption Benchmark
# ============================================================

@dataclass
class CorruptionReport:
    clean_accuracy: float = 0.0
    per_corruption: dict = field(default_factory=dict)  # {name: {severity: accuracy}}
    relative_drops: dict = field(default_factory=dict)
    overall_robustness: float = 0.0  # mean accuracy across all corruptions

class CorruptionBenchmark:
    """Evaluate model robustness across 15 corruptions × 5 severity levels."""
    def __init__(self, corruptions: Optional[dict] = None):
        self.corruptions = corruptions or ALL_CORRUPTIONS

    @torch.no_grad()
    def evaluate_all(self, model: nn.Module, dataloader: DataLoader,
                     severities: list[int] = [1,2,3,4,5], device: str = "cpu") -> CorruptionReport:
        model.eval(); model.to(device)
        report = CorruptionReport()

        # Clean accuracy
        correct, total = 0, 0
        clean_images, clean_labels = [], []
        for batch in dataloader:
            images, labels = batch[0], batch[1]
            clean_images.append(images); clean_labels.append(labels)
            out = model(images.to(device))
            logits = out[0] if isinstance(out, tuple) else out
            correct += (logits.argmax(1).cpu() == labels).sum().item()
            total += len(labels)
        report.clean_accuracy = correct / max(total, 1)

        # Per-corruption evaluation
        all_accs = []
        for name, fn in self.corruptions.items():
            report.per_corruption[name] = {}
            for sev in severities:
                corr, tot = 0, 0
                for imgs, lbls in zip(clean_images, clean_labels):
                    corrupted = []
                    for img in imgs:
                        img_np = (img.permute(1,2,0).numpy() * 255).astype(np.uint8)
                        c = fn(img_np, sev)
                        c = torch.from_numpy(c.astype(np.float32)/255).permute(2,0,1)
                        corrupted.append(c)
                    batch_c = torch.stack(corrupted).to(device)
                    out = model(batch_c)
                    logits = out[0] if isinstance(out, tuple) else out
                    corr += (logits.argmax(1).cpu() == lbls).sum().item()
                    tot += len(lbls)
                acc = corr / max(tot, 1)
                report.per_corruption[name][sev] = round(acc, 4)
                all_accs.append(acc)

            # Relative drop
            mean_corrupt_acc = np.mean([report.per_corruption[name][s] for s in severities])
            drop = (report.clean_accuracy - mean_corrupt_acc) / max(report.clean_accuracy, 1e-8)
            report.relative_drops[name] = round(float(drop), 4)

        report.overall_robustness = round(float(np.mean(all_accs)), 4)
        logger.info(f"Corruption benchmark: clean={report.clean_accuracy:.3f}, robust={report.overall_robustness:.3f}")
        return report


# ============================================================
# 3. Adversarial Robustness
# ============================================================

@dataclass
class AdversarialReport:
    clean_accuracy: float = 0.0; fgsm_accuracy: float = 0.0; pgd_accuracy: float = 0.0
    fgsm_drop: float = 0.0; pgd_drop: float = 0.0

class AdversarialRobustness:
    """FGSM and PGD adversarial attacks."""
    @staticmethod
    def fgsm_attack(model: nn.Module, image: torch.Tensor, label: torch.Tensor,
                    epsilon: float = 4/255) -> torch.Tensor:
        image = image.clone().requires_grad_(True)
        out = model(image); logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits, label)
        loss.backward()
        return torch.clamp(image + epsilon * image.grad.sign(), 0, 1).detach()

    @staticmethod
    def pgd_attack(model: nn.Module, image: torch.Tensor, label: torch.Tensor,
                   epsilon: float = 4/255, alpha: float = 1/255, num_steps: int = 10) -> torch.Tensor:
        adv = image.clone().detach()
        for _ in range(num_steps):
            adv.requires_grad_(True)
            out = model(adv); logits = out[0] if isinstance(out, tuple) else out
            loss = F.cross_entropy(logits, label)
            loss.backward()
            with torch.no_grad():
                adv = adv + alpha * adv.grad.sign()
                delta = torch.clamp(adv - image, -epsilon, epsilon)
                adv = torch.clamp(image + delta, 0, 1)
        return adv.detach()

    @staticmethod
    def evaluate(model: nn.Module, dataloader: DataLoader,
                 epsilon: float = 4/255, device: str = "cpu") -> AdversarialReport:
        model.eval(); model.to(device)
        report = AdversarialReport()
        clean_c, fgsm_c, pgd_c, total = 0, 0, 0, 0
        for batch in dataloader:
            images, labels = batch[0].to(device), batch[1].to(device)
            out = model(images); logits = out[0] if isinstance(out, tuple) else out
            clean_c += (logits.argmax(1) == labels).sum().item()
            fgsm = AdversarialRobustness.fgsm_attack(model, images, labels, epsilon)
            out_f = model(fgsm); lf = out_f[0] if isinstance(out_f, tuple) else out_f
            fgsm_c += (lf.argmax(1) == labels).sum().item()
            pgd = AdversarialRobustness.pgd_attack(model, images, labels, epsilon)
            out_p = model(pgd); lp = out_p[0] if isinstance(out_p, tuple) else out_p
            pgd_c += (lp.argmax(1) == labels).sum().item()
            total += len(labels)
        report.clean_accuracy = round(clean_c/max(total,1), 4)
        report.fgsm_accuracy = round(fgsm_c/max(total,1), 4)
        report.pgd_accuracy = round(pgd_c/max(total,1), 4)
        report.fgsm_drop = round(report.clean_accuracy - report.fgsm_accuracy, 4)
        report.pgd_drop = round(report.clean_accuracy - report.pgd_accuracy, 4)
        logger.info(f"Adversarial: clean={report.clean_accuracy}, FGSM={report.fgsm_accuracy}, PGD={report.pgd_accuracy}")
        return report


# ============================================================
# 4. Dataset Shift Evaluator
# ============================================================

class DatasetShiftEvaluator:
    """Evaluate performance under distribution shift (source, modality, quality)."""
    @staticmethod
    @torch.no_grad()
    def evaluate_by_split(model: nn.Module, dataloader: DataLoader,
                          split_key: str = "dataset_source", device: str = "cpu") -> dict:
        model.eval(); model.to(device)
        groups: dict[str, dict] = {}
        for batch in dataloader:
            images, labels = batch[0].to(device), batch[1]
            meta = batch[2] if len(batch) > 2 else [{}] * len(images)
            out = model(images); logits = out[0] if isinstance(out, tuple) else out
            preds = logits.argmax(1).cpu()
            for i in range(len(images)):
                m = meta[i] if isinstance(meta, list) else meta
                key = str(m.get(split_key, "unknown") if isinstance(m, dict) else "unknown")
                if key not in groups: groups[key] = {"correct": 0, "total": 0}
                groups[key]["total"] += 1
                groups[key]["correct"] += int(preds[i] == labels[i])
        result = {}
        for k, v in groups.items():
            result[k] = {"accuracy": round(v["correct"]/max(v["total"],1), 4), "n": v["total"]}
        if result:
            accs = [v["accuracy"] for v in result.values()]
            result["_summary"] = {"max_acc": max(accs), "min_acc": min(accs), "gap": round(max(accs)-min(accs), 4)}
        return result


# ============================================================
# 5. Robustness Report Generator
# ============================================================

class RobustnessReport:
    """Generate comprehensive robustness report."""
    @staticmethod
    def generate_full(model, dataloader, device="cpu", save_dir="outputs/robustness"):
        save_dir = Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
        bench = CorruptionBenchmark()
        c_report = bench.evaluate_all(model, dataloader, device=device)
        a_report = AdversarialRobustness.evaluate(model, dataloader, device=device)
        # Save summary
        summary = {"clean_accuracy": c_report.clean_accuracy,
                    "corruption_robustness": c_report.overall_robustness,
                    "adversarial_fgsm": a_report.fgsm_accuracy,
                    "adversarial_pgd": a_report.pgd_accuracy,
                    "worst_corruptions": sorted(c_report.relative_drops.items(), key=lambda x: x[1], reverse=True)[:5]}
        import json
        with open(save_dir / "robustness_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Robustness report saved: {save_dir}")
        return {"corruption": c_report, "adversarial": a_report}
