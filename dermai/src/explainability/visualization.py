"""
DermAI — Explainability Module
Grad-CAM, attention visualization, ABCDE analysis, similar case retrieval.

Usage:
    from src.explainability.visualization import GradCAM, ExplainabilityReport
    cam = GradCAM(model, target_layer="cnn.layer4")
    heatmap = cam.generate(image_tensor)
    report = ExplainabilityReport.generate(model, image, prediction)
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
logger = logging.getLogger("dermai.explainability")


# ============================================================
# 1. Grad-CAM
# ============================================================

class GradCAM:
    """Standard Gradient-weighted Class Activation Mapping.
    Highlights which spatial regions drive the classification decision.
    """
    def __init__(self, model: nn.Module, target_layer: Union[str, nn.Module]):
        self.model = model
        self.model.eval()
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hook_handles = []
        self._register_hooks(target_layer)

    def _register_hooks(self, target_layer: Union[str, nn.Module]) -> None:
        if isinstance(target_layer, nn.Module):
            target = target_layer
        else:
            target = dict(self.model.named_modules()).get(target_layer)
            if target is None:
                # Try nested attribute access
                obj = self.model
                for part in target_layer.split("."):
                    obj = getattr(obj, part, None)
                    if obj is None: break
                target = obj
            
        if target is None:
            logger.warning(f"Target layer '{target_layer}' not found. Using last conv.")
            for m in self.model.modules():
                if isinstance(m, (nn.Conv2d,)): target = m
            if target is None: raise ValueError("No conv layer found")

        self._hook_handles.append(target.register_forward_hook(
            lambda m, inp, out: setattr(self, '_activations', out.detach())))
        self._hook_handles.append(target.register_full_backward_hook(
            lambda m, gi, go: setattr(self, '_gradients', go[0].detach())))

    def generate(self, image: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """Generate Grad-CAM heatmap.
        Returns: (H, W) numpy array in [0, 1].
        """
        if image.dim() == 3: image = image.unsqueeze(0)
        image = image.requires_grad_(True)
        self.model.zero_grad()

        out = self.model(image)
        logits = out[0] if isinstance(out, tuple) else out

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        if self._gradients is None or self._activations is None:
            return np.zeros((image.shape[2], image.shape[3]))

        weights = self._gradients.mean(dim=[2, 3], keepdim=True)  # GAP of gradients
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam[0, 0].cpu().numpy()

        # Normalize
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        # Resize to input size
        cam = cv2.resize(cam, (image.shape[3], image.shape[2]))
        return cam

    @staticmethod
    def apply_colormap(heatmap: np.ndarray, original: np.ndarray, alpha: float = 0.4) -> np.ndarray:
        """Overlay heatmap on original image."""
        heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        if original.max() <= 1.0:
            original = (original * 255).astype(np.uint8)
        if original.shape[:2] != heatmap_color.shape[:2]:
            heatmap_color = cv2.resize(heatmap_color, (original.shape[1], original.shape[0]))
        return cv2.addWeighted(original, 1 - alpha, heatmap_color, alpha, 0)

    def __del__(self):
        for h in self._hook_handles: h.remove()


# ============================================================
# 2. Grad-CAM++
# ============================================================

class GradCAMPlusPlus(GradCAM):
    """Grad-CAM++ with second-order gradient weighting for better localization."""

    def generate(self, image: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        if image.dim() == 3: image = image.unsqueeze(0)
        image = image.requires_grad_(True)
        self.model.zero_grad()

        out = self.model(image)
        logits = out[0] if isinstance(out, tuple) else out
        if class_idx is None: class_idx = logits.argmax(dim=1).item()

        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        if self._gradients is None or self._activations is None:
            return np.zeros((image.shape[2], image.shape[3]))

        grad = self._gradients  # (1, C, H, W)
        act = self._activations

        # Second-order weights (Grad-CAM++)
        grad_2 = grad ** 2
        grad_3 = grad ** 3
        denom = 2 * grad_2 + (act * grad_3).sum(dim=[2, 3], keepdim=True)
        denom = torch.clamp(denom, min=1e-8)
        alpha = grad_2 / denom
        weights = (alpha * F.relu(grad)).sum(dim=[2, 3], keepdim=True)

        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)[0, 0].cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam, (image.shape[3], image.shape[2]))


# ============================================================
# 3. Attention Map Visualizer
# ============================================================

class AttentionMapVisualizer:
    """Extract and visualize transformer attention maps."""

    @staticmethod
    def extract_attention(model: nn.Module, image: torch.Tensor,
                          layer_idx: int = -1) -> Optional[torch.Tensor]:
        """Extract attention weights from transformer model.
        Returns: (num_heads, N, N) or None.
        """
        if image.dim() == 3: image = image.unsqueeze(0)
        model.eval()
        try:
            if hasattr(model, 'get_attention_maps'):
                maps = model.get_attention_maps(image)
                if maps: return maps[layer_idx][0]  # Remove batch dim
            # Try forward with return_attention
            out = model(image, return_attention=True) if 'return_attention' in model.forward.__code__.co_varnames else model(image)
            if isinstance(out, tuple) and len(out) > 2:
                attn = out[2]
                if isinstance(attn, list) and attn: return attn[layer_idx][0]
        except Exception as e:
            logger.warning(f"Attention extraction failed: {e}")
        return None

    @staticmethod
    def mean_attention(attn: torch.Tensor) -> np.ndarray:
        """Average across heads → (N, N) → reshape to spatial."""
        avg = attn.mean(dim=0).cpu().numpy()
        # CLS attention to patches (first row, skip CLS-to-CLS)
        cls_attn = avg[0, 1:]
        size = int(np.sqrt(len(cls_attn)))
        if size * size == len(cls_attn):
            return cls_attn.reshape(size, size)
        return cls_attn.reshape(-1)

    @staticmethod
    def head_specific(attn: torch.Tensor, head_idx: int) -> np.ndarray:
        """Single head CLS attention."""
        head = attn[head_idx].cpu().numpy()
        cls_attn = head[0, 1:]
        size = int(np.sqrt(len(cls_attn)))
        if size * size == len(cls_attn):
            return cls_attn.reshape(size, size)
        return cls_attn.reshape(-1)

    @staticmethod
    def rollout(attention_maps: list[torch.Tensor]) -> np.ndarray:
        """Attention rollout accounting for skip connections."""
        result = torch.eye(attention_maps[0].shape[-1])
        for attn in attention_maps:
            avg = attn.mean(dim=0) if attn.dim() == 3 else attn[0].mean(dim=0)
            avg = 0.5 * avg + 0.5 * torch.eye(avg.shape[0])
            result = result @ avg
        cls = result[0, 1:].cpu().numpy()
        size = int(np.sqrt(len(cls)))
        return cls.reshape(size, size) if size * size == len(cls) else cls


# ============================================================
# 4. ABCDE Analyzer
# ============================================================

@dataclass
class ABCDEReport:
    """ABCDE criteria analysis for melanoma screening."""
    asymmetry_score: float = 0.0       # 0=symmetric, 1=highly asymmetric
    border_irregularity: float = 0.0   # 0=smooth, 1=irregular
    color_variability: float = 0.0     # 0=uniform, 1=multi-color
    diameter_estimate_mm: float = 0.0  # Estimated diameter
    evolution_available: bool = False
    concerning_criteria: list = field(default_factory=list)
    risk_level: str = "LOW"            # LOW/MEDIUM/HIGH

class ABCDEAnalyzer:
    """Automated ABCDE criterion analysis from image + segmentation mask."""

    THRESHOLDS = {"asymmetry": 0.3, "border": 0.4, "color": 0.35, "diameter": 6.0}

    def analyze(self, image: np.ndarray, mask: Optional[np.ndarray] = None,
                predictions: Optional[dict] = None) -> ABCDEReport:
        report = ABCDEReport()
        if mask is None:
            # Auto-segment using Otsu
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
            _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        binary = (mask > 127).astype(np.uint8)

        # A — Asymmetry
        report.asymmetry_score = self._compute_asymmetry(binary)

        # B — Border irregularity
        report.border_irregularity = self._compute_border(binary)

        # C — Color variability
        report.color_variability = self._compute_color(image, binary)

        # D — Diameter
        report.diameter_estimate_mm = self._estimate_diameter(binary)

        # Risk assessment
        concerning = []
        if report.asymmetry_score > self.THRESHOLDS["asymmetry"]: concerning.append("Asymmetry")
        if report.border_irregularity > self.THRESHOLDS["border"]: concerning.append("Border")
        if report.color_variability > self.THRESHOLDS["color"]: concerning.append("Color")
        if report.diameter_estimate_mm > self.THRESHOLDS["diameter"]: concerning.append("Diameter")
        report.concerning_criteria = concerning

        n = len(concerning)
        report.risk_level = "HIGH" if n >= 3 else "MEDIUM" if n >= 1 else "LOW"
        return report

    def _compute_asymmetry(self, mask: np.ndarray) -> float:
        h, w = mask.shape
        left, right = mask[:, :w//2], np.fliplr(mask[:, w//2:w//2*2])
        top, bottom = mask[:h//2, :], np.flipud(mask[h//2:h//2*2, :])
        if left.shape != right.shape: right = cv2.resize(right, (left.shape[1], left.shape[0]))
        if top.shape != bottom.shape: bottom = cv2.resize(bottom, (top.shape[1], top.shape[0]))
        lr = 1 - np.sum(left == right) / max(left.size, 1)
        tb = 1 - np.sum(top == bottom) / max(top.size, 1)
        return round(float((lr + tb) / 2), 4)

    def _compute_border(self, mask: np.ndarray) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return 0.0
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        if area <= 0: return 0.0
        circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 1.0
        return round(float(1 - circularity), 4)

    def _compute_color(self, image: np.ndarray, mask: np.ndarray) -> float:
        if image.ndim != 3: return 0.0
        masked_pixels = image[mask > 0]
        if len(masked_pixels) < 10: return 0.0
        std_per_channel = masked_pixels.astype(float).std(axis=0)
        return round(float(std_per_channel.mean() / 128.0), 4)  # Normalized

    def _estimate_diameter(self, mask: np.ndarray, px_per_mm: float = 10.0) -> float:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return 0.0
        cnt = max(contours, key=cv2.contourArea)
        (_, _), (w, h), _ = cv2.minAreaRect(cnt)
        return round(float(max(w, h) / px_per_mm), 1)


# ============================================================
# 5. Explainability Report
# ============================================================

@dataclass
class ExplainabilityReport:
    """Complete explainability report for a single prediction."""
    gradcam_heatmap: Optional[np.ndarray] = None
    gradcam_overlay: Optional[np.ndarray] = None
    attention_map: Optional[np.ndarray] = None
    abcde_report: Optional[ABCDEReport] = None
    top3_predictions: list = field(default_factory=list)
    predicted_class: str = ""
    confidence: float = 0.0
    explanation: str = ""

    @staticmethod
    def generate(model: nn.Module, image: torch.Tensor, class_names: list[str],
                 target_layer: str = "cnn", seg_mask: Optional[np.ndarray] = None) -> "ExplainabilityReport":
        report = ExplainabilityReport()
        model.eval()

        # Prediction
        with torch.no_grad():
            img = image.unsqueeze(0) if image.dim() == 3 else image
            out = model(img)
            logits = out[0] if isinstance(out, tuple) else out
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()

        top3_idx = probs.argsort()[::-1][:3]
        report.top3_predictions = [(class_names[i] if i < len(class_names) else f"class_{i}",
                                    round(float(probs[i]), 4)) for i in top3_idx]
        report.predicted_class = report.top3_predictions[0][0]
        report.confidence = report.top3_predictions[0][1]

        # Grad-CAM
        try:
            cam = GradCAM(model, target_layer)
            report.gradcam_heatmap = cam.generate(image.clone())
            img_np = image.permute(1, 2, 0).cpu().numpy()
            if img_np.max() <= 1: img_np = (img_np * 255).astype(np.uint8)
            report.gradcam_overlay = GradCAM.apply_colormap(report.gradcam_heatmap, img_np)
        except Exception as e:
            logger.warning(f"Grad-CAM failed: {e}")

        # Attention
        try:
            attn = AttentionMapVisualizer.extract_attention(model, image)
            if attn is not None:
                report.attention_map = AttentionMapVisualizer.mean_attention(attn)
        except Exception: pass

        # ABCDE
        try:
            img_np = image.permute(1, 2, 0).cpu().numpy()
            if img_np.max() <= 1: img_np = (img_np * 255).astype(np.uint8)
            analyzer = ABCDEAnalyzer()
            report.abcde_report = analyzer.analyze(img_np, seg_mask)
        except Exception: pass

        # Natural language explanation
        report.explanation = ExplainabilityReport._generate_explanation(report)
        return report

    @staticmethod
    def _generate_explanation(report: "ExplainabilityReport") -> str:
        parts = [f"The model predicts **{report.predicted_class}** with {report.confidence:.0%} confidence."]
        if report.top3_predictions and len(report.top3_predictions) > 1:
            alt = ", ".join(f"{n} ({p:.0%})" for n, p in report.top3_predictions[1:])
            parts.append(f"Alternative considerations: {alt}.")
        if report.abcde_report and report.abcde_report.concerning_criteria:
            criteria = ", ".join(report.abcde_report.concerning_criteria)
            parts.append(f"ABCDE analysis flags: {criteria}. Risk level: {report.abcde_report.risk_level}.")
        parts.append("This is an AI-assisted analysis. Please consult a dermatologist for definitive diagnosis.")
        return " ".join(parts)

    def to_dict(self) -> dict:
        d = {"predicted_class": self.predicted_class, "confidence": self.confidence,
             "top3": self.top3_predictions, "explanation": self.explanation}
        if self.abcde_report:
            d["abcde"] = {"asymmetry": self.abcde_report.asymmetry_score,
                          "border": self.abcde_report.border_irregularity,
                          "color": self.abcde_report.color_variability,
                          "diameter_mm": self.abcde_report.diameter_estimate_mm,
                          "risk_level": self.abcde_report.risk_level,
                          "concerning": self.abcde_report.concerning_criteria}
        return d


# ============================================================
# 6. Similar Case Retriever
# ============================================================

@dataclass
class SimilarCase:
    image_path: str; predicted_class: str; similarity_score: float; anonymized: bool = True

class SimilarCaseRetriever:
    """FAISS-based similar case retrieval from a reference atlas."""
    def __init__(self):
        self.index = None; self.metadata: list[dict] = []

    def build_index(self, model: nn.Module, dataloader, device: str = "cpu") -> int:
        """Build FAISS index from dataset features."""
        model.eval(); model.to(device)
        all_features, all_meta = [], []
        with torch.no_grad():
            for batch in dataloader:
                images = batch[0].to(device)
                if hasattr(model, 'forward_features'):
                    feats = model.forward_features(images)
                else:
                    out = model(images); feats = out[0] if isinstance(out, tuple) else out
                feats = F.normalize(feats, dim=1).cpu().numpy()
                all_features.append(feats)
                meta = batch[2] if len(batch) > 2 else [{}] * len(images)
                labels = batch[1]
                for i in range(len(images)):
                    m = meta[i] if isinstance(meta, list) else {}
                    all_meta.append({"path": m.get("original_path", ""), "label": int(labels[i])})

        features = np.concatenate(all_features).astype(np.float32)
        self.metadata = all_meta

        try:
            import faiss
            dim = features.shape[1]
            self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim on normalized vectors)
            self.index.add(features)
        except ImportError:
            # Fallback: store features for brute-force
            self._features = features
            self.index = "numpy"
        logger.info(f"Built index: {len(self.metadata)} cases, dim={features.shape[1]}")
        return len(self.metadata)

    def retrieve(self, model: nn.Module, image: torch.Tensor, k: int = 5,
                 class_names: Optional[list[str]] = None, device: str = "cpu") -> list[SimilarCase]:
        if self.index is None: return []
        if image.dim() == 3: image = image.unsqueeze(0)
        model.eval(); model.to(device)
        with torch.no_grad():
            if hasattr(model, 'forward_features'):
                feat = model.forward_features(image.to(device))
            else:
                out = model(image.to(device)); feat = out[0] if isinstance(out, tuple) else out
            feat = F.normalize(feat, dim=1).cpu().numpy().astype(np.float32)

        if self.index == "numpy":
            sims = self._features @ feat.T
            top_k = sims[:, 0].argsort()[::-1][:k]
            results = []
            for idx in top_k:
                m = self.metadata[idx]
                label = class_names[m["label"]] if class_names and m["label"] < len(class_names) else str(m["label"])
                results.append(SimilarCase(m["path"], label, float(sims[idx, 0])))
        else:
            import faiss
            D, I = self.index.search(feat, k)
            results = []
            for j in range(k):
                idx = int(I[0, j]); m = self.metadata[idx]
                label = class_names[m["label"]] if class_names and m["label"] < len(class_names) else str(m["label"])
                results.append(SimilarCase(m["path"], label, float(D[0, j])))
        return results
