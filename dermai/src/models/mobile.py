"""
DermAI — Mobile/Edge Model & Knowledge Distillation
Lightweight student models for on-device inference with distillation training.

Models:
    - MobileViTSkin: MobileViT-S backbone (~5.6M params, <25MB)
    - EfficientFormerSkin: EfficientFormer-L1 backbone (~12M params)

Training:
    - KnowledgeDistillationLoss: CE + KL-divergence with temperature
    - DistillationTrainer: Train student from frozen teacher

Export:
    - ModelOptimizer: INT8 quantization, ONNX, TFLite, CoreML

Usage:
    from src.models.mobile import MobileViTSkin, KnowledgeDistillationLoss

    student = MobileViTSkin(num_classes=24)
    kd_loss = KnowledgeDistillationLoss(alpha=0.5, temperature=4.0)
    loss = kd_loss(student_logits, teacher_logits, labels)
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dermai.models.mobile")


# ============================================================
# Mobile Model Config
# ============================================================

@dataclass
class MobileModelConfig:
    """Configuration for mobile models with target constraints."""

    model_type: str = "mobilevit_s"  # 'mobilevit_s' or 'efficientformer_l1'
    num_classes: int = 24
    num_attributes: int = 7
    img_size: int = 224
    pretrained: bool = True
    target_latency_ms: float = 50.0
    target_size_mb: float = 25.0
    target_accuracy: float = 0.85
    dropout: float = 0.2

    def validate(self, model: nn.Module) -> dict[str, bool]:
        """Check if model meets target constraints.

        Returns:
            Dict of constraint → pass/fail.
        """
        # Model size
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        size_mb = (param_bytes + buffer_bytes) / (1024 * 1024)

        # Parameter count
        num_params = sum(p.numel() for p in model.parameters()) / 1e6

        results = {
            "size_under_target": size_mb <= self.target_size_mb,
            "model_size_mb": round(size_mb, 2),
            "num_params_M": round(num_params, 2),
        }

        # Latency check (CPU only, approximate)
        model.eval()
        x = torch.randn(1, 3, self.img_size, self.img_size)
        times = []
        with torch.no_grad():
            for _ in range(10):
                t0 = time.perf_counter()
                _ = model(x)
                times.append((time.perf_counter() - t0) * 1000)

        avg_latency = sum(times[2:]) / len(times[2:])  # Skip warmup
        results["latency_ms"] = round(avg_latency, 2)
        results["latency_under_target"] = avg_latency <= self.target_latency_ms

        return results


# ============================================================
# 1. MobileViTSkin
# ============================================================

class MobileViTSkin(nn.Module):
    """Lightweight MobileViT-S model for mobile deployment.

    Backbone: MobileViT-S (~5.6M params, feature_dim=640)
    Target: <50ms CPU inference, <25MB model size.

    Args:
        num_classes: Number of disease classes.
        num_attributes: Number of lesion attributes.
        pretrained: Use pretrained weights.
        dropout: Dropout rate in classification head.
    """

    def __init__(
        self,
        num_classes: int = 24,
        num_attributes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        import timm
        self.backbone = timm.create_model(
            "mobilevitv2_050",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        # Determine feature dim dynamically
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            self._feature_dim = self.backbone(dummy).shape[1]

        # Classification head
        self.disease_head = nn.Sequential(
            nn.Linear(self._feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Attribute head
        self.attribute_head = nn.Sequential(
            nn.Linear(self._feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_attributes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_feature_dim(self) -> int:
        return self._feature_dim


# ============================================================
# 2. EfficientFormerSkin
# ============================================================

class EfficientFormerSkin(nn.Module):
    """EfficientFormer-L1 model for mobile deployment.

    Backbone: EfficientFormer-L1 (~12M params, feature_dim=448)
    Slightly larger than MobileViT but more accurate.

    Args:
        num_classes: Number of disease classes.
        num_attributes: Number of lesion attributes.
        pretrained: Use pretrained weights.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        num_classes: int = 24,
        num_attributes: int = 7,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        import timm
        self.backbone = timm.create_model(
            "efficientformer_l1",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        # Determine feature dim dynamically
        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            self._feature_dim = self.backbone(dummy).shape[1]

        # Classification head
        self.disease_head = nn.Sequential(
            nn.Linear(self._feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

        # Attribute head
        self.attribute_head = nn.Sequential(
            nn.Linear(self._feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_attributes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        disease_logits = self.disease_head(features)
        attr_logits = self.attribute_head(features)
        return disease_logits, attr_logits

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_feature_dim(self) -> int:
        return self._feature_dim


# ============================================================
# 3. Knowledge Distillation Loss
# ============================================================

class KnowledgeDistillationLoss(nn.Module):
    """Combined CE + KL-divergence distillation loss.

    L = alpha * CE(student, true_labels)
      + (1 - alpha) * T² * KL(softmax(student/T), softmax(teacher/T))

    The temperature T softens the probability distributions, allowing the
    student to learn from the teacher's "dark knowledge" (relationships
    between non-target classes).

    Args:
        alpha: Weight for hard (CE) loss. (1-alpha) for soft (KL) loss.
        temperature: Softmax temperature for distillation.
        reduction: Loss reduction method.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        temperature: float = 4.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(reduction=reduction)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        true_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute distillation loss.

        Args:
            student_logits: Student model output (B, num_classes).
            teacher_logits: Teacher model output (B, num_classes). Detached.
            true_labels: Ground truth labels (B,).

        Returns:
            Combined loss scalar.
        """
        # Hard loss: CE with true labels
        hard_loss = self.ce_loss(student_logits, true_labels)

        # Soft loss: KL divergence with temperature scaling
        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=1)
        teacher_soft = F.softmax(teacher_logits.detach() / T, dim=1)

        soft_loss = F.kl_div(
            student_soft, teacher_soft,
            reduction="batchmean",
        ) * (T * T)

        # Combined loss
        total = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
        return total

    @staticmethod
    def intermediate_distillation_loss(
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
    ) -> torch.Tensor:
        """MSE loss between intermediate feature representations.

        Useful for deeper alignment between student and teacher.

        Args:
            student_features: Student intermediate features (B, D_s).
            teacher_features: Teacher intermediate features (B, D_t).

        Returns:
            MSE loss scalar.
        """
        # Project student features to match teacher dim if needed
        if student_features.shape != teacher_features.shape:
            # Simple linear projection (should be a learnable module in practice)
            teacher_features = F.adaptive_avg_pool1d(
                teacher_features.unsqueeze(1),
                student_features.shape[1],
            ).squeeze(1)

        return F.mse_loss(student_features, teacher_features.detach())


# ============================================================
# 4. Distillation Trainer
# ============================================================

class DistillationTrainer:
    """Training loop for knowledge distillation.

    Freezes the teacher model and trains only the student.

    Args:
        student: Student model.
        teacher: Teacher model (frozen).
        kd_loss: KnowledgeDistillationLoss instance.
        optimizer: Student optimizer.
        device: Training device.
        use_feature_distillation: Whether to add intermediate feature loss.
        feature_loss_weight: Weight for feature distillation loss.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        kd_loss: Optional[KnowledgeDistillationLoss] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str = "cpu",
        use_feature_distillation: bool = False,
        feature_loss_weight: float = 0.1,
    ) -> None:
        self.student = student.to(device)
        self.teacher = teacher.to(device)
        self.teacher.eval()

        # Freeze teacher
        for param in self.teacher.parameters():
            param.requires_grad = False

        self.kd_loss = kd_loss or KnowledgeDistillationLoss()
        self.optimizer = optimizer
        self.device = device
        self.use_feature_distillation = use_feature_distillation
        self.feature_loss_weight = feature_loss_weight

        # Feature hooks for intermediate distillation
        self._student_features: Optional[torch.Tensor] = None
        self._teacher_features: Optional[torch.Tensor] = None

        if use_feature_distillation:
            self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks for feature extraction."""
        def student_hook(module, input, output):
            self._student_features = output

        def teacher_hook(module, input, output):
            self._teacher_features = output

        # Hook into backbone output (works for timm models)
        if hasattr(self.student, "backbone"):
            self.student.backbone.register_forward_hook(student_hook)
        if hasattr(self.teacher, "backbone"):
            self.teacher.backbone.register_forward_hook(teacher_hook)

    def train_step(
        self,
        batch: tuple,
    ) -> dict[str, float]:
        """Single training step.

        Args:
            batch: Tuple of (images, labels, ...).

        Returns:
            Dict with loss breakdown: total, hard, soft, feature.
        """
        images = batch[0].to(self.device)
        labels = batch[1].to(self.device)

        self.student.train()

        # Forward passes
        student_output = self.student(images)
        student_logits = student_output[0] if isinstance(student_output, tuple) else student_output

        with torch.no_grad():
            teacher_output = self.teacher(images)
            teacher_logits = teacher_output[0] if isinstance(teacher_output, tuple) else teacher_output

        # KD loss
        total_loss = self.kd_loss(student_logits, teacher_logits, labels)
        loss_dict = {"total": total_loss.item()}

        # Feature distillation
        if self.use_feature_distillation and self._student_features is not None:
            feat_loss = KnowledgeDistillationLoss.intermediate_distillation_loss(
                self._student_features, self._teacher_features
            )
            total_loss = total_loss + self.feature_loss_weight * feat_loss
            loss_dict["feature"] = feat_loss.item()

        # Backward
        if self.optimizer is not None:
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), max_norm=1.0)
            self.optimizer.step()

        loss_dict["total"] = total_loss.item()
        return loss_dict


# ============================================================
# 5. Model Optimizer (Post-Training)
# ============================================================

class ModelOptimizer:
    """Post-training model optimization for deployment."""

    @staticmethod
    def quantize_int8(
        model: nn.Module,
        calibration_dataloader: Optional[Any] = None,
    ) -> nn.Module:
        """Quantize model to INT8 using PyTorch static quantization.

        Args:
            model: Float32 model.
            calibration_dataloader: DataLoader for calibration (representative data).

        Returns:
            INT8 quantized model.
        """
        model.eval()
        model.cpu()

        # Fuse modules where possible
        try:
            model = torch.quantization.fuse_modules(model, [])
        except Exception:
            pass

        # Set quantization config
        model.qconfig = torch.quantization.get_default_qconfig("fbgemm")
        torch.quantization.prepare(model, inplace=True)

        # Calibrate with representative data
        if calibration_dataloader is not None:
            with torch.no_grad():
                for i, batch in enumerate(calibration_dataloader):
                    images = batch[0]
                    model(images)
                    if i >= 100:  # 100 batches of calibration
                        break

        # Convert to quantized model
        torch.quantization.convert(model, inplace=True)

        logger.info("Model quantized to INT8")
        return model

    @staticmethod
    def export_onnx(
        model: nn.Module,
        save_path: str,
        input_shape: tuple = (1, 3, 224, 224),
        opset_version: int = 13,
    ) -> str:
        """Export model to ONNX format.

        Args:
            model: PyTorch model.
            save_path: Output .onnx file path.
            input_shape: Input tensor shape.
            opset_version: ONNX opset version.

        Returns:
            Path to saved ONNX model.
        """
        model.eval()
        model.cpu()

        dummy_input = torch.randn(*input_shape)

        # Handle multi-output models
        class WrapperModel(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, x):
                out = self.m(x)
                return out[0] if isinstance(out, tuple) else out

        wrapper = WrapperModel(model)

        save_path = str(save_path)
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)

        torch.onnx.export(
            wrapper,
            dummy_input,
            save_path,
            opset_version=opset_version,
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={
                "image": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
        )

        size_mb = os.path.getsize(save_path) / (1024 * 1024)
        logger.info(f"ONNX model saved: {save_path} ({size_mb:.1f} MB)")
        return save_path

    @staticmethod
    def export_tflite(onnx_path: str, save_path: str) -> str:
        """Convert ONNX model to TFLite format.

        Requires: onnx, onnx-tf, tensorflow

        Args:
            onnx_path: Input .onnx file path.
            save_path: Output .tflite file path.

        Returns:
            Path to saved TFLite model.
        """
        try:
            import onnx
            from onnx_tf.backend import prepare
            import tensorflow as tf

            onnx_model = onnx.load(onnx_path)
            tf_rep = prepare(onnx_model)

            # Save as SavedModel, then convert to TFLite
            tf_saved_path = save_path.replace(".tflite", "_saved_model")
            tf_rep.export_graph(tf_saved_path)

            converter = tf.lite.TFLiteConverter.from_saved_model(tf_saved_path)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()

            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(tflite_model)

            size_mb = len(tflite_model) / (1024 * 1024)
            logger.info(f"TFLite model saved: {save_path} ({size_mb:.1f} MB)")
            return save_path

        except ImportError as e:
            logger.error(f"TFLite export requires: onnx, onnx-tf, tensorflow. Missing: {e}")
            raise

    @staticmethod
    def export_coreml(model: nn.Module, save_path: str, img_size: int = 224) -> str:
        """Export model to CoreML format for iOS deployment.

        Requires: coremltools

        Args:
            model: PyTorch model.
            save_path: Output .mlmodel file path.
            img_size: Input image size.

        Returns:
            Path to saved CoreML model.
        """
        try:
            import coremltools as ct

            model.eval()
            model.cpu()
            dummy = torch.randn(1, 3, img_size, img_size)

            traced = torch.jit.trace(model, dummy)
            mlmodel = ct.convert(
                traced,
                inputs=[ct.ImageType(name="image", shape=(1, 3, img_size, img_size))],
            )

            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            mlmodel.save(save_path)

            logger.info(f"CoreML model saved: {save_path}")
            return save_path

        except ImportError:
            logger.error("CoreML export requires: coremltools")
            raise

    @staticmethod
    def benchmark_mobile(
        model: nn.Module,
        img_size: int = 224,
        num_runs: int = 100,
        device: str = "cpu",
    ) -> dict[str, float]:
        """Benchmark model inference latency.

        Args:
            model: PyTorch model.
            img_size: Input image size.
            num_runs: Number of inference runs.
            device: Device ('cpu' for mobile simulation).

        Returns:
            Dict with: avg_latency_ms, min_latency_ms, max_latency_ms,
                       p95_latency_ms, model_size_mb.
        """
        model.eval()
        model.to(device)

        x = torch.randn(1, 3, img_size, img_size, device=device)

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                _ = model(x)

        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                t0 = time.perf_counter()
                _ = model(x)
                times.append((time.perf_counter() - t0) * 1000)

        import numpy as np
        times_array = np.array(times)

        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
        size_mb = (param_bytes + buffer_bytes) / (1024 * 1024)

        return {
            "avg_latency_ms": round(float(times_array.mean()), 2),
            "min_latency_ms": round(float(times_array.min()), 2),
            "max_latency_ms": round(float(times_array.max()), 2),
            "p95_latency_ms": round(float(np.percentile(times_array, 95)), 2),
            "model_size_mb": round(size_mb, 2),
            "num_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        }
