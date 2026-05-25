"""
DermAI — Keras Ensemble Inference Service

Loads the 4 trained TensorFlow/Keras models and runs ensemble inference
across the 23 Dermnet disease classes.

Models:
  1. mbNetV2model2.keras   — MobileNetV2-based
  2. full_model_legacy.h5  — Legacy CNN
  3. full_model.keras      — Full Model (primary)
  4. fixed_model.h5        — Fixed Model (highest accuracy)
"""

import os
import logging
import uuid
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger("dermai.api.keras_ensemble")

DERMNET_23_CLASSES = [
    "Acne and Rosacea", "Actinic Keratosis and Basal Cell Carcinoma",
    "Atopic Dermatitis", "Bullous Disease", "Cellulitis Impetigo and Bacterial Infections",
    "Eczema", "Exanthems and Drug Eruptions", "Hair Loss Alopecia and Hair Diseases",
    "Herpes HPV and STDs", "Light Diseases and Disorders of Pigmentation",
    "Lupus and Connective Tissue diseases", "Melanoma Skin Cancer Nevi and Moles",
    "Nail Fungus and Nail Disease", "Poison Ivy and Contact Dermatitis",
    "Psoriasis Lichen Planus and related diseases", "Scabies Lyme Disease and Infestations and Bites",
    "Seborrheic Keratoses and Benign Tumors", "Systemic Disease",
    "Tinea Ringworm Candidiasis and Fungal Infections", "Urticaria Hives",
    "Vascular Tumors", "Vasculitis", "Warts Molluscum and Viral Infections"
]

MODEL_CONFIGS = [
    {"filename": "mbNetV2model2.keras",  "display_name": "MobileNetV2 (mbNetV2model2)", "weight": 0.20},
    {"filename": "full_model_legacy.h5", "display_name": "Legacy CNN (full_model_legacy)", "weight": 0.20},
    {"filename": "full_model.keras",     "display_name": "Full Model (full_model)",       "weight": 0.30},
    {"filename": "fixed_model.h5",       "display_name": "Fixed Model (fixed_model)",     "weight": 0.30},
]


def get_risk_level(disease_name: str) -> str:
    lower = disease_name.lower()
    if "melanoma" in lower or "carcinoma" in lower:
        return "URGENT"
    elif "psoriasis" in lower or "lupus" in lower or "herpes" in lower or "vasculitis" in lower:
        return "HIGH"
    elif "acne" in lower or "eczema" in lower or "seborrheic" in lower or "tinea" in lower:
        return "LOW"
    return "MEDIUM"


class KerasEnsembleInferenceService:
    """Loads and serves predictions from 4 Keras/H5 skin disease models."""

    def __init__(self, models_dir: str = None):
        self.models: List[Dict[str, Any]] = []
        self._loaded = False

        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
        self.models_dir = os.path.abspath(models_dir)

    def load_models(self) -> None:
        """Load all 4 Keras/H5 models from disk."""
        if self._loaded:
            return

        import tensorflow as tf

        # Suppress TF info logs during loading
        tf.get_logger().setLevel("WARNING")

        loaded_count = 0
        for cfg in MODEL_CONFIGS:
            model_path = os.path.join(self.models_dir, cfg["filename"])
            if not os.path.exists(model_path):
                logger.warning(f"Model file not found: {model_path}")
                continue

            try:
                logger.info(f"Loading {cfg['display_name']} from {model_path}...")
                model = tf.keras.models.load_model(model_path, compile=False)

                # Determine input shape from model
                input_shape = model.input_shape
                if isinstance(input_shape, list):
                    input_shape = input_shape[0]
                img_size = input_shape[1] if input_shape[1] is not None else 224

                self.models.append({
                    "model": model,
                    "name": cfg["display_name"],
                    "weight": cfg["weight"],
                    "img_size": img_size,
                })
                loaded_count += 1
                logger.info(f"✓ Loaded {cfg['display_name']} (input: {img_size}x{img_size})")
            except Exception as e:
                logger.error(f"Failed to load {cfg['display_name']}: {e}")

        if loaded_count == 0:
            raise RuntimeError("No Keras models could be loaded!")

        # Re-normalize weights based on loaded models only
        total_weight = sum(m["weight"] for m in self.models)
        for m in self.models:
            m["weight"] /= total_weight

        self._loaded = True
        logger.info(f"✓ Ensemble ready: {loaded_count}/{len(MODEL_CONFIGS)} models loaded")

    def health_check(self) -> bool:
        return self._loaded and len(self.models) > 0

    def _preprocess_image(self, image_bytes: bytes, target_size: int) -> np.ndarray:
        """Decode and preprocess raw image bytes for a model."""
        import tensorflow as tf

        img = tf.image.decode_image(image_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, [target_size, target_size])
        img = tf.cast(img, tf.float32) / 255.0
        return tf.expand_dims(img, 0).numpy()  # (1, H, W, 3)

    def predict(self, image_bytes: bytes, metadata: dict = None, analysis_id: str = None) -> "KerasEnsembleResult":
        """Run ensemble inference on an image.
        
        Args:
            image_bytes: Raw image bytes (JPEG/PNG).
            metadata: Optional metadata dict.
            analysis_id: Optional analysis ID.
            
        Returns:
            KerasEnsembleResult with consensus predictions and per-model breakdown.
        """
        if not self._loaded:
            self.load_models()

        model_breakdown = []
        weighted_probs = np.zeros(len(DERMNET_23_CLASSES), dtype=np.float64)

        for entry in self.models:
            model = entry["model"]
            name = entry["name"]
            weight = entry["weight"]
            img_size = entry["img_size"]

            try:
                img_array = self._preprocess_image(image_bytes, img_size)
                raw_preds = model.predict(img_array, verbose=0)

                # Handle models that output multiple heads
                if isinstance(raw_preds, list):
                    probs = raw_preds[0]
                else:
                    probs = raw_preds

                probs = probs.flatten()

                # If model outputs logits (no softmax), apply softmax
                if probs.min() < 0 or probs.sum() > 1.5:
                    import tensorflow as tf
                    probs = tf.nn.softmax(probs).numpy()

                # Ensure we have 23 classes (trim or pad if needed)
                if len(probs) > len(DERMNET_23_CLASSES):
                    probs = probs[:len(DERMNET_23_CLASSES)]
                elif len(probs) < len(DERMNET_23_CLASSES):
                    padded = np.zeros(len(DERMNET_23_CLASSES))
                    padded[:len(probs)] = probs
                    probs = padded

                # Normalize
                probs = probs / (probs.sum() + 1e-10)

                # Build per-model top-5 predictions
                top_indices = np.argsort(probs)[::-1][:5]
                top_preds = [{
                    "class_name": DERMNET_23_CLASSES[i],
                    "probability": float(probs[i]),
                    "risk_category": get_risk_level(DERMNET_23_CLASSES[i]),
                } for i in top_indices]

                model_breakdown.append({
                    "model_name": name,
                    "top_predictions": top_preds,
                })

                weighted_probs += probs * weight

            except Exception as e:
                logger.error(f"Inference failed for {name}: {e}")
                model_breakdown.append({
                    "model_name": name,
                    "top_predictions": [],
                    "error": str(e),
                })

        # Build consensus from weighted average
        weighted_probs = weighted_probs / (weighted_probs.sum() + 1e-10)
        top_indices = np.argsort(weighted_probs)[::-1][:5]

        top_consensus = [{
            "class_name": DERMNET_23_CLASSES[i],
            "probability": float(weighted_probs[i]),
            "risk_category": get_risk_level(DERMNET_23_CLASSES[i]),
        } for i in top_indices]

        return KerasEnsembleResult(
            top_predictions=top_consensus,
            model_breakdown=model_breakdown,
            analysis_id=analysis_id,
        )


class KerasEnsembleResult:
    """Structured result from ensemble inference, compatible with DB schema."""

    def __init__(self, top_predictions: list, model_breakdown: list, analysis_id: str = None):
        self.id = analysis_id or str(uuid.uuid4())
        self.analysis_id = self.id
        self.image_url = None

        self.top_predictions = top_predictions
        self.model_breakdown = model_breakdown

        primary = top_predictions[0] if top_predictions else {"class_name": "Unknown", "probability": 0.0, "risk_category": "UNKNOWN"}

        self.consensus_prediction = {
            "disease": primary["class_name"],
            "probability": round(primary["probability"], 4),
            "risk_level": primary["risk_category"],
        }
        self.primary_prediction = self.consensus_prediction
        self.risk_level = primary["risk_category"]

        # Compute agreement-based uncertainty
        if model_breakdown:
            top_classes = [
                mb["top_predictions"][0]["class_name"]
                for mb in model_breakdown
                if mb.get("top_predictions")
            ]
            agreement = top_classes.count(primary["class_name"]) / max(len(top_classes), 1)
            uncertainty_score = round(1.0 - agreement, 4)
        else:
            uncertainty_score = 1.0

        self.uncertainty = {
            "total": uncertainty_score,
            "level": "HIGH" if uncertainty_score > 0.5 else ("MEDIUM" if uncertainty_score > 0.25 else "LOW"),
        }
        self.is_ood = False
        self.explanation = (
            f"Ensemble of {len(model_breakdown)} Keras models predicts "
            f"{primary['class_name']} with {primary['probability']:.1%} confidence."
        )
        self.disclaimer = None
