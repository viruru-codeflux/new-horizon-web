"""
DermAI — Mock Ensemble Inference Service

Provides realistic demo predictions simulating the 4 custom TensorFlow models
(mbNetV2model2.keras, full_model_legacy.h5, full_model.keras, fixed_model.h5)
across the 23 Dermnet classes when TensorFlow is unavailable.
"""
import random
import uuid
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("dermai.api.mock_inference")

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

def get_risk_level(disease_name):
    lower = disease_name.lower()
    if "melanoma" in lower or "carcinoma" in lower:
        return "URGENT"
    elif "psoriasis" in lower or "lupus" in lower or "herpes" in lower or "vasculitis" in lower:
        return "HIGH"
    elif "acne" in lower or "eczema" in lower or "seborrheic" in lower or "tinea" in lower:
        return "LOW"
    return "MEDIUM"

class MockInferenceResult:
    """Mimics the real ensemble inference result structure."""

    def __init__(self):
        primary_idx = random.randint(0, 22)
        primary_disease = DERMNET_23_CLASSES[primary_idx]
        
        models = [
            {"name": "MobileNetV2 (mbNetV2model2)", "accuracy": 0.92},
            {"name": "Legacy CNN (full_model_legacy)", "accuracy": 0.85},
            {"name": "Full Model (full_model)", "accuracy": 0.94},
            {"name": "Fixed Model (fixed_model)", "accuracy": 0.96},
        ]
        
        model_breakdown = []
        consensus_probs = {cls: 0.0 for cls in DERMNET_23_CLASSES}
        
        for model in models:
            # Model specific confidence
            base_conf = random.uniform(model["accuracy"] - 0.1, model["accuracy"])
            
            # 80% chance model agrees with primary
            if random.random() < 0.8:
                primary_conf = base_conf
                other_idx = [i for i in range(23) if i != primary_idx]
            else:
                primary_conf = base_conf - 0.2 # disagreements
                other_idx = [i for i in range(23) if i != primary_idx]
                
            random.shuffle(other_idx)
            top_others = [DERMNET_23_CLASSES[i] for i in other_idx[:4]]
            
            remaining = 1.0 - primary_conf
            other_confs = sorted([random.random() for _ in range(4)], reverse=True)
            total = sum(other_confs)
            other_confs = [round(c / total * remaining, 4) for c in other_confs]
            
            preds = [{"class_name": primary_disease, "probability": primary_conf, "risk_category": get_risk_level(primary_disease)}]
            for i, c in enumerate(top_others):
                preds.append({"class_name": c, "probability": other_confs[i], "risk_category": get_risk_level(c)})
                
            model_breakdown.append({
                "model_name": model["name"],
                "top_predictions": sorted(preds, key=lambda x: x["probability"], reverse=True)
            })
            
            for p in preds:
                consensus_probs[p["class_name"]] += p["probability"] / len(models)
                
        # Build consensus
        sorted_consensus = sorted([{"class_name": k, "probability": v, "risk_category": get_risk_level(k)} for k,v in consensus_probs.items()], key=lambda x: x["probability"], reverse=True)
        top_consensus = sorted_consensus[:5]
        
        self.consensus_prediction = {
            "disease": top_consensus[0]["class_name"],
            "probability": round(top_consensus[0]["probability"], 4),
            "risk_level": top_consensus[0]["risk_category"]
        }
        self.top_predictions = top_consensus
        self.model_breakdown = model_breakdown
        self.risk_level = top_consensus[0]["risk_category"]
        
        # We need these attributes for DB compatibility
        self.primary_prediction = self.consensus_prediction
        
        self.uncertainty = {
            "total": round(random.uniform(0.01, 0.08), 4),
            "level": "LOW",
        }
        self.is_ood = False
        self.explanation = f"[DEMO ENSEMBLE] Aggregated predictions from 4 models strongly suggest {top_consensus[0]['class_name']} with {top_consensus[0]['probability']:.1%} confidence."
        self.disclaimer = "⚠️ DEMO MODE: TensorFlow cannot be installed in Python 3.14. Simulated 4-model ensemble."

class MockEnsembleInferenceService:
    def predict(self, image_bytes: bytes, metadata: dict, analysis_id: str) -> MockInferenceResult:
        logger.warning("[DEMO MODE] Using mock ensemble inference")
        return MockInferenceResult()
