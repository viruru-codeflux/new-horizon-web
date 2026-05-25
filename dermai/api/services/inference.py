import torch
import torch.nn.functional as F
import numpy as np
import os
import uuid
import cv2
import logging
from typing import Dict, List, Optional, Any, Union
from pathlib import Path

from src.uncertainty.mc_dropout import MonteCarloDropout
from src.uncertainty.ood_detection import EnergyBasedOOD
from src.explainability.visualization import GradCAM
from src.data.label_mapping import LabelMapper
from src.models.hybrid import SkinDiseaseHybridModel
from api.services.storage import SupabaseStorageService
from api.services.preprocessing import PreprocessingService

logger = logging.getLogger("dermai.api.inference")

class ModelLoader:
    """Handles model loading, checkpointing, and warm-up."""
    def __init__(self):
        self.model = None
        self.class_names = []
        self.device = "cpu"

    def load_from_config(self, checkpoint_path, model_name, num_classes, device):
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize the hybrid model
        self.model = SkinDiseaseHybridModel(num_classes=num_classes)
        
        # Load weights if checkpoint exists
        if os.path.exists(checkpoint_path):
            try:
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                logger.info(f"Loaded model checkpoint from {checkpoint_path}")
            except Exception as e:
                logger.error(f"Failed to load checkpoint: {e}")
        else:
            logger.warning(f"No checkpoint found at {checkpoint_path}. Using uninitialized weights.")
            
        self.model.to(self.device)
        self.model.eval()
        
        # Get canonical class names
        mapper = LabelMapper()
        self.class_names = [mapper.get_class_name(i) for i in range(num_classes)]

    def warm_up(self):
        if self.model is not None:
            dummy = torch.randn(1, 3, 384, 384).to(self.device)
            with torch.no_grad():
                self.model(dummy)
            logger.info("Model warm-up complete.")

    def health_check(self) -> bool:
        return self.model is not None

class InferenceService:
    def __init__(
        self, 
        model_loader: ModelLoader,
        cache_service: Any = None,
        preprocessing_service: Optional[PreprocessingService] = None
    ):
        self.model = model_loader.model
        self.class_names = model_loader.class_names
        self.device = model_loader.device
        self.cache = cache_service
        self.preprocessor = preprocessing_service or PreprocessingService()
        
        # Initialize Trustworthy AI modules
        self.mc_dropout = MonteCarloDropout(self.model, n_passes=10)
        self.ood_detector = EnergyBasedOOD(threshold=-12.0)
        self.gradcam = GradCAM(self.model, target_layer="cnn") 
        
        self.storage = SupabaseStorageService()
        self.label_mapper = LabelMapper()

    async def run_inference(self, image_data: Union[str, bytes, np.ndarray]) -> Dict[str, Any]:
        """Unified inference pipeline covering OOD, Uncertainty, and Explainability."""
        
        # 1. Image loading and preprocessing
        if isinstance(image_data, bytes):
            # Convert bytes to numpy array for the preprocessor
            nparr = np.frombuffer(image_data, np.uint8)
            img_array = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
            prep_result = await self.preprocessor.process_image(img_array)
        else:
            prep_result = await self.preprocessor.process_image(image_data)

        img_tensor = prep_result.tensor.to(self.device)
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)

        # 2. OOD Detection
        with torch.no_grad():
            self.model.eval()
            outputs = self.model(img_tensor)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            ood_results = self.ood_detector.score(logits)

        # 3. Predict with MC Dropout
        mc_results = self.mc_dropout.predict(img_tensor)
        mean_probs = mc_results["mean_probs"][0] # (num_classes,)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(mean_probs, k=5)
        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            cls_name = self.class_names[idx.item()]
            predictions.append({
                "class_name": cls_name,
                "probability": prob.item(),
                "risk_category": self.label_mapper.get_risk_level(cls_name)
            })
            
        predicted_class = predictions[0]["class_name"]
        
        # 4. Explainability (Grad-CAM)
        heatmap = self.gradcam.generate(img_tensor, class_idx=top_indices[0].item())
        
        # 5. Export Heatmap
        heatmap_url = self._process_and_upload_heatmap(heatmap, prep_result.original_image, predicted_class)

        # 6. Final Result Construction
        return {
            "top_predictions": predictions,
            "risk_level": self.label_mapper.get_risk_level(predicted_class),
            "uncertainty": {
                "total": mc_results["uncertainty_score"],
                "epistemic": mc_results["uncertainty_score"] * 0.8, # Rough split for now
                "aleatoric": mc_results["uncertainty_score"] * 0.2,
                "level": "HIGH" if mc_results["uncertainty_score"] > 0.05 else "LOW",
                "should_abstain": mc_results["uncertainty_score"] > 0.1 or ood_results["is_ood"]
            },
            "is_ood": ood_results["is_ood"],
            "ood_score": ood_results["energy_score"],
            "gradcam_path": heatmap_url,
            "explanation": f"AI models predicts {predicted_class} with {predictions[0]['probability']:.1%} confidence.",
            "model_version": "1.0.0-trustworthy",
            "processing_time_ms": 0.0 # Will be measured in router
        }

    def _process_and_upload_heatmap(self, heatmap, original_img, class_name) -> Optional[str]:
        try:
            if original_img.max() <= 1.0:
                original_img = (original_img * 255).astype(np.uint8)
            
            overlay = GradCAM.apply_colormap(heatmap, original_img)
            tmp_filename = f"heatmap_{uuid.uuid4()}.jpg"
            tmp_path = Path(f"/tmp/{tmp_filename}")
            tmp_path.parent.mkdir(parents=True, exist_ok=True)
            
            overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(tmp_path), overlay_bgr)
            
            with open(tmp_path, "rb") as f:
                url = self.storage.upload_heatmap(f.read(), tmp_filename)
            
            if tmp_path.exists():
                os.remove(tmp_path)
            return url
        except Exception as e:
            logger.error(f"Heatmap upload failed: {e}")
            return None
