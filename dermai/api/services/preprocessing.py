"""
DermAI — Preprocessing Service
Backend service to handle image preprocessing requests.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
from src.preprocessing.segmentation import IntelligentPreprocessor, PreprocessingResult

logger = logging.getLogger("dermai.api.preprocessing")

class PreprocessingService:
    """Service layer for image preprocessing."""

    def __init__(
        self,
        segmentation_model: Optional[str] = None,
        detection_model: Optional[str] = None,
    ) -> None:
        """Initialize the preprocessor with optional model paths."""
        self.preprocessor = IntelligentPreprocessor(
            segmentation_model_path=segmentation_model,
            detection_model_path=detection_model,
        )

    async def process_image(
        self,
        image_path_or_array: Union[str, Path, np.ndarray],
    ) -> PreprocessingResult:
        """Run the full preprocessing pipeline on an image.
        
        This includes:
        - Quality assessment
        - Artifact removal
        - Skin segmentation
        - Lesion detection & ROI extraction
        - Color normalization & Multi-scale preparation
        """
        try:
            # Note: process() is a synchronous call.
            # In a production environment with high load, this might be offloaded to a task queue like Celery.
            result = self.preprocessor.process(image_path_or_array)
            return result
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise RuntimeError(f"Failed to preprocess image: {e}")

    def get_status(self) -> dict:
        """Get the status of the preprocessing modules (which models are loaded)."""
        return {
            "segmentation_model_loaded": self.preprocessor.skin_segmenter.model_loaded,
            "detection_model_loaded": self.preprocessor.lesion_detector.model_loaded,
            "skip_quality": self.preprocessor.skip_quality,
            "skip_artifacts": self.preprocessor.skip_artifacts,
        }
