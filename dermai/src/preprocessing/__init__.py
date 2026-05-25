"""DermAI Preprocessing Package.

Modules:
    - quality: Image quality assessment (blur, brightness, skin coverage)
    - artifact_removal: Hair, ruler, ink, highlight removal
    - color_normalization: Color constancy, CLAHE, stain normalization
    - segmentation: Skin segmentation, lesion detection, ROI extraction
"""

from src.preprocessing.quality import QualityAssessor, QualityReport
from src.preprocessing.artifact_removal import ArtifactRemover, ProcessingResult
from src.preprocessing.color_normalization import ColorNormalizer
from src.preprocessing.segmentation import (
    SkinSegmenter,
    LesionDetector,
    IntelligentPreprocessor,
    BoundingBox,
    PreprocessingResult,
)

__all__ = [
    "QualityAssessor",
    "QualityReport",
    "ArtifactRemover",
    "ProcessingResult",
    "ColorNormalizer",
    "SkinSegmenter",
    "LesionDetector",
    "IntelligentPreprocessor",
    "BoundingBox",
    "PreprocessingResult",
]
