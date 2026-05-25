"""
DermAI — Skin Segmentation & ROI Extraction Module
Detects skin regions and extracts lesion ROI using model-based and heuristic methods.

Components:
    1. SkinSegmenter — U-Net based skin segmentation (with HSV fallback)
    2. LesionDetector — YOLO-based lesion detection (with heuristic fallback)
    3. IntelligentPreprocessor — Full pipeline combining all preprocessing modules

Usage:
    from src.preprocessing.segmentation import IntelligentPreprocessor

    preprocessor = IntelligentPreprocessor()
    result = preprocessor.process("path/to/image.jpg")
    scales = result.scales_dict  # {'full': ..., 'center': ..., 'macro': ...}
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
from tqdm import tqdm

logger = logging.getLogger("dermai.segmentation")


# ============================================================
# Data Classes
# ============================================================

@dataclass
class BoundingBox:
    """Bounding box for a detected lesion."""
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 0.0
    class_name: str = "lesion"

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    def to_dict(self) -> dict:
        return {
            "x1": self.x1, "y1": self.y1,
            "x2": self.x2, "y2": self.y2,
            "confidence": self.confidence,
            "class_name": self.class_name,
        }


@dataclass
class PreprocessingResult:
    """Full preprocessing pipeline result."""
    scales_dict: dict = field(default_factory=dict)
    quality_report: Optional[object] = None
    lesion_bbox: Optional[BoundingBox] = None
    segmentation_mask: Optional[np.ndarray] = field(default=None, repr=False)
    processing_steps: list = field(default_factory=list)
    time_per_step: dict = field(default_factory=dict)
    image_path: str = ""

    @property
    def total_time_ms(self) -> float:
        return sum(self.time_per_step.values())


# ============================================================
# Component 1: Skin Segmenter
# ============================================================

class SkinSegmenter:
    """Segments skin regions from images.

    Primary method: U-Net with MobileNetV2 encoder (if model weights exist).
    Fallback: HSV-based heuristic segmentation (always available).
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        """Initialize segmenter.

        Args:
            model_path: Path to pretrained U-Net weights (.pth file).
                If None or file doesn't exist, uses HSV fallback.
        """
        self.model = None
        self.model_loaded = False

        if model_path and Path(model_path).exists():
            try:
                self._load_model(model_path)
                self.model_loaded = True
                logger.info(f"Loaded segmentation model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load segmentation model: {e}. Using HSV fallback.")
        else:
            logger.info("No segmentation model provided. Using HSV-based heuristic.")

    def _load_model(self, model_path: str) -> None:
        """Load U-Net model with MobileNetV2 encoder."""
        try:
            import torch
            try:
                import segmentation_models_pytorch as smp
                self.model = smp.Unet(
                    encoder_name="mobilenet_v2",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                    activation="sigmoid",
                )
                state_dict = torch.load(model_path, map_location="cpu")
                self.model.load_state_dict(state_dict)
                self.model.eval()
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self.model.to(self.device)
                self.model_loaded = True
            except ImportError:
                logger.warning("segmentation_models_pytorch not available. Using HSV fallback.")
                self.model = None
        except ImportError:
            logger.warning("torch not available. Using HSV fallback.")
            self.model = None
        except Exception as e:
            logger.warning(f"Error loading segmentation model: {e}. Using HSV fallback.")
            self.model = None
        except ImportError:
            logger.warning("torch/smp not available. Using HSV fallback.")
            self.model = None

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Segment skin region from image.

        Args:
            image: Input RGB image (uint8).

        Returns:
            Binary mask (uint8, 0 or 255), same H×W as input.
        """
        if self.model_loaded and self.model is not None:
            try:
                return self._segment_model(image)
            except Exception as e:
                logger.warning(f"Model segmentation failed: {e}. Falling back to HSV.")
        return self._segment_hsv(image)

    def _segment_model(self, image: np.ndarray) -> np.ndarray:
        """Segment using U-Net model."""
        import torch

        # Preprocess: resize to 256×256, normalize
        img_resized = cv2.resize(image, (256, 256))
        img_float = img_resized.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_float).permute(2, 0, 1).unsqueeze(0)
        img_tensor = img_tensor.to(self.device)

        with torch.no_grad():
            pred = self.model(img_tensor)
            pred = pred.squeeze().cpu().numpy()

        # Threshold and resize back
        mask = (pred > 0.5).astype(np.uint8) * 255
        h, w = image.shape[:2]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return mask

    def _segment_hsv(self, image: np.ndarray) -> np.ndarray:
        """Segment skin using HSV color thresholding.

        Uses multiple HSV ranges to capture skin across Fitzpatrick I-VI.
        Applies morphological cleanup for clean boundaries.

        Returns:
            Binary mask (uint8, 0 or 255).
        """
        img = image.copy()
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)

        # HSV-based skin detection (wide range for all skin tones)
        hsv_mask1 = cv2.inRange(hsv, np.array([0, 15, 50]), np.array([25, 200, 255]))
        hsv_mask2 = cv2.inRange(hsv, np.array([155, 15, 50]), np.array([180, 200, 255]))
        hsv_mask = cv2.bitwise_or(hsv_mask1, hsv_mask2)

        # YCrCb-based skin detection (complementary to HSV)
        ycrcb_mask = cv2.inRange(
            ycrcb,
            np.array([0, 133, 77]),
            np.array([255, 173, 127]),
        )

        # Combine both methods
        combined = cv2.bitwise_or(hsv_mask, ycrcb_mask)

        # Morphological cleanup
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close)

        # Keep only the largest connected component
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned)
        if num_labels > 1:
            # Find largest component (skip background = label 0)
            largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            cleaned = np.where(labels == largest_label, 255, 0).astype(np.uint8)

        return cleaned

    @staticmethod
    def apply_mask(
        image: np.ndarray,
        mask: np.ndarray,
        background: tuple = (0, 0, 0),
    ) -> np.ndarray:
        """Apply binary mask to image.

        Args:
            image: Input RGB image (uint8).
            mask: Binary mask (uint8, 0 or 255).
            background: Background color for masked-out areas.

        Returns:
            Masked image with specified background.
        """
        bg = np.full_like(image, background, dtype=np.uint8)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB) if mask.ndim == 2 else mask
        mask_bool = mask_3ch > 127
        result = np.where(mask_bool, image, bg)
        return result.astype(np.uint8)


# ============================================================
# Component 2: Lesion Detector
# ============================================================

class LesionDetector:
    """Detects skin lesions in images.

    Primary: YOLOv8-nano fine-tuned for lesion detection.
    Fallback: Contour-based heuristic detection.
    """

    def __init__(self, model_path: Optional[str] = None) -> None:
        """Initialize detector.

        Args:
            model_path: Path to YOLOv8 weights file (.pt).
                If None or doesn't exist, uses heuristic fallback.
        """
        self.model = None
        self.model_loaded = False

        if model_path and Path(model_path).exists():
            try:
                self._load_model(model_path)
                self.model_loaded = True
                logger.info(f"Loaded detection model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load detection model: {e}. Using heuristic.")
        else:
            logger.info("No detection model provided. Using contour-based heuristic.")

    def _load_model(self, model_path: str) -> None:
        """Load YOLOv8 model."""
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            self.model_loaded = True
        except ImportError:
            logger.warning("ultralytics not available. Using heuristic fallback.")
            self.model = None
        except Exception as e:
            logger.warning(f"Error loading detection model: {e}. Using heuristic fallback.")
            self.model = None

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        """Detect lesions in the image.

        Args:
            image: Input RGB image (uint8).

        Returns:
            List of BoundingBox detections, sorted by confidence (highest first).
        """
        if self.model_loaded and self.model is not None:
            try:
                return self._detect_model(image)
            except Exception as e:
                logger.warning(f"Model detection failed: {e}. Falling back to heuristic.")
        return self._detect_heuristic(image)

    def _detect_model(self, image: np.ndarray) -> list[BoundingBox]:
        """Detect using YOLO model."""
        results = self.model(image, verbose=False)
        detections = []

        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                    detections.append(BoundingBox(
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        confidence=conf,
                        class_name=result.names.get(cls, "lesion"),
                    ))

        detections.sort(key=lambda b: b.confidence, reverse=True)
        return detections

    def _detect_heuristic(self, image: np.ndarray) -> list[BoundingBox]:
        """Detect lesion using contour-based heuristic.

        Algorithm:
            1. Convert to grayscale and blur
            2. Apply Otsu thresholding (separate lesion from skin)
            3. Find contours
            4. Filter by area (ignore tiny noise and full-image contours)
            5. Return bounding boxes from significant contours
        """
        img = image.copy()
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255).astype(np.uint8)

        h, w = img.shape[:2]
        total_area = h * w

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        # Otsu thresholding
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        min_area = total_area * 0.01   # At least 1% of image
        max_area = total_area * 0.90   # At most 90% of image

        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area <= area <= max_area:
                x, y, bw, bh = cv2.boundingRect(contour)
                # Confidence based on area ratio and circularity
                circularity = 4 * np.pi * area / (cv2.arcLength(contour, True) ** 2 + 1e-6)
                confidence = min(0.9, circularity * 0.7 + (area / total_area) * 0.3)

                detections.append(BoundingBox(
                    x1=x, y1=y, x2=x + bw, y2=y + bh,
                    confidence=round(confidence, 3),
                    class_name="lesion",
                ))

        # If no detections, return center crop as fallback
        if not detections:
            margin_x = w // 6
            margin_y = h // 6
            detections.append(BoundingBox(
                x1=margin_x, y1=margin_y,
                x2=w - margin_x, y2=h - margin_y,
                confidence=0.3,
                class_name="lesion_fallback",
            ))

        detections.sort(key=lambda b: b.confidence, reverse=True)
        return detections

    def get_primary_lesion(self, image: np.ndarray) -> BoundingBox:
        """Get the highest-confidence detection.

        Args:
            image: Input RGB image (uint8).

        Returns:
            BoundingBox of the primary (most confident) lesion.
        """
        detections = self.detect(image)
        return detections[0]  # Already sorted by confidence

    def extract_roi(
        self,
        image: np.ndarray,
        bbox: BoundingBox,
        padding: float = 0.15,
    ) -> np.ndarray:
        """Extract ROI with padding around bounding box.

        Adds `padding` fraction of extra context around the detection,
        clipping to image boundaries.

        Args:
            image: Input RGB image (uint8).
            bbox: Bounding box to extract.
            padding: Fraction of bbox dimensions to add as padding.

        Returns:
            Cropped ROI image (uint8 RGB).
        """
        h, w = image.shape[:2]

        pad_x = int(bbox.width * padding)
        pad_y = int(bbox.height * padding)

        x1 = max(0, bbox.x1 - pad_x)
        y1 = max(0, bbox.y1 - pad_y)
        x2 = min(w, bbox.x2 + pad_x)
        y2 = min(h, bbox.y2 + pad_y)

        roi = image[y1:y2, x1:x2]
        return roi.copy()


# ============================================================
# Component 3: Intelligent Preprocessor
# ============================================================

def _process_single_image(args: tuple) -> dict:
    """Process a single image (for multiprocessing). Top-level function for pickling."""
    path, config = args
    try:
        preprocessor = IntelligentPreprocessor(**config)
        result = preprocessor.process(path)
        return {
            "image_path": str(path),
            "status": "success",
            "verdict": result.quality_report.verdict if result.quality_report else "N/A",
            "total_time_ms": result.total_time_ms,
            "steps": result.processing_steps,
            "bbox": result.lesion_bbox.to_dict() if result.lesion_bbox else None,
        }
    except Exception as e:
        return {
            "image_path": str(path),
            "status": "error",
            "error": str(e),
        }


class IntelligentPreprocessor:
    """Full preprocessing pipeline combining all modules.

    Pipeline order:
        1. Load image
        2. Quality check
        3. Artifact removal (hair, ruler, ink, highlights)
        4. Skin segmentation
        5. Lesion detection + ROI extraction
        6. Color normalization
        7. Multi-scale preparation
    """

    def __init__(
        self,
        segmentation_model_path: Optional[str] = None,
        detection_model_path: Optional[str] = None,
        skip_quality_check: bool = False,
        skip_artifact_removal: bool = False,
        skip_segmentation: bool = False,
        roi_padding: float = 0.15,
    ) -> None:
        from src.preprocessing.quality import QualityAssessor
        from src.preprocessing.artifact_removal import ArtifactRemover
        from src.preprocessing.color_normalization import ColorNormalizer

        self.quality_assessor = QualityAssessor()
        self.artifact_remover = ArtifactRemover()
        self.skin_segmenter = SkinSegmenter(model_path=segmentation_model_path)
        self.lesion_detector = LesionDetector(model_path=detection_model_path)
        self.color_normalizer = ColorNormalizer()

        self.skip_quality = skip_quality_check
        self.skip_artifacts = skip_artifact_removal
        self.skip_segmentation = skip_segmentation
        self.roi_padding = roi_padding

    def process(
        self,
        image_path_or_array: Union[str, Path, np.ndarray],
    ) -> PreprocessingResult:
        """Run full preprocessing pipeline on a single image.

        Args:
            image_path_or_array: File path or numpy array (RGB, uint8).

        Returns:
            PreprocessingResult with all outputs and timing.
        """
        result = PreprocessingResult()
        timings = {}

        # --- Step 1: Load ---
        t0 = time.perf_counter()
        if isinstance(image_path_or_array, (str, Path)):
            result.image_path = str(image_path_or_array)
            img = cv2.imread(str(image_path_or_array))
            if img is None:
                raise FileNotFoundError(f"Could not read image: {image_path_or_array}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = image_path_or_array.copy()
        timings["load"] = (time.perf_counter() - t0) * 1000
        result.processing_steps.append("load")

        # --- Step 2: Quality Check ---
        if not self.skip_quality:
            t0 = time.perf_counter()
            result.quality_report = self.quality_assessor.full_assessment(
                img, image_path=result.image_path
            )
            timings["quality_check"] = (time.perf_counter() - t0) * 1000
            result.processing_steps.append("quality_check")

        # --- Step 3: Artifact Removal ---
        if not self.skip_artifacts:
            t0 = time.perf_counter()
            artifact_result = self.artifact_remover.process(img)
            img = artifact_result.cleaned_image
            timings["artifact_removal"] = (time.perf_counter() - t0) * 1000
            result.processing_steps.append("artifact_removal")

        # --- Step 4: Segmentation ---
        if not self.skip_segmentation:
            t0 = time.perf_counter()
            mask = self.skin_segmenter.segment(img)
            result.segmentation_mask = mask
            timings["segmentation"] = (time.perf_counter() - t0) * 1000
            result.processing_steps.append("segmentation")

        # --- Step 5: Lesion Detection + ROI Extraction ---
        t0 = time.perf_counter()
        bbox = self.lesion_detector.get_primary_lesion(img)
        result.lesion_bbox = bbox
        roi = self.lesion_detector.extract_roi(img, bbox, padding=self.roi_padding)
        timings["detection_roi"] = (time.perf_counter() - t0) * 1000
        result.processing_steps.append("detection_roi")

        # --- Step 6 & 7: Color Normalization + Multi-Scale ---
        t0 = time.perf_counter()
        result.scales_dict = self.color_normalizer.multi_scale_prepare(roi)
        timings["color_multiscale"] = (time.perf_counter() - t0) * 1000
        result.processing_steps.append("color_multiscale")

        result.time_per_step = {k: round(v, 2) for k, v in timings.items()}
        return result

    def process_batch(
        self,
        paths: list[Union[str, Path]],
        num_workers: int = 4,
    ) -> list[dict]:
        """Process multiple images in parallel.

        Args:
            paths: List of image file paths.
            num_workers: Number of parallel workers.

        Returns:
            List of result dicts (serializable).
        """
        config = {
            "segmentation_model_path": None,
            "detection_model_path": None,
            "skip_quality_check": self.skip_quality,
            "skip_artifact_removal": self.skip_artifacts,
            "skip_segmentation": self.skip_segmentation,
            "roi_padding": self.roi_padding,
        }

        args_list = [(str(p), config) for p in paths]

        if num_workers <= 1:
            # Sequential processing with progress bar
            results = []
            for args in tqdm(args_list, desc="Preprocessing"):
                results.append(_process_single_image(args))
            return results

        # Parallel processing
        with Pool(processes=num_workers) as pool:
            results = list(tqdm(
                pool.imap(_process_single_image, args_list),
                total=len(args_list),
                desc=f"Preprocessing (×{num_workers})",
            ))

        return results
