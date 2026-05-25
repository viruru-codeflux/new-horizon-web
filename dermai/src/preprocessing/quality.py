"""
DermAI — Image Quality Assessment Module
Ensures input images meet clinical requirements for automated diagnosis.

Checks:
1. Blur (Laplacian variance)
2. Illumination (LAB Mean Luminance)
3. Skin Coverage (HSV Color Heuristic)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("dermai.quality")


@dataclass
class QualityReport:
    """Detailed results of a quality assessment."""

    is_blurry: bool
    is_dark: bool
    is_overexposed: bool
    skin_coverage: float
    verdict: str  # "PASS", "FAIL", "WARNING"
    details: dict = field(default_factory=dict)
    timestamp: str = ""
    image_path: str = ""

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "is_blurry": self.is_blurry,
            "is_dark": self.is_dark,
            "is_overexposed": self.is_overexposed,
            "skin_coverage": round(self.skin_coverage, 3),
            "details": self.details,
        }


class QualityAssessor:
    """Clinical-grade quality assessment for dermatological images.
    
    Ported from the official DermAI V2 Preprocessing Specification.
    """

    def __init__(
        self,
        blur_threshold: float = 100.0,
        min_brightness: float = 40.0,
        max_brightness: float = 220.0,
        min_skin_coverage: float = 0.2,
    ) -> None:
        """Initialize parameters for quality assessment.

        Args:
            blur_threshold: Laplacian variance below this is considered blurry.
            min_brightness: LAB L-channel mean below this is considered dark.
            max_brightness: LAB L-channel mean above this is overexposed.
            min_skin_coverage: Fraction of image that must look like skin.
        """
        self.blur_threshold = blur_threshold
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_skin_coverage = min_skin_coverage

    def full_assessment(
        self,
        image: np.ndarray,
        image_path: str = "",
    ) -> QualityReport:
        """Run comprehensive quality checks on an image.

        Args:
            image: Input RGB image (uint8).
            image_path: Optional path for logging and reports.

        Returns:
            QualityReport containing detected issues and final verdict.
        """
        # Ensure image is uint8 RGB
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

        # 1. Blur Detection (Laplacian variance)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_blurry = blur_val < self.blur_threshold

        # 2. Brightness (Mean of LAB L-channel)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0]
        mean_brightness = np.mean(l_channel)
        
        is_dark = mean_brightness < self.min_brightness
        is_overexposed = mean_brightness > self.max_brightness

        # 3. Skin Coverage (HSV Color heuristic)
        # Wide range to catch Fitzpatrick I-VI base skin tones
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 150, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        skin_coverage = np.sum(mask > 0) / mask.size

        # 4. Final Verdict Logic
        verdict = "PASS"
        if is_blurry or is_dark or skin_coverage < self.min_skin_coverage:
            verdict = "FAIL"
        elif is_overexposed or skin_coverage < 0.5:
            verdict = "WARNING"

        report = QualityReport(
            is_blurry=is_blurry,
            is_dark=is_dark,
            is_overexposed=is_overexposed,
            skin_coverage=skin_coverage,
            verdict=verdict,
            details={
                "blur_score": round(float(blur_val), 2),
                "brightness": round(float(mean_brightness), 2),
            },
            image_path=image_path,
        )

        log_level = logging.INFO if verdict == "PASS" else logging.WARNING
        logger.log(log_level, f"Quality Assessment: {verdict} for {image_path}. (blur={blur_val:.1f}, bright={mean_brightness:.1f})")

        return report
