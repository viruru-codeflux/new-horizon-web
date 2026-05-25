"""
DermAI — Artifact Removal Module
Removes hair, ruler marks, ink marks, and specular highlights from skin images.

Implements:
    - DullRazor algorithm for hair removal
    - Hough line + color-based ruler mark removal
    - HSV color filtering for surgical ink removal
    - Low-saturation high-value detection for specular highlights

Usage:
    from src.preprocessing.artifact_removal import ArtifactRemover

    remover = ArtifactRemover()
    result = remover.process(image)
    clean_image = result.cleaned_image
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("dermai.artifact_removal")


# ============================================================
# Data Classes
# ============================================================

@dataclass
class ProcessingResult:
    """Result of artifact removal processing."""

    cleaned_image: np.ndarray = field(repr=False)
    artifacts_detected: dict = field(default_factory=dict)
    processing_time_ms: float = 0.0
    steps_applied: list = field(default_factory=list)

    @property
    def total_artifacts(self) -> int:
        return sum(self.artifacts_detected.values())


# ============================================================
# Artifact Remover
# ============================================================

class ArtifactRemover:
    """Removes common artifacts from dermatological images.

    Handles: hair, ruler marks, surgical ink, specular highlights.
    All methods accept uint8 RGB images and return uint8 RGB images.
    """

    def __init__(
        self,
        hair_kernel_size: int = 17,
        hair_threshold: int = 10,
        inpaint_radius: int = 6,
        ink_sensitivity: float = 1.0,
    ) -> None:
        """Initialize artifact remover.

        Args:
            hair_kernel_size: Morphological kernel size for hair detection.
                Larger = detects thicker hair but may affect lesion.
            hair_threshold: Binary threshold for hair mask.
                Lower = more aggressive detection.
            inpaint_radius: Radius for cv2.inpaint.
            ink_sensitivity: Multiplier for ink detection ranges.
                Higher = more aggressive ink removal.
        """
        self.hair_kernel_size = hair_kernel_size
        self.hair_threshold = hair_threshold
        self.inpaint_radius = inpaint_radius
        self.ink_sensitivity = ink_sensitivity

    @staticmethod
    def _ensure_uint8(image: np.ndarray) -> np.ndarray:
        """Convert image to uint8 if needed."""
        if image.dtype in (np.float32, np.float64):
            return (np.clip(image, 0, 1) * 255).astype(np.uint8)
        return image.astype(np.uint8)

    # -------------------------------------------------------
    # 1. Hair Removal (DullRazor Algorithm)
    # -------------------------------------------------------
    def remove_hair(self, image: np.ndarray) -> np.ndarray:
        """Remove hair from skin images using the DullRazor algorithm.

        Algorithm steps:
            1. Convert to grayscale
            2. Apply morphological black-hat transform (highlights thin dark
               structures like hair against brighter skin background)
            3. Threshold the black-hat result to get hair mask
            4. Clean mask with morphological operations
            5. Inpaint hair regions using Navier-Stokes method
            6. Apply gentle Gaussian smoothing on inpainted areas only

        Reference: Lee, Abbas, Sparrow (1997) - "DullRazor: A software
        approach to hair removal from dermoscopy images"

        Args:
            image: Input RGB image (uint8).

        Returns:
            Hair-free image (uint8 RGB).
        """
        img = self._ensure_uint8(image).copy()
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # Step 1: Black-hat transform
        # Black-hat = closing(image) - image
        # Highlights thin dark structures on bright background
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.hair_kernel_size, self.hair_kernel_size)
        )
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

        # Step 2: Threshold to create binary hair mask
        _, hair_mask = cv2.threshold(
            blackhat, self.hair_threshold, 255, cv2.THRESH_BINARY
        )

        # Step 3: Clean mask — remove small noise, connect nearby hair
        clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, clean_kernel)

        # Dilate slightly to ensure full coverage
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        hair_mask = cv2.dilate(hair_mask, dilate_kernel, iterations=1)

        # Step 4: Inpaint using Navier-Stokes method (smoother than Telea)
        try:
            inpainted = cv2.inpaint(
                img, hair_mask, self.inpaint_radius, cv2.INPAINT_NS
            )
        except (cv2.error, AttributeError, Exception) as e:
            logger.warning(f"cv2.inpaint failed (hair): {e}. Using blur fallback.")
            # Fallback: simple blur only on hair region
            # We use the original image where mask is black, and blurred where mask is white
            blurred = cv2.GaussianBlur(img, (self.inpaint_radius*2+1, self.inpaint_radius*2+1), 0)
            mask_3ch = cv2.cvtColor(hair_mask, cv2.COLOR_GRAY2RGB) > 0
            inpainted = np.where(mask_3ch, blurred, img)

        # Step 5: Gentle smoothing on inpainted areas only
        # This blends the inpainted regions with surrounding skin
        smoothed = cv2.GaussianBlur(inpainted, (3, 3), 0)
        mask_3ch = cv2.cvtColor(hair_mask, cv2.COLOR_GRAY2RGB) > 0
        result = np.where(mask_3ch, smoothed, inpainted)

        hair_pixel_count = int(np.count_nonzero(hair_mask))
        if hair_pixel_count > 0:
            logger.debug(f"Hair removal: {hair_pixel_count} hair pixels detected and inpainted")

        return result.astype(np.uint8)

    # -------------------------------------------------------
    # 2. Ruler Mark Removal
    # -------------------------------------------------------
    def remove_ruler_marks(self, image: np.ndarray) -> np.ndarray:
        """Remove ruler/measurement marks from skin images.

        Algorithm steps:
            1. Convert to grayscale and detect edges
            2. Use Hough line transform to find straight lines
            3. Filter lines by orientation and length (ruler marks are
               typically parallel, evenly spaced, short marks)
            4. Create mask from detected ruler regions
            5. Also detect ruler marks by color (black/blue lines)
            6. Inpaint detected regions

        Args:
            image: Input RGB image (uint8).

        Returns:
            Image with ruler marks removed (uint8 RGB).
        """
        img = self._ensure_uint8(image).copy()
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape

        # Edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        # Hough line detection
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=50,
            minLineLength=max(30, min(h, w) // 8),
            maxLineGap=5,
        )

        ruler_mask = np.zeros((h, w), dtype=np.uint8)

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]

                # Check if line is near image border (ruler marks are usually at edges)
                border_margin = min(h, w) // 5
                near_border = (
                    x1 < border_margin
                    or x2 < border_margin
                    or x1 > w - border_margin
                    or x2 > w - border_margin
                    or y1 < border_margin
                    or y2 < border_margin
                    or y1 > h - border_margin
                    or y2 > h - border_margin
                )

                if near_border:
                    # Draw thick line on mask
                    cv2.line(ruler_mask, (x1, y1), (x2, y2), 255, thickness=5)

        # Color-based ruler detection (black marks on skin)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Detect very dark markings (ruler/scale)
        dark_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 0], dtype=np.uint8),
            np.array([180, 255, 40], dtype=np.uint8),
        )

        # Only keep dark marks near image borders
        border_region = np.zeros((h, w), dtype=np.uint8)
        bm = min(h, w) // 6
        border_region[:bm, :] = 255
        border_region[-bm:, :] = 255
        border_region[:, :bm] = 255
        border_region[:, -bm:] = 255

        dark_border = cv2.bitwise_and(dark_mask, border_region)
        ruler_mask = cv2.bitwise_or(ruler_mask, dark_border)

        # Dilate to cover edges
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        ruler_mask = cv2.dilate(ruler_mask, kernel, iterations=1)

        # Inpaint
        if np.count_nonzero(ruler_mask) > 0:
            try:
                result = cv2.inpaint(img, ruler_mask, self.inpaint_radius, cv2.INPAINT_TELEA)
            except (cv2.error, AttributeError, Exception) as e:
                logger.warning(f"cv2.inpaint failed (ruler): {e}. Using blur fallback.")
                # Fallback: simple blur only on ruler region
                blurred = cv2.GaussianBlur(img, (15, 15), 0)
                mask_3ch = cv2.cvtColor(ruler_mask, cv2.COLOR_GRAY2RGB) > 0
                result = np.where(mask_3ch, blurred, img)
            
            logger.debug(f"Ruler removal: {np.count_nonzero(ruler_mask)} pixels inpainted")
            return result.astype(np.uint8)

        return img

    # -------------------------------------------------------
    # 3. Ink Mark Removal
    # -------------------------------------------------------
    def remove_ink_marks(self, image: np.ndarray) -> np.ndarray:
        """Remove surgical/marking ink from skin images.

        Detects ink by filtering for unnatural colors in HSV space:
          - Blue ink: H=100-130, S>50, V>30
          - Purple ink: H=130-160, S>40, V>30
          - Black marker: very low V with moderate S
          - Green marker: H=35-85, S>80

        Inpaints detected regions with surrounding skin color.

        Args:
            image: Input RGB image (uint8).

        Returns:
            Image with ink marks removed (uint8 RGB).
        """
        img = self._ensure_uint8(image).copy()
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        sens = self.ink_sensitivity

        # Blue ink detection
        blue_lower = np.array([100, int(50 / sens), 30], dtype=np.uint8)
        blue_upper = np.array([130, 255, 255], dtype=np.uint8)
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

        # Purple ink detection
        purple_lower = np.array([130, int(40 / sens), 30], dtype=np.uint8)
        purple_upper = np.array([165, 255, 255], dtype=np.uint8)
        purple_mask = cv2.inRange(hsv, purple_lower, purple_upper)

        # Green marker detection
        green_lower = np.array([35, int(80 / sens), 30], dtype=np.uint8)
        green_upper = np.array([85, 255, 255], dtype=np.uint8)
        green_mask = cv2.inRange(hsv, green_lower, green_upper)

        # Combine all ink masks
        ink_mask = cv2.bitwise_or(cv2.bitwise_or(blue_mask, purple_mask), green_mask)

        # Clean up: remove small noise, keep only significant marks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, kernel)
        ink_mask = cv2.dilate(ink_mask, kernel, iterations=1)

        # Remove very small detections (noise)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
        min_area = 50  # Minimum connected component area
        cleaned_mask = np.zeros_like(ink_mask)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned_mask[labels == i] = 255

        # Inpaint
        if np.count_nonzero(cleaned_mask) > 0:
            try:
                result = cv2.inpaint(img, cleaned_mask, self.inpaint_radius, cv2.INPAINT_NS)
            except (cv2.error, AttributeError, Exception) as e:
                logger.warning(f"cv2.inpaint failed (ink): {e}. Using blur fallback.")
                # Fallback: simple blur only on ink region
                blurred = cv2.GaussianBlur(img, (21, 21), 0)
                mask_3ch = cv2.cvtColor(cleaned_mask, cv2.COLOR_GRAY2RGB) > 0
                result = np.where(mask_3ch, blurred, img)

            logger.debug(f"Ink removal: {np.count_nonzero(cleaned_mask)} pixels inpainted")
            return result.astype(np.uint8)

        return img

    # -------------------------------------------------------
    # 4. Specular Highlight Removal
    # -------------------------------------------------------
    def remove_specular_highlights(self, image: np.ndarray) -> np.ndarray:
        """Remove specular reflections (bright shiny spots).

        Specular highlights appear as near-white blobs with:
          - Very low saturation (< 30)
          - Very high value (> 230)
        This combination distinguishes them from legitimately light skin.

        Uses interpolation-based inpainting for natural blending.

        Args:
            image: Input RGB image (uint8).

        Returns:
            Image with highlights removed (uint8 RGB).
        """
        img = self._ensure_uint8(image).copy()
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)

        # Detect highlight pixels: low saturation + high value
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        highlight_mask = ((s_channel < 30) & (v_channel > 230)).astype(np.uint8) * 255

        # Clean up: morphological operations to get coherent blob regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        highlight_mask = cv2.morphologyEx(highlight_mask, cv2.MORPH_OPEN, kernel)
        highlight_mask = cv2.dilate(highlight_mask, kernel, iterations=1)

        # Filter by connected component size — keep only highlight-sized blobs
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(highlight_mask)
        total_pixels = highlight_mask.size
        min_area = 20
        max_area = total_pixels // 10  # No blob should be > 10% of image

        cleaned_mask = np.zeros_like(highlight_mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if min_area <= area <= max_area:
                cleaned_mask[labels == i] = 255

        # Inpaint with Telea method (interpolation-based, good for small regions)
        if np.count_nonzero(cleaned_mask) > 0:
            try:
                result = cv2.inpaint(img, cleaned_mask, self.inpaint_radius, cv2.INPAINT_TELEA)
            except (cv2.error, AttributeError, Exception) as e:
                logger.warning(f"cv2.inpaint failed (highlights): {e}. Using blur fallback.")
                # Fallback: simple blur
                blurred = cv2.GaussianBlur(img, (self.inpaint_radius*2+1, self.inpaint_radius*2+1), 0)
                mask_3ch = cv2.cvtColor(cleaned_mask, cv2.COLOR_GRAY2RGB) > 0
                result = np.where(mask_3ch, blurred, img)

            logger.debug(
                f"Highlight removal: {np.count_nonzero(cleaned_mask)} pixels inpainted"
            )
            return result.astype(np.uint8)

        return img

    # -------------------------------------------------------
    # 5. Full Processing Pipeline
    # -------------------------------------------------------
    def process(
        self,
        image: np.ndarray,
        remove_hair: bool = True,
        remove_ruler: bool = True,
        remove_ink: bool = True,
        remove_highlights: bool = True,
    ) -> ProcessingResult:
        """Run selected artifact removal steps in sequence.

        Order: hair → ruler → ink → highlights
        (hair first because it's most common; highlights last because
        other removals may introduce small bright artifacts)

        Args:
            image: Input RGB image (uint8 or float32).
            remove_hair: Whether to remove hair artifacts.
            remove_ruler: Whether to remove ruler marks.
            remove_ink: Whether to remove ink marks.
            remove_highlights: Whether to remove specular highlights.

        Returns:
            ProcessingResult with cleaned image and artifact counts.
        """
        start = time.perf_counter()

        img = self._ensure_uint8(image).copy()
        original_pixels = img.size // 3

        artifacts = {
            "hair_pixels": 0,
            "ruler_pixels": 0,
            "ink_pixels": 0,
            "highlight_pixels": 0,
        }
        steps = []

        if remove_hair:
            before = img.copy()
            img = self.remove_hair(img)
            diff = np.sum(np.abs(img.astype(int) - before.astype(int)) > 10)
            artifacts["hair_pixels"] = int(diff // 3)
            steps.append("hair_removal")

        if remove_ruler:
            before = img.copy()
            img = self.remove_ruler_marks(img)
            diff = np.sum(np.abs(img.astype(int) - before.astype(int)) > 10)
            artifacts["ruler_pixels"] = int(diff // 3)
            steps.append("ruler_removal")

        if remove_ink:
            before = img.copy()
            img = self.remove_ink_marks(img)
            diff = np.sum(np.abs(img.astype(int) - before.astype(int)) > 10)
            artifacts["ink_pixels"] = int(diff // 3)
            steps.append("ink_removal")

        if remove_highlights:
            before = img.copy()
            img = self.remove_specular_highlights(img)
            diff = np.sum(np.abs(img.astype(int) - before.astype(int)) > 10)
            artifacts["highlight_pixels"] = int(diff // 3)
            steps.append("highlight_removal")

        elapsed = (time.perf_counter() - start) * 1000

        return ProcessingResult(
            cleaned_image=img,
            artifacts_detected=artifacts,
            processing_time_ms=round(elapsed, 2),
            steps_applied=steps,
        )

    # -------------------------------------------------------
    # Visualization
    # -------------------------------------------------------
    @staticmethod
    def show_before_after(
        original: np.ndarray,
        cleaned: np.ndarray,
        title: str = "Artifact Removal",
        save_path: Optional[str] = None,
    ) -> None:
        """Create side-by-side comparison figure.

        Args:
            original: Original image (RGB, uint8).
            cleaned: Cleaned image (RGB, uint8).
            title: Figure title.
            save_path: Optional path to save the figure.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("matplotlib not available for visualization")
            return

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        axes[0].imshow(original)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(cleaned)
        axes[1].set_title("Cleaned")
        axes[1].axis("off")

        # Difference map
        diff = np.abs(original.astype(np.float32) - cleaned.astype(np.float32))
        diff_normalized = (diff / diff.max() * 255).astype(np.uint8) if diff.max() > 0 else diff.astype(np.uint8)
        axes[2].imshow(diff_normalized)
        axes[2].set_title("Difference (Enhanced)")
        axes[2].axis("off")

        fig.suptitle(title, fontsize=14)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Comparison saved: {save_path}")

        plt.close(fig)
