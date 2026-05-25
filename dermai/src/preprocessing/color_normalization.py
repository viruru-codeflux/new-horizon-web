"""
DermAI — Color Normalization & Enhancement Module
Standardizes skin color and enhances lesion features across different lighting conditions.

Implements:
1. Shades of Gray (Color Constancy)
2. CLAHE (Contrast Enhancement)
3. ImageNet Normalization
"""

from __future__ import annotations

import logging
from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger("dermai.color_normalization")

# Standard ImageNet statistics for deep learning models
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ColorNormalizer:
    """Standardizes image appearance for model consistency.
    
    Ported from the official DermAI V2 Preprocessing Specification.
    """

    def __init__(
        self,
        target_mean: Optional[np.ndarray] = None,
        target_std: Optional[np.ndarray] = None,
    ) -> None:
        self.mean = target_mean if target_mean is not None else IMAGENET_MEAN
        self.std = target_std if target_std is not None else IMAGENET_STD

    def shades_of_gray(
        self,
        image: np.ndarray,
        n: float = 6.0,
    ) -> np.ndarray:
        """Apply Shades of Gray color constancy algorithm.
        
        Removes color casts by equalizing channel intensities based on
        Minkowski norm of pixels.
        """
        img_float = image.astype(np.float32) / 255.0
        
        # Calculate illuminant per channel
        # e(c) = (sum(I(x,y,c)^n))^(1/n)
        illuminant = np.power(np.mean(np.power(img_float, n), axis=(0, 1)), 1/n)
        
        # Normalize illuminant to have magnitude equal to sqrt(3)
        # This keeps the overall intensity similar to original
        illuminant = illuminant / np.linalg.norm(illuminant) * np.sqrt(3)
        
        # Divide image by illuminant
        result = img_float / (illuminant + 1e-6)
        result = np.clip(result, 0, 1)
        
        return (result * 255).astype(np.uint8)

    def apply_clahe(
        self,
        image: np.ndarray,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> np.ndarray:
        """Apply CLAHE to the Luminance channel in LAB space.
        
        Improves local contrast while minimizing noise amplification.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l_channel, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        cl = clahe.apply(l_channel)
        
        limg = cv2.merge((cl, a, b))
        result = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        return result

    def full_pipeline(
        self,
        image: np.ndarray,
        target_size: tuple[int, int] = (384, 384),
        apply_pixel_norm: bool = True,
    ) -> dict:
        """Apply full color processing pipeline.
        
        Logic: ShadesOfGray -> CLAHE -> Resize -> [ImageNet Normalize]
        """
        # 1. Color Constancy
        processed = self.shades_of_gray(image)
        
        # 2. Contrast Enhancement
        processed = self.apply_clahe(processed)
        
        # 3. Resize
        numpy_image = cv2.resize(processed, (target_size[1], target_size[0]))
        
        # 4. Pixel Normalization
        img_float = numpy_image.astype(np.float32) / 255.0
        if apply_pixel_norm:
            tensor = (img_float - self.mean) / self.std
        else:
            tensor = img_float
            
        # Change from (H, W, C) to (C, H, W)
        tensor = np.transpose(tensor, (2, 0, 1))

        return {
            "tensor": tensor.astype(np.float32),
            "numpy_image": numpy_image,
            "applied_steps": ["shades_of_gray", "clahe", "resize", "imagenet_normalize" if apply_pixel_norm else "base_float"],
        }

    def multi_scale_prepare(
        self,
        image: np.ndarray,
    ) -> dict:
        """Prepare three image views for multi-scale ensemble model.
        
        Scales:
        - full: Entire lesion resized to 384×384 (contextual)
        - center: 224×224 center ROI (detail)
        - macro: 384×384 full image (field view)
        """
        # 1. Full view (current crop)
        full = self.full_pipeline(image, target_size=(384, 384))
        
        # 2. Center crop (high detail)
        h, w = image.shape[:2]
        ch, cw = int(h * 0.6), int(w * 0.6)
        y1, x1 = (h - ch) // 2, (w - cw) // 2
        center_crop = image[y1:y1+ch, x1:x1+cw]
        center = self.full_pipeline(center_crop, target_size=(224, 224))
        
        # 3. Full scale macro (placeholder for body context if original image is available)
        macro = self.full_pipeline(image, target_size=(384, 384))

        return {
            "full": full,
            "center": center,
            "macro": macro,
        }
