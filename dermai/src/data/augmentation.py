"""
DermAI — Augmentation Pipeline
Three-tier augmentation profiles for skin disease classification using Albumentations.

Profiles:
    - LIGHT:   Validation / TTA — minimal transforms
    - HEAVY:   Standard training — geometric + color + noise + clinical artifacts
    - EXTREME: Rare/underrepresented classes — aggressive augmentation

Also includes:
    - HairOverlay custom transform
    - CutMix / MixUp collators for DataLoader
    - AugmentationFactory for class-aware augmentation selection

Usage:
    from src.data.augmentation import AugmentationFactory

    factory = AugmentationFactory(rare_classes=["Scabies", "Lichen Planus"])
    train_transform = factory.get_train_transform(class_name="Scabies")
    val_transform = factory.get_val_transform()
"""

from __future__ import annotations

import logging
import math
import random
from typing import Optional

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

logger = logging.getLogger("dermai.augmentation")

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# Custom Transform: HairOverlay
# ============================================================

class HairOverlay(A.ImageOnlyTransform):
    """Overlay synthetic hair strands on images.

    Generates random Bezier curves in dark colors to simulate body hair
    visible in clinical and dermoscopy photos.

    Args:
        num_hairs: Range (min, max) of hair strands to generate.
        thickness_range: Range of hair thickness in pixels.
        opacity_range: Range of hair opacity (0 = transparent, 1 = opaque).
        color_range: Range of BGR grayscale values for hair color.
        always_apply: Whether to always apply.
        p: Probability of applying.
    """

    def __init__(
        self,
        num_hairs: tuple[int, int] = (3, 15),
        thickness_range: tuple[float, float] = (1, 3),
        opacity_range: tuple[float, float] = (0.3, 0.9),
        color_range: tuple[int, int] = (10, 80),
        always_apply: bool = False,
        p: float = 0.3,
    ) -> None:
        super().__init__(always_apply=always_apply, p=p)
        self.num_hairs = num_hairs
        self.thickness_range = thickness_range
        self.opacity_range = opacity_range
        self.color_range = color_range

    def _generate_bezier_curve(
        self,
        h: int,
        w: int,
    ) -> list[tuple[int, int]]:
        """Generate a random Bezier curve representing a hair strand."""
        # Random start point
        x0 = random.randint(0, w)
        y0 = random.randint(0, h)

        # Random control points (2-3 for natural curve)
        num_control = random.randint(2, 4)
        points = [(x0, y0)]
        for _ in range(num_control):
            dx = random.randint(-w // 3, w // 3)
            dy = random.randint(-h // 4, h // 4)
            px = max(0, min(w, points[-1][0] + dx))
            py = max(0, min(h, points[-1][1] + dy))
            points.append((px, py))

        # Interpolate Bezier curve
        curve_points = []
        num_steps = 50
        n = len(points) - 1

        for t_step in range(num_steps + 1):
            t = t_step / num_steps
            x, y = 0.0, 0.0
            for i, (px, py) in enumerate(points):
                # Bernstein polynomial
                binom = math.comb(n, i)
                basis = binom * (t ** i) * ((1 - t) ** (n - i))
                x += basis * px
                y += basis * py
            curve_points.append((int(x), int(y)))

        return curve_points

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        """Apply hair overlay to image."""
        result = img.copy()
        h, w = result.shape[:2]

        num = random.randint(*self.num_hairs)
        overlay = np.zeros_like(result, dtype=np.float32)

        for _ in range(num):
            curve = self._generate_bezier_curve(h, w)
            thickness = random.uniform(*self.thickness_range)
            opacity = random.uniform(*self.opacity_range)
            gray_val = random.randint(*self.color_range)
            color = (gray_val, gray_val, gray_val)

            # Draw curve on overlay
            for i in range(len(curve) - 1):
                cv2.line(
                    overlay,
                    curve[i],
                    curve[i + 1],
                    color,
                    thickness=max(1, int(thickness)),
                    lineType=cv2.LINE_AA,
                )

            # Blend with opacity
            mask = (overlay.sum(axis=2) > 0).astype(np.float32)
            mask = np.stack([mask] * 3, axis=2)
            result = (
                result.astype(np.float32) * (1 - mask * opacity)
                + overlay * mask * opacity
            ).astype(np.uint8)

        return result

    def get_transform_init_args_names(self) -> tuple:
        return ("num_hairs", "thickness_range", "opacity_range", "color_range")


# ============================================================
# Augmentation Profiles
# ============================================================

def get_light_augmentation(img_size: int = 224) -> A.Compose:
    """Light augmentation for validation/TTA.

    Minimal geometric transforms + normalization.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_heavy_augmentation(img_size: int = 224) -> A.Compose:
    """Heavy augmentation for standard training.

    Comprehensive geometric, color, noise, and clinical artifact transforms.
    """
    return A.Compose([
        # --- Geometric ---
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=360, border_mode=cv2.BORDER_CONSTANT, p=0.7),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.2,
            rotate_limit=0,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.5,
        ),
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.75, 1.0),
            ratio=(0.9, 1.1),
            p=0.5,
        ),

        # --- Color ---
        A.OneOf([
            A.ColorJitter(
                brightness=0.2, contrast=0.2,
                saturation=0.3, hue=0.05, p=1.0,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=1.0,
            ),
            A.RandomGamma(gamma_limit=(80, 120), p=1.0),
        ], p=0.7),

        # --- Noise ---
        A.OneOf([
            A.GaussNoise(var_limit=(10, 50), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.3),

        # --- Blur ---
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
        ], p=0.2),

        # --- Compression ---
        A.ImageCompression(quality_lower=70, quality_upper=100, p=0.2),

        # --- Dropout / Cutout ---
        A.CoarseDropout(
            max_holes=8,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=0.3,
        ),

        # --- Clinical artifacts ---
        HairOverlay(num_hairs=(3, 10), p=0.2),

        # --- Finalize ---
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_extreme_augmentation(img_size: int = 224) -> A.Compose:
    """Extreme augmentation for rare/underrepresented classes.

    Everything from heavy augmentation plus additional aggressive transforms.
    """
    return A.Compose([
        # --- Geometric (aggressive) ---
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Rotate(limit=360, border_mode=cv2.BORDER_CONSTANT, p=0.8),
        A.ShiftScaleRotate(
            shift_limit=0.15,
            scale_limit=0.3,
            rotate_limit=45,
            border_mode=cv2.BORDER_CONSTANT,
            p=0.6,
        ),
        A.RandomResizedCrop(
            size=(img_size, img_size),
            scale=(0.6, 1.0),
            ratio=(0.8, 1.2),
            p=0.5,
        ),

        # --- Elastic / Grid (simulate capture angle variations) ---
        A.OneOf([
            A.ElasticTransform(
                alpha=50, sigma=5, p=1.0,
            ),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
            A.OpticalDistortion(distort_limit=0.2, shift_limit=0.05, p=1.0),
        ], p=0.4),

        # --- Color (aggressive) ---
        A.OneOf([
            A.ColorJitter(
                brightness=0.3, contrast=0.3,
                saturation=0.4, hue=0.08, p=1.0,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.3, contrast_limit=0.3, p=1.0,
            ),
            A.RandomGamma(gamma_limit=(70, 130), p=1.0),
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=1.0,
            ),
            A.RGBShift(
                r_shift_limit=15,
                g_shift_limit=15,
                b_shift_limit=15,
                p=1.0,
            ),
        ], p=0.8),

        # --- Noise (aggressive) ---
        A.OneOf([
            A.GaussNoise(var_limit=(10, 80), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.08), intensity=(0.1, 0.7), p=1.0),
        ], p=0.4),

        # --- Blur ---
        A.OneOf([
            A.MotionBlur(blur_limit=7, p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=7, p=1.0),
        ], p=0.25),

        # --- Weather / Lighting effects ---
        A.OneOf([
            A.RandomSunFlare(
                src_radius=100,
                num_flare_circles_lower=1,
                num_flare_circles_upper=4,
                p=1.0,
            ),
            A.RandomShadow(p=1.0),
        ], p=0.15),

        # --- Compression ---
        A.ImageCompression(quality_lower=50, quality_upper=100, p=0.3),

        # --- Dropout / Cutout (aggressive) ---
        A.CoarseDropout(
            max_holes=12,
            max_height=40,
            max_width=40,
            min_holes=2,
            min_height=10,
            min_width=10,
            fill_value=0,
            p=0.4,
        ),

        # --- Clinical artifacts ---
        HairOverlay(num_hairs=(5, 20), thickness_range=(1, 4), p=0.3),

        # --- Finalize ---
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ============================================================
# CutMix & MixUp Collators
# ============================================================

class CutMixCollator:
    """Custom DataLoader collate function implementing CutMix.

    CutMix replaces a rectangular region of one image with a patch from
    another image, mixing labels proportionally to the area ratio.

    Reference: Yun et al. (2019) - "CutMix: Regularization Strategy to
    Train Strong Classifiers with Localizable Features"

    Args:
        alpha: Beta distribution parameter. Higher = more mixing.
        p: Probability of applying CutMix to each batch.
        num_classes: Number of classes for one-hot encoding.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        p: float = 0.5,
        num_classes: int = 24,
    ) -> None:
        self.alpha = alpha
        self.p = p
        self.num_classes = num_classes

    def __call__(self, batch: list) -> tuple:
        """Collate batch with CutMix."""
        import torch

        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)

        if random.random() > self.p:
            return images, labels

        batch_size = images.size(0)
        lam = np.random.beta(self.alpha, self.alpha)

        # Random permutation for pairing
        indices = torch.randperm(batch_size)

        # Generate random bounding box
        _, _, H, W = images.shape
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        cx = random.randint(0, W)
        cy = random.randint(0, H)

        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(W, cx + cut_w // 2)
        y2 = min(H, cy + cut_h // 2)

        # Apply CutMix
        mixed_images = images.clone()
        mixed_images[:, :, y1:y2, x1:x2] = images[indices, :, y1:y2, x1:x2]

        # Adjust lambda for actual area
        lam_adjusted = 1 - ((x2 - x1) * (y2 - y1)) / (W * H)

        # Create soft labels
        labels_onehot = torch.zeros(batch_size, self.num_classes)
        labels_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
        labels_shuffled = labels_onehot[indices]
        mixed_labels = labels_onehot * lam_adjusted + labels_shuffled * (1 - lam_adjusted)

        return mixed_images, mixed_labels


class MixUpCollator:
    """Custom DataLoader collate function implementing MixUp.

    MixUp creates weighted combinations of pairs of images and their labels.

    Reference: Zhang et al. (2018) - "mixup: Beyond Empirical Risk Minimization"

    Args:
        alpha: Beta distribution parameter. Higher = more mixing.
        p: Probability of applying MixUp to each batch.
        num_classes: Number of classes for one-hot encoding.
    """

    def __init__(
        self,
        alpha: float = 0.4,
        p: float = 0.5,
        num_classes: int = 24,
    ) -> None:
        self.alpha = alpha
        self.p = p
        self.num_classes = num_classes

    def __call__(self, batch: list) -> tuple:
        """Collate batch with MixUp."""
        import torch

        images = torch.stack([item[0] for item in batch])
        labels = torch.tensor([item[1] for item in batch], dtype=torch.long)

        if random.random() > self.p:
            return images, labels

        batch_size = images.size(0)
        lam = np.random.beta(self.alpha, self.alpha)
        lam = max(lam, 1 - lam)  # Ensure dominant image has higher weight

        indices = torch.randperm(batch_size)

        # Mix images
        mixed_images = lam * images + (1 - lam) * images[indices]

        # Mix labels (one-hot)
        labels_onehot = torch.zeros(batch_size, self.num_classes)
        labels_onehot.scatter_(1, labels.unsqueeze(1), 1.0)
        labels_shuffled = labels_onehot[indices]
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_shuffled

        return mixed_images, mixed_labels


# ============================================================
# Augmentation Factory
# ============================================================

class AugmentationFactory:
    """Class-aware augmentation selector.

    Automatically selects the appropriate augmentation profile based on
    whether a class is rare/underrepresented.

    Args:
        rare_classes: List of class names considered rare (get extreme augmentation).
        img_size: Target image size.
    """

    def __init__(
        self,
        rare_classes: Optional[list[str]] = None,
        img_size: int = 224,
    ) -> None:
        self.rare_classes = set(rare_classes or [])
        self.img_size = img_size

        # Cache transforms
        self._light = get_light_augmentation(img_size)
        self._heavy = get_heavy_augmentation(img_size)
        self._extreme = get_extreme_augmentation(img_size)

    def get_train_transform(
        self,
        class_name: Optional[str] = None,
    ) -> A.Compose:
        """Get training augmentation appropriate for the class.

        Args:
            class_name: Disease class name. If in rare_classes, returns
                extreme augmentation. Otherwise returns heavy.

        Returns:
            Albumentations Compose transform.
        """
        if class_name and class_name in self.rare_classes:
            logger.debug(f"Using EXTREME augmentation for rare class: {class_name}")
            return self._extreme
        return self._heavy

    def get_val_transform(self) -> A.Compose:
        """Get validation transform (resize + normalize only)."""
        return A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])

    def get_test_transform(self) -> A.Compose:
        """Get test transform (same as validation)."""
        return self.get_val_transform()

    def get_tta_transforms(self) -> list[A.Compose]:
        """Get 8 test-time augmentation (TTA) variants.

        Returns deterministic transforms for TTA inference:
            1. Original
            2. Horizontal flip
            3. Vertical flip
            4. Both flips
            5. 90° rotation
            6. 180° rotation
            7. 270° rotation
            8. Slight zoom (1.1x center crop)
        """
        base_post = [
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]

        transforms = [
            # 1. Original
            A.Compose(base_post),

            # 2. Horizontal flip
            A.Compose([
                A.HorizontalFlip(p=1.0),
                *base_post,
            ]),

            # 3. Vertical flip
            A.Compose([
                A.VerticalFlip(p=1.0),
                *base_post,
            ]),

            # 4. Both flips
            A.Compose([
                A.HorizontalFlip(p=1.0),
                A.VerticalFlip(p=1.0),
                *base_post,
            ]),

            # 5. 90° rotation
            A.Compose([
                A.Rotate(limit=(90, 90), border_mode=cv2.BORDER_CONSTANT, p=1.0),
                *base_post,
            ]),

            # 6. 180° rotation
            A.Compose([
                A.Rotate(limit=(180, 180), border_mode=cv2.BORDER_CONSTANT, p=1.0),
                *base_post,
            ]),

            # 7. 270° rotation
            A.Compose([
                A.Rotate(limit=(270, 270), border_mode=cv2.BORDER_CONSTANT, p=1.0),
                *base_post,
            ]),

            # 8. Slight zoom
            A.Compose([
                A.CenterCrop(
                    height=int(self.img_size * 0.9),
                    width=int(self.img_size * 0.9),
                    p=1.0,
                ),
                *base_post,
            ]),
        ]

        return transforms
