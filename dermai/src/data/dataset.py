"""
DermAI — PyTorch Dataset Classes & DataModule
Complete data loading pipeline for skin disease classification.

Classes:
    1. SkinDiseaseDataset — Base dataset with robust loading & caching
    2. AugmentedSkinDataset — Class-aware augmentation with online generation
    3. MultiScaleSkinDataset — Three-scale input for multi-resolution models
    4. DermAIDataModule — PyTorch Lightning DataModule

Utilities:
    - verify_dataset_integrity
    - compute_class_weights
    - get_dataloader_stats

Usage:
    from src.data.dataset import DermAIDataModule

    dm = DermAIDataModule(config)
    dm.setup()
    for batch in dm.train_dataloader():
        images, labels, meta = batch
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

logger = logging.getLogger("dermai.dataset")

# Lazy imports for optional dependencies
_PIL_AVAILABLE = True
try:
    from PIL import Image as PILImage
except ImportError:
    _PIL_AVAILABLE = False


# ============================================================
# 1. SkinDiseaseDataset (Base)
# ============================================================

class SkinDiseaseDataset(Dataset):
    """Base PyTorch Dataset for skin disease images.

    Loads images from a CSV manifest with columns:
        image_path, label, skin_tone, dataset_source, is_dermoscopy

    Features:
        - Robust loading: PIL → cv2 → skip corrupted
        - Optional in-memory caching for small datasets
        - Returns (image_tensor, label_index, metadata_dict)

    Args:
        csv_path: Path to CSV file with image metadata.
        image_root: Root directory prepended to relative image paths.
        label_to_idx: Dict mapping label strings to integer indices.
            If None, builds from CSV alphabetically.
        transform: Albumentations or torchvision transform for images.
        target_transform: Optional transform for labels.
        use_cache: If True, cache loaded images in memory (RAM-intensive).
        max_cache_size: Maximum number of images to cache.
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        image_root: Union[str, Path] = "",
        label_to_idx: Optional[dict[str, int]] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        use_cache: bool = False,
        max_cache_size: int = 50_000,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root) if image_root else Path()
        self.transform = transform
        self.target_transform = target_transform
        self.use_cache = use_cache
        self.max_cache_size = max_cache_size

        # Load CSV
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        self._validate_columns()

        # Build label mapping
        if label_to_idx is not None:
            self.label_to_idx = label_to_idx
        else:
            unique_labels = sorted(self.df["label"].dropna().unique())
            self.label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}

        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        self.num_classes = len(self.label_to_idx)

        # Image cache
        self._cache: dict[int, np.ndarray] = {}

        logger.info(
            f"Dataset loaded: {len(self)} images, {self.num_classes} classes "
            f"from {self.csv_path.name}"
        )

    def _validate_columns(self) -> None:
        """Ensure required columns exist."""
        required = {"image_path", "label"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")

        # Add optional columns with defaults if missing
        if "skin_tone" not in self.df.columns:
            self.df["skin_tone"] = ""
        if "dataset_source" not in self.df.columns:
            self.df["dataset_source"] = "unknown"
        if "is_dermoscopy" not in self.df.columns:
            self.df["is_dermoscopy"] = False

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, path: Union[str, Path]) -> Optional[np.ndarray]:
        """Load image with fallback chain: PIL → cv2 → None.

        Args:
            path: Image file path.

        Returns:
            RGB uint8 numpy array, or None if loading failed.
        """
        path = str(path)

        # Try PIL first (handles more formats, better error messages)
        if _PIL_AVAILABLE:
            try:
                img = PILImage.open(path).convert("RGB")
                return np.array(img)
            except Exception:
                pass

        # Fallback to cv2
        try:
            img = cv2.imread(path)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

        logger.warning(f"Failed to load image: {path}")
        return None

    def _get_image(self, idx: int) -> Optional[np.ndarray]:
        """Get image by index, with optional caching."""
        # Check cache
        if self.use_cache and idx in self._cache:
            return self._cache[idx].copy()

        # Build full path
        row = self.df.iloc[idx]
        img_path = self.image_root / row["image_path"]
        image = self._load_image(img_path)

        # Cache if enabled and within limits
        if image is not None and self.use_cache and len(self._cache) < self.max_cache_size:
            self._cache[idx] = image.copy()

        return image

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Get a single sample.

        Returns:
            Tuple of (image_tensor, label_tensor, metadata_dict).
            If image loading fails, returns a black image with label -1.
        """
        row = self.df.iloc[idx]

        # Load image
        image = self._get_image(idx)

        if image is None:
            # Return placeholder for corrupted images
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            label_idx = -1
            logger.warning(f"Returning placeholder for index {idx}")
        else:
            label_str = str(row["label"])
            label_idx = self.label_to_idx.get(label_str, -1)

        # Apply transform
        if self.transform is not None:
            try:
                # Albumentations-style transform
                transformed = self.transform(image=image)
                image_tensor = transformed["image"]
            except TypeError:
                # torchvision-style transform
                image_tensor = self.transform(image)
        else:
            # Default: normalize and convert to tensor
            image_tensor = torch.from_numpy(
                image.astype(np.float32) / 255.0
            ).permute(2, 0, 1)

        # Label
        label_tensor = torch.tensor(label_idx, dtype=torch.long)

        if self.target_transform is not None:
            label_tensor = self.target_transform(label_tensor)

        # Metadata
        metadata = {
            "skin_tone": str(row.get("skin_tone", "")),
            "dataset_source": str(row.get("dataset_source", "")),
            "is_dermoscopy": bool(row.get("is_dermoscopy", False)),
            "original_path": str(row.get("image_path", "")),
            "index": idx,
        }

        return image_tensor, label_tensor, metadata

    @property
    def labels(self) -> list[int]:
        """Get all integer labels for sampler construction."""
        return [
            self.label_to_idx.get(str(lbl), -1)
            for lbl in self.df["label"]
        ]

    @property
    def class_counts(self) -> dict[str, int]:
        """Get count per class."""
        return dict(self.df["label"].value_counts())

    def get_class_distribution(self) -> pd.Series:
        """Return sorted class distribution."""
        return self.df["label"].value_counts().sort_values(ascending=False)


# ============================================================
# 2. AugmentedSkinDataset
# ============================================================

class AugmentedSkinDataset(SkinDiseaseDataset):
    """Dataset with class-aware augmentation.

    Rare classes automatically receive EXTREME augmentation while
    common classes receive HEAVY augmentation (via AugmentationFactory).

    Also computes per-sample weights for WeightedRandomSampler.

    Args:
        csv_path: Path to CSV manifest.
        augmentation_plan_path: Path to augmentation_plan.json (from EDA).
        rare_threshold: Classes with fewer samples than this get extreme augmentation.
        **kwargs: Passed to SkinDiseaseDataset.
    """

    def __init__(
        self,
        csv_path: Union[str, Path],
        augmentation_plan_path: Optional[Union[str, Path]] = None,
        rare_threshold: int = 500,
        **kwargs: Any,
    ) -> None:
        super().__init__(csv_path, **kwargs)

        self.rare_threshold = rare_threshold
        self.augmentation_plan: dict = {}
        self._rare_classes: set[str] = set()

        # Load augmentation plan
        if augmentation_plan_path and Path(augmentation_plan_path).exists():
            with open(augmentation_plan_path, "r") as f:
                self.augmentation_plan = json.load(f)
            self._rare_classes = {
                cls
                for cls, info in self.augmentation_plan.get("per_class", {}).items()
                if info.get("needs_augmentation", False)
            }
            logger.info(
                f"Loaded augmentation plan: {len(self._rare_classes)} rare classes"
            )
        else:
            # Auto-detect rare classes from CSV
            counts = self.df["label"].value_counts()
            self._rare_classes = set(counts[counts < rare_threshold].index)
            if self._rare_classes:
                logger.info(
                    f"Auto-detected {len(self._rare_classes)} rare classes "
                    f"(threshold: {rare_threshold})"
                )

        # Build augmentation factory
        try:
            from src.data.augmentation import AugmentationFactory

            self._aug_factory = AugmentationFactory(
                rare_classes=list(self._rare_classes)
            )
        except ImportError:
            self._aug_factory = None
            logger.warning("AugmentationFactory not available.")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Get sample with class-aware augmentation.

        Overrides the base transform with augmentation appropriate for
        the sample's class (heavy vs extreme).
        """
        row = self.df.iloc[idx]
        image = self._get_image(idx)

        if image is None:
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            label_idx = -1
        else:
            label_str = str(row["label"])
            label_idx = self.label_to_idx.get(label_str, -1)

        # Select appropriate augmentation
        transform = self.transform
        if self._aug_factory is not None:
            label_str = str(row["label"])
            transform = self._aug_factory.get_train_transform(class_name=label_str)

        # Apply transform
        if transform is not None:
            try:
                transformed = transform(image=image)
                image_tensor = transformed["image"]
            except TypeError:
                image_tensor = transform(image)
        else:
            image_tensor = torch.from_numpy(
                image.astype(np.float32) / 255.0
            ).permute(2, 0, 1)

        label_tensor = torch.tensor(label_idx, dtype=torch.long)

        metadata = {
            "skin_tone": str(row.get("skin_tone", "")),
            "dataset_source": str(row.get("dataset_source", "")),
            "is_dermoscopy": bool(row.get("is_dermoscopy", False)),
            "original_path": str(row.get("image_path", "")),
            "is_rare_class": label_str in self._rare_classes if label_idx >= 0 else False,
            "index": idx,
        }

        return image_tensor, label_tensor, metadata

    def get_sample_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler.

        Weight = 1.0 / class_frequency, so rare classes are sampled more.
        Additional 1.5× boost for Fitzpatrick types IV-VI.

        Returns:
            Float tensor of shape (num_samples,).
        """
        counts = self.df["label"].value_counts()
        total = len(self.df)

        weights = []
        for _, row in self.df.iterrows():
            label = str(row["label"])
            class_count = counts.get(label, 1)

            # Inverse frequency weight
            w = total / (self.num_classes * class_count)

            # Boost underrepresented skin tones
            skin_tone = str(row.get("skin_tone", ""))
            if skin_tone in ("IV", "V", "VI", "4", "5", "6"):
                w *= 1.5

            weights.append(w)

        return torch.tensor(weights, dtype=torch.float64)


# ============================================================
# 3. MultiScaleSkinDataset
# ============================================================

class MultiScaleSkinDataset(SkinDiseaseDataset):
    """Dataset returning three image scales for multi-resolution models.

    Returns:
        - full:   Lesion ROI resized to 384×384 (full lesion context)
        - center: Center crop at 224×224 (detailed center texture)
        - macro:  Full image padded to square, resized to 384×384 (body context)

    Args:
        csv_path: Path to CSV manifest.
        full_size: Target size for full and macro scales.
        center_size: Target size for center crop.
        normalize: Whether to apply ImageNet normalization.
        **kwargs: Passed to SkinDiseaseDataset.
    """

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        csv_path: Union[str, Path],
        full_size: int = 384,
        center_size: int = 224,
        normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        # Remove transform from kwargs — we handle it internally
        kwargs.pop("transform", None)
        super().__init__(csv_path, **kwargs)

        self.full_size = full_size
        self.center_size = center_size
        self.normalize = normalize

    def _prepare_tensor(self, image: np.ndarray, size: int) -> torch.Tensor:
        """Resize, normalize, and convert to tensor."""
        img = cv2.resize(image, (size, size))
        img_float = img.astype(np.float32) / 255.0

        if self.normalize:
            img_float = (img_float - self.IMAGENET_MEAN) / self.IMAGENET_STD

        return torch.from_numpy(img_float).permute(2, 0, 1)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Get three-scale sample.

        Returns:
            (full_tensor, center_tensor, macro_tensor, label_tensor, metadata)
        """
        row = self.df.iloc[idx]
        image = self._get_image(idx)

        if image is None:
            image = np.zeros((256, 256, 3), dtype=np.uint8)
            label_idx = -1
        else:
            label_idx = self.label_to_idx.get(str(row["label"]), -1)

        h, w = image.shape[:2]

        # Full: resize to 384×384
        full_tensor = self._prepare_tensor(image, self.full_size)

        # Center: crop center 60%, resize to 224×224
        crop_h = int(h * 0.6)
        crop_w = int(w * 0.6)
        y_start = (h - crop_h) // 2
        x_start = (w - crop_w) // 2
        center_crop = image[y_start:y_start + crop_h, x_start:x_start + crop_w]
        center_tensor = self._prepare_tensor(center_crop, self.center_size)

        # Macro: pad to square, resize to 384×384
        max_dim = max(h, w)
        padded = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
        y_off = (max_dim - h) // 2
        x_off = (max_dim - w) // 2
        padded[y_off:y_off + h, x_off:x_off + w] = image
        macro_tensor = self._prepare_tensor(padded, self.full_size)

        label_tensor = torch.tensor(label_idx, dtype=torch.long)

        metadata = {
            "skin_tone": str(row.get("skin_tone", "")),
            "dataset_source": str(row.get("dataset_source", "")),
            "is_dermoscopy": bool(row.get("is_dermoscopy", False)),
            "original_path": str(row.get("image_path", "")),
            "original_size": (h, w),
            "index": idx,
        }

        return full_tensor, center_tensor, macro_tensor, label_tensor, metadata


# ============================================================
# 4. DermAIDataModule (PyTorch Lightning)
# ============================================================

class DermAIDataModule:
    """PyTorch Lightning-compatible DataModule for DermAI.

    Manages train/val/test dataset creation, sampling, and DataLoader
    configuration from a Hydra/OmegaConf config dict.

    Args:
        config: Configuration dict or DictConfig with keys:
            data.splits_dir, data.image_root, data.batch_size,
            data.num_workers, data.pin_memory, data.prefetch_factor,
            data.use_augmented_dataset, data.augmentation_plan_path,
            data.use_multi_scale
    """

    def __init__(self, config: dict) -> None:
        # Extract config values with defaults
        data_cfg = config if not hasattr(config, "data") else config.get("data", config)

        self.splits_dir = Path(data_cfg.get("splits_dir", "data/splits"))
        self.image_root = Path(data_cfg.get("image_root", ""))
        self.batch_size = int(data_cfg.get("batch_size", 32))
        self.num_workers = int(data_cfg.get("num_workers", 8))
        self.pin_memory = bool(data_cfg.get("pin_memory", True))
        self.prefetch_factor = int(data_cfg.get("prefetch_factor", 2))
        self.persistent_workers = bool(data_cfg.get("persistent_workers", True))
        self.use_augmented = bool(data_cfg.get("use_augmented_dataset", True))
        self.use_multi_scale = bool(data_cfg.get("use_multi_scale", False))
        self.augmentation_plan_path = data_cfg.get("augmentation_plan_path", "")
        self.use_cache = bool(data_cfg.get("use_cache", False))

        # Datasets (created in setup)
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None
        self.label_to_idx: Optional[dict] = None

    def setup(self, stage: Optional[str] = None) -> None:
        """Create dataset instances.

        Args:
            stage: One of 'fit', 'validate', 'test', or None (all).
        """
        train_csv = self.splits_dir / "train.csv"
        val_csv = self.splits_dir / "val.csv"
        test_csv = self.splits_dir / "test.csv"

        # Build label mapping from training data
        if train_csv.exists():
            train_df = pd.read_csv(train_csv)
            unique_labels = sorted(train_df["label"].dropna().unique())
            self.label_to_idx = {lbl: i for i, lbl in enumerate(unique_labels)}
        else:
            logger.warning(f"Training CSV not found: {train_csv}")
            self.label_to_idx = {}

        # Shared kwargs
        base_kwargs = {
            "image_root": str(self.image_root),
            "label_to_idx": self.label_to_idx,
            "use_cache": self.use_cache,
        }

        # Validation / test transforms
        try:
            from src.data.augmentation import AugmentationFactory
            val_transform = AugmentationFactory().get_val_transform()
        except ImportError:
            val_transform = None

        # Training dataset
        if stage in (None, "fit"):
            if train_csv.exists():
                if self.use_multi_scale:
                    self.train_dataset = MultiScaleSkinDataset(
                        csv_path=train_csv, **base_kwargs
                    )
                elif self.use_augmented:
                    self.train_dataset = AugmentedSkinDataset(
                        csv_path=train_csv,
                        augmentation_plan_path=self.augmentation_plan_path,
                        **base_kwargs,
                    )
                else:
                    self.train_dataset = SkinDiseaseDataset(
                        csv_path=train_csv, **base_kwargs
                    )
                logger.info(f"Train dataset: {len(self.train_dataset)} samples")

        # Validation dataset
        if stage in (None, "fit", "validate"):
            if val_csv.exists():
                self.val_dataset = SkinDiseaseDataset(
                    csv_path=val_csv,
                    transform=val_transform,
                    **base_kwargs,
                )
                logger.info(f"Val dataset: {len(self.val_dataset)} samples")

        # Test dataset
        if stage in (None, "test"):
            if test_csv.exists():
                self.test_dataset = SkinDiseaseDataset(
                    csv_path=test_csv,
                    transform=val_transform,
                    **base_kwargs,
                )
                logger.info(f"Test dataset: {len(self.test_dataset)} samples")

    def train_dataloader(self) -> DataLoader:
        """Training DataLoader with WeightedRandomSampler."""
        if self.train_dataset is None:
            raise RuntimeError("Call setup() first")

        # Build sampler for class balance
        sampler = None
        if isinstance(self.train_dataset, AugmentedSkinDataset):
            weights = self.train_dataset.get_sample_weights()
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(self.train_dataset),
                replacement=True,
            )

        # MultiScale dataset needs custom collate
        collate_fn = None
        if isinstance(self.train_dataset, MultiScaleSkinDataset):
            collate_fn = self._multi_scale_collate_fn

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=True,
            collate_fn=collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """Validation DataLoader with sequential sampler."""
        if self.val_dataset is None:
            raise RuntimeError("Call setup() first")

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=self.prefetch_factor if self.num_workers > 0 else None,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        """Test DataLoader with sequential sampler."""
        if self.test_dataset is None:
            raise RuntimeError("Call setup() first")

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=False,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Cleanup resources."""
        if self.train_dataset and hasattr(self.train_dataset, "_cache"):
            self.train_dataset._cache.clear()
        if self.val_dataset and hasattr(self.val_dataset, "_cache"):
            self.val_dataset._cache.clear()
        if self.test_dataset and hasattr(self.test_dataset, "_cache"):
            self.test_dataset._cache.clear()
        logger.info("DataModule teardown complete.")

    @staticmethod
    def _multi_scale_collate_fn(
        batch: list,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]:
        """Custom collate for MultiScaleSkinDataset."""
        full_tensors = torch.stack([b[0] for b in batch])
        center_tensors = torch.stack([b[1] for b in batch])
        macro_tensors = torch.stack([b[2] for b in batch])
        labels = torch.stack([b[3] for b in batch])
        metadata = [b[4] for b in batch]
        return full_tensors, center_tensors, macro_tensors, labels, metadata


# ============================================================
# 5. Utility Functions
# ============================================================

def verify_dataset_integrity(
    csv_path: Union[str, Path],
    image_root: Union[str, Path] = "",
    check_readable: bool = True,
    max_check: int = 0,
) -> dict:
    """Verify that all images in the CSV exist and are readable.

    Args:
        csv_path: Path to CSV manifest.
        image_root: Root directory for image paths.
        check_readable: If True, attempt to open each image.
        max_check: Maximum images to check (0 = all).

    Returns:
        Report dict with: total, missing, corrupted, valid, missing_paths, corrupted_paths.
    """
    df = pd.read_csv(csv_path)
    image_root = Path(image_root) if image_root else Path()

    report = {
        "total": len(df),
        "missing": 0,
        "corrupted": 0,
        "valid": 0,
        "missing_paths": [],
        "corrupted_paths": [],
    }

    check_count = max_check if max_check > 0 else len(df)

    for i, row in tqdm(
        df.head(check_count).iterrows(),
        total=check_count,
        desc="Verifying integrity",
    ):
        img_path = image_root / row["image_path"]

        if not img_path.exists():
            report["missing"] += 1
            report["missing_paths"].append(str(img_path))
            continue

        if check_readable:
            try:
                if _PIL_AVAILABLE:
                    img = PILImage.open(str(img_path))
                    img.verify()
                else:
                    img = cv2.imread(str(img_path))
                    if img is None:
                        raise ValueError("cv2 returned None")
                report["valid"] += 1
            except Exception:
                report["corrupted"] += 1
                report["corrupted_paths"].append(str(img_path))
        else:
            report["valid"] += 1

    logger.info(
        f"Integrity check: {report['valid']}/{report['total']} valid, "
        f"{report['missing']} missing, {report['corrupted']} corrupted"
    )
    return report


def compute_class_weights(
    csv_path: Union[str, Path],
    method: str = "inverse_frequency",
    smoothing: float = 0.1,
) -> torch.Tensor:
    """Compute class weights from CSV label distribution.

    Args:
        csv_path: Path to CSV with 'label' column.
        method: 'inverse_frequency' or 'effective_number'.
        smoothing: Smoothing factor to prevent extreme weights.

    Returns:
        Float tensor of shape (num_classes,), one weight per class.
    """
    df = pd.read_csv(csv_path)
    labels = sorted(df["label"].dropna().unique())
    counts = df["label"].value_counts()

    num_classes = len(labels)
    total = len(df)

    if method == "inverse_frequency":
        weights = []
        for label in labels:
            count = counts.get(label, 1)
            w = total / (num_classes * count)
            weights.append(w)

    elif method == "effective_number":
        # Effective Number of Samples (Cui et al., 2019)
        beta = 1.0 - smoothing
        weights = []
        for label in labels:
            count = counts.get(label, 1)
            effective = (1.0 - beta**count) / (1.0 - beta)
            w = 1.0 / effective
            weights.append(w)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Normalize so weights sum to num_classes
    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    weight_tensor = weight_tensor / weight_tensor.sum() * num_classes

    return weight_tensor


def get_dataloader_stats(
    dataloader: DataLoader,
    num_batches: int = 10,
) -> dict:
    """Compute statistics from the first N batches of a DataLoader.

    Args:
        dataloader: PyTorch DataLoader.
        num_batches: Number of batches to sample.

    Returns:
        Dict with: mean, std, class_distribution, batch_shapes.
    """
    means = []
    stds = []
    class_counts: dict[int, int] = {}
    batch_shapes = []

    for i, batch in enumerate(dataloader):
        if i >= num_batches:
            break

        # Handle different return formats
        if isinstance(batch, (tuple, list)):
            images = batch[0]
            labels = batch[1] if len(batch) > 1 else None
        else:
            images = batch
            labels = None

        batch_shapes.append(tuple(images.shape))

        # Channel-wise statistics
        means.append(images.mean(dim=[0, 2, 3]).numpy())
        stds.append(images.std(dim=[0, 2, 3]).numpy())

        # Class distribution
        if labels is not None and labels.ndim == 1:
            for label in labels.numpy():
                lbl = int(label)
                class_counts[lbl] = class_counts.get(lbl, 0) + 1

    return {
        "mean": np.stack(means).mean(axis=0).tolist() if means else [],
        "std": np.stack(stds).mean(axis=0).tolist() if stds else [],
        "class_distribution": dict(sorted(class_counts.items())),
        "batch_shapes": batch_shapes,
        "num_batches_sampled": min(num_batches, len(batch_shapes)),
    }
