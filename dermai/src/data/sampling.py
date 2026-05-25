"""
DermAI — DataLoader Configuration & Sampling Strategy
Advanced samplers, curriculum learning, and data pipeline benchmarking.

Classes:
    1. ClassBalancedSampler — Inverse-frequency weighting with skin-tone boost
    2. CurriculumSampler — Three-phase curriculum learning
    3. DataConfig — Complete DataLoader hyperparameters
    4. DataPipelineBenchmark — Throughput and bottleneck analysis

Functions:
    - create_dataloaders — Build train/val/test DataLoaders from config

Usage:
    from src.data.sampling import DataConfig, create_dataloaders

    config = DataConfig(batch_size=32, sampler_type='balanced')
    loaders = create_dataloaders(config, datasets)
"""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

logger = logging.getLogger("dermai.sampling")


# ============================================================
# 1. ClassBalancedSampler
# ============================================================

class ClassBalancedSampler(WeightedRandomSampler):
    """Weighted sampler with class balancing and Fitzpatrick-aware boosting.

    Extends WeightedRandomSampler with:
        - Automatic inverse-frequency weight computation
        - Optional up-weighting for rare Fitzpatrick types (IV, V, VI)
        - Optional dermoscopy image boosting during warmup epochs
        - Distribution reporting

    Args:
        labels: Integer class labels for all samples.
        skin_tones: Optional Fitzpatrick type strings per sample.
        is_dermoscopy: Optional boolean flags per sample.
        boost_dark_skin: Factor to up-weight Fitzpatrick IV-VI samples.
        boost_dermoscopy: Factor to up-weight dermoscopy images.
        num_samples: Number of samples per epoch (default: dataset size).
        replacement: Whether to sample with replacement.
    """

    DARK_SKIN_TYPES = {"IV", "V", "VI", "4", "5", "6"}

    def __init__(
        self,
        labels: list[int],
        skin_tones: Optional[list[str]] = None,
        is_dermoscopy: Optional[list[bool]] = None,
        boost_dark_skin: float = 1.5,
        boost_dermoscopy: float = 1.0,
        num_samples: Optional[int] = None,
        replacement: bool = True,
    ) -> None:
        self._labels = labels
        self._skin_tones = skin_tones
        self._is_dermoscopy = is_dermoscopy

        # Compute per-sample weights
        weights = self._compute_weights(
            labels, skin_tones, is_dermoscopy,
            boost_dark_skin, boost_dermoscopy,
        )

        _num_samples = num_samples if num_samples is not None else len(labels)
        super().__init__(weights=weights, num_samples=_num_samples, replacement=replacement)

    @staticmethod
    def _compute_weights(
        labels: list[int],
        skin_tones: Optional[list[str]],
        is_dermoscopy: Optional[list[bool]],
        boost_dark_skin: float,
        boost_dermoscopy: float,
    ) -> list[float]:
        """Compute per-sample weights."""
        # Class frequency weights
        label_array = np.array(labels)
        unique_labels, counts = np.unique(label_array, return_counts=True)
        total = len(labels)
        num_classes = len(unique_labels)

        class_weight = {}
        for lbl, cnt in zip(unique_labels, counts):
            class_weight[int(lbl)] = total / (num_classes * cnt)

        weights = []
        for i, label in enumerate(labels):
            w = class_weight.get(int(label), 1.0)

            # Boost dark skin tones
            if skin_tones and boost_dark_skin > 1.0:
                tone = str(skin_tones[i]) if i < len(skin_tones) else ""
                if tone in ClassBalancedSampler.DARK_SKIN_TYPES:
                    w *= boost_dark_skin

            # Boost dermoscopy
            if is_dermoscopy and boost_dermoscopy > 1.0:
                if i < len(is_dermoscopy) and is_dermoscopy[i]:
                    w *= boost_dermoscopy

            weights.append(w)

        return weights

    def get_class_distribution(self) -> dict[int, float]:
        """Estimate effective samples per class per epoch.

        Returns:
            Dict mapping class index → expected samples per epoch.
        """
        weights_array = np.array(list(self.weights), dtype=np.float64)
        labels_array = np.array(self._labels)

        total_weight = weights_array.sum()
        if total_weight == 0:
            return {}

        probabilities = weights_array / total_weight
        distribution: dict[int, float] = {}

        for label in np.unique(labels_array):
            mask = labels_array == label
            class_prob = probabilities[mask].sum()
            distribution[int(label)] = round(class_prob * self.num_samples, 1)

        return dict(sorted(distribution.items()))


# ============================================================
# 2. CurriculumSampler
# ============================================================

class CurriculumSampler(Sampler):
    """Curriculum learning sampler — easy examples first, hard later.

    Three phases:
        Phase 1 (epochs 1–10):  Only easiest 70% of training data
        Phase 2 (epochs 11–25): All data
        Phase 3 (epochs 26+):   Over-sample top 30% hardest examples

    Difficulty is computed as: 1 - max_softmax_confidence
    (low confidence → hard example)

    Args:
        dataset: PyTorch Dataset.
        difficulty_scores_path: Path to pickled difficulty scores dict.
            Format: {sample_index: float_difficulty_score}
        phases: List of phase dicts defining epoch ranges and strategies.
        initial_epoch: Starting epoch number.
    """

    DEFAULT_PHASES = [
        {"name": "easy_first", "start_epoch": 1, "end_epoch": 10, "percentile": 70, "strategy": "easy"},
        {"name": "all_data", "start_epoch": 11, "end_epoch": 25, "percentile": 100, "strategy": "all"},
        {"name": "hard_mining", "start_epoch": 26, "end_epoch": 999, "percentile": 30, "strategy": "hard"},
    ]

    def __init__(
        self,
        dataset: Dataset,
        difficulty_scores_path: Optional[Union[str, Path]] = None,
        phases: Optional[list[dict]] = None,
        initial_epoch: int = 1,
    ) -> None:
        self.dataset = dataset
        self.dataset_size = len(dataset)
        self.current_epoch = initial_epoch
        self.phases = phases or self.DEFAULT_PHASES

        # Load difficulty scores
        self.difficulty: dict[int, float] = {}
        if difficulty_scores_path and Path(difficulty_scores_path).exists():
            with open(difficulty_scores_path, "rb") as f:
                self.difficulty = pickle.load(f)
            logger.info(
                f"Loaded difficulty scores for {len(self.difficulty)} samples"
            )
        else:
            # Default: random difficulty (no curriculum effect)
            self.difficulty = {i: np.random.random() for i in range(self.dataset_size)}
            logger.info(
                "No difficulty scores found. Using random order (no curriculum)."
            )

        # Sort indices by difficulty (ascending = easy first)
        self._sorted_indices = sorted(
            range(self.dataset_size),
            key=lambda i: self.difficulty.get(i, 0.5),
        )

    def set_epoch(self, epoch: int) -> None:
        """Set current epoch to switch curriculum phase.

        Args:
            epoch: Current training epoch (1-indexed).
        """
        self.current_epoch = epoch
        phase = self._get_current_phase()
        logger.info(f"Epoch {epoch}: Curriculum phase '{phase['name']}'")

    def _get_current_phase(self) -> dict:
        """Get the active phase for the current epoch."""
        for phase in self.phases:
            if phase["start_epoch"] <= self.current_epoch <= phase["end_epoch"]:
                return phase
        return self.phases[-1]  # Default: last phase

    def __iter__(self):
        """Generate sample indices for the current epoch."""
        phase = self._get_current_phase()
        strategy = phase["strategy"]
        percentile = phase["percentile"]

        if strategy == "easy":
            # Only easiest N% of data
            cutoff = int(self.dataset_size * percentile / 100)
            indices = self._sorted_indices[:cutoff]
            np.random.shuffle(indices)

        elif strategy == "hard":
            # Over-sample hardest N%
            hard_cutoff = int(self.dataset_size * (1 - percentile / 100))
            hard_indices = self._sorted_indices[hard_cutoff:]
            easy_indices = self._sorted_indices[:hard_cutoff]

            # 60% hard, 40% easy
            num_hard = int(self.dataset_size * 0.6)
            num_easy = self.dataset_size - num_hard

            hard_sampled = np.random.choice(
                hard_indices, size=min(num_hard, len(hard_indices) * 3),
                replace=True,
            ).tolist()
            easy_sampled = np.random.choice(
                easy_indices, size=min(num_easy, len(easy_indices)),
                replace=False,
            ).tolist()

            indices = hard_sampled + easy_sampled
            np.random.shuffle(indices)

        else:  # "all"
            indices = list(range(self.dataset_size))
            np.random.shuffle(indices)

        return iter(indices)

    def __len__(self) -> int:
        phase = self._get_current_phase()
        if phase["strategy"] == "easy":
            return int(self.dataset_size * phase["percentile"] / 100)
        return self.dataset_size

    @staticmethod
    def compute_difficulty_scores(
        model: Any,
        dataloader: DataLoader,
        device: str = "cpu",
        save_path: Optional[Union[str, Path]] = None,
    ) -> dict[int, float]:
        """Compute difficulty scores from model predictions.

        Difficulty = 1 - max(softmax(logits))
        High difficulty = model is uncertain = hard example.

        Args:
            model: Trained PyTorch model.
            dataloader: DataLoader to evaluate.
            device: Device for inference.
            save_path: Optional path to save pickle.

        Returns:
            Dict mapping sample index → difficulty score.
        """
        model.eval()
        difficulty: dict[int, float] = {}
        global_idx = 0

        with torch.no_grad():
            for batch in dataloader:
                images = batch[0].to(device)
                logits = model(images)
                probs = torch.softmax(logits, dim=1)
                max_probs = probs.max(dim=1).values

                for prob in max_probs.cpu().numpy():
                    difficulty[global_idx] = round(float(1.0 - prob), 4)
                    global_idx += 1

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                pickle.dump(difficulty, f)
            logger.info(f"Difficulty scores saved to {save_path}")

        return difficulty


# ============================================================
# 3. DataConfig
# ============================================================

@dataclass
class DataConfig:
    """Complete DataLoader configuration with validation.

    Args:
        batch_size: Training batch size.
        num_workers: Number of data loading workers.
        pin_memory: Pin memory for GPU transfer.
        persistent_workers: Keep workers alive between epochs.
        prefetch_factor: Number of batches to prefetch per worker.
        use_curriculum: Enable curriculum learning.
        curriculum_phases: Custom curriculum phase definitions.
        sampler_type: One of 'balanced', 'curriculum', 'random'.
        boost_dark_skin: Weight boost for Fitzpatrick IV-VI.
        boost_dermoscopy: Weight boost for dermoscopy images.
        drop_last: Drop incomplete last batch during training.
        img_size: Target image size.
    """

    batch_size: int = 32
    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    use_curriculum: bool = False
    curriculum_phases: Optional[list[dict]] = None
    sampler_type: str = "balanced"  # 'balanced', 'curriculum', 'random'
    boost_dark_skin: float = 1.5
    boost_dermoscopy: float = 1.0
    drop_last: bool = True
    img_size: int = 224
    difficulty_scores_path: Optional[str] = None

    def __post_init__(self) -> None:
        """Validate configuration."""
        assert self.batch_size > 0, "batch_size must be positive"
        assert self.num_workers >= 0, "num_workers must be non-negative"
        assert self.prefetch_factor >= 1, "prefetch_factor must be >= 1"
        assert self.sampler_type in ("balanced", "curriculum", "random"), \
            f"Invalid sampler_type: {self.sampler_type}"

        if self.sampler_type == "curriculum":
            self.use_curriculum = True

        if self.num_workers == 0:
            self.persistent_workers = False

    @property
    def effective_batch_size(self) -> int:
        """Effective batch size considering gradient accumulation (if any)."""
        return self.batch_size


# ============================================================
# 4. create_dataloaders
# ============================================================

def create_dataloaders(
    config: DataConfig,
    datasets: dict[str, Dataset],
    collate_fn: Optional[Any] = None,
) -> dict[str, DataLoader]:
    """Create train/val/test DataLoaders from config and datasets.

    Args:
        config: DataConfig instance.
        datasets: Dict with keys 'train', 'val', 'test' → Dataset instances.
        collate_fn: Optional custom collate function.

    Returns:
        Dict with keys 'train', 'val', 'test' → DataLoader instances.
    """
    loaders = {}

    # --- Train DataLoader ---
    if "train" in datasets:
        train_ds = datasets["train"]
        sampler = _build_sampler(config, train_ds)

        loaders["train"] = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
            persistent_workers=config.persistent_workers,
            drop_last=config.drop_last,
            collate_fn=collate_fn,
        )

        _log_dataloader_info("Train", loaders["train"], train_ds, config)

    # --- Val DataLoader ---
    if "val" in datasets:
        loaders["val"] = DataLoader(
            datasets["val"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
            persistent_workers=config.persistent_workers,
            drop_last=False,
            collate_fn=collate_fn,
        )

    # --- Test DataLoader ---
    if "test" in datasets:
        loaders["test"] = DataLoader(
            datasets["test"],
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            drop_last=False,
            collate_fn=collate_fn,
        )

    return loaders


def _build_sampler(config: DataConfig, dataset: Dataset) -> Optional[Sampler]:
    """Build the appropriate sampler based on config."""
    if config.sampler_type == "random":
        return None

    if config.sampler_type == "curriculum":
        return CurriculumSampler(
            dataset=dataset,
            difficulty_scores_path=config.difficulty_scores_path,
            phases=config.curriculum_phases,
        )

    if config.sampler_type == "balanced":
        # Extract labels and optional metadata
        labels = []
        skin_tones = []
        is_dermoscopy_list = []

        if hasattr(dataset, "labels"):
            labels = dataset.labels
        elif hasattr(dataset, "df"):
            labels = [
                dataset.label_to_idx.get(str(lbl), -1)
                for lbl in dataset.df["label"]
            ]

        if hasattr(dataset, "df"):
            if "skin_tone" in dataset.df.columns:
                skin_tones = dataset.df["skin_tone"].fillna("").tolist()
            if "is_dermoscopy" in dataset.df.columns:
                is_dermoscopy_list = dataset.df["is_dermoscopy"].fillna(False).tolist()

        return ClassBalancedSampler(
            labels=labels,
            skin_tones=skin_tones if skin_tones else None,
            is_dermoscopy=is_dermoscopy_list if is_dermoscopy_list else None,
            boost_dark_skin=config.boost_dark_skin,
            boost_dermoscopy=config.boost_dermoscopy,
        )

    return None


def _log_dataloader_info(
    name: str,
    loader: DataLoader,
    dataset: Dataset,
    config: DataConfig,
) -> None:
    """Log DataLoader configuration details."""
    num_batches = len(loader) if hasattr(loader, "__len__") else "?"
    logger.info(
        f"{name} DataLoader: "
        f"batch_size={config.batch_size}, "
        f"samples={len(dataset)}, "
        f"batches={num_batches}, "
        f"workers={config.num_workers}, "
        f"sampler={config.sampler_type}"
    )


# ============================================================
# 5. DataPipelineBenchmark
# ============================================================

@dataclass
class BenchmarkReport:
    """Data pipeline benchmark results."""

    num_batches: int = 0
    total_images: int = 0
    total_time_sec: float = 0.0
    avg_batch_time_ms: float = 0.0
    throughput_img_per_sec: float = 0.0
    min_batch_time_ms: float = 0.0
    max_batch_time_ms: float = 0.0
    p50_batch_time_ms: float = 0.0
    p95_batch_time_ms: float = 0.0
    bottleneck: str = ""
    recommendation: str = ""


class DataPipelineBenchmark:
    """Benchmark data loading pipeline for performance analysis.

    Measures throughput, latency percentiles, and provides
    optimization recommendations.
    """

    @staticmethod
    def benchmark(
        dataloader: DataLoader,
        num_batches: int = 100,
        warmup_batches: int = 5,
    ) -> BenchmarkReport:
        """Benchmark a DataLoader's throughput.

        Args:
            dataloader: DataLoader to benchmark.
            num_batches: Number of batches to time.
            warmup_batches: Number of warmup batches (not timed).

        Returns:
            BenchmarkReport with timing statistics and recommendations.
        """
        batch_times = []
        total_images = 0
        batch_size = dataloader.batch_size or 1

        logger.info(
            f"Benchmarking DataLoader: {num_batches} batches "
            f"(+ {warmup_batches} warmup)..."
        )

        for i, batch in enumerate(dataloader):
            if i < warmup_batches:
                continue

            if i >= warmup_batches + num_batches:
                break

            t0 = time.perf_counter()

            # Simulate GPU transfer
            if isinstance(batch, (tuple, list)):
                images = batch[0]
                if torch.cuda.is_available():
                    _ = images.cuda(non_blocking=True)
                total_images += images.shape[0]
            else:
                total_images += batch_size

            batch_times.append((time.perf_counter() - t0) * 1000)

        if not batch_times:
            logger.warning("No batches were timed. Check dataset size.")
            return BenchmarkReport()

        times_array = np.array(batch_times)
        total_time = times_array.sum() / 1000  # Convert to seconds

        report = BenchmarkReport(
            num_batches=len(batch_times),
            total_images=total_images,
            total_time_sec=round(total_time, 2),
            avg_batch_time_ms=round(float(times_array.mean()), 2),
            throughput_img_per_sec=round(total_images / max(total_time, 1e-6), 1),
            min_batch_time_ms=round(float(times_array.min()), 2),
            max_batch_time_ms=round(float(times_array.max()), 2),
            p50_batch_time_ms=round(float(np.percentile(times_array, 50)), 2),
            p95_batch_time_ms=round(float(np.percentile(times_array, 95)), 2),
        )

        # Bottleneck analysis
        num_workers = dataloader.num_workers if hasattr(dataloader, "num_workers") else 0
        p95_p50_ratio = report.p95_batch_time_ms / max(report.p50_batch_time_ms, 1e-6)

        if p95_p50_ratio > 3.0:
            report.bottleneck = "I/O bound (high latency variance)"
            report.recommendation = (
                f"Increase num_workers (currently {num_workers}). "
                f"Try {min(16, num_workers * 2)} workers. "
                "Consider SSD storage or image caching."
            )
        elif report.avg_batch_time_ms > 100:
            report.bottleneck = "CPU bound (slow transforms)"
            report.recommendation = (
                "Optimize augmentation pipeline. Consider precomputing "
                "transforms or using GPU-accelerated augmentation (DALI)."
            )
        elif report.avg_batch_time_ms < 5:
            report.bottleneck = "GPU bound (data loading is not the bottleneck)"
            report.recommendation = (
                "Data pipeline is faster than GPU processing. "
                "Consider increasing batch size or model complexity."
            )
        else:
            report.bottleneck = "Balanced"
            report.recommendation = "Pipeline is well-balanced. No changes needed."

        logger.info(
            f"Benchmark: {report.throughput_img_per_sec:.0f} img/sec, "
            f"avg {report.avg_batch_time_ms:.1f}ms/batch, "
            f"bottleneck: {report.bottleneck}"
        )

        return report
