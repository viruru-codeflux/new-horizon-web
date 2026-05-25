#!/usr/bin/env python3
"""
DermAI — Dataset Inspector
Scans all downloaded datasets and generates a unified master inventory CSV
plus EDA report with charts.

Usage:
    python scripts/inspect_datasets.py

Outputs:
    - data/metadata/master_inventory.csv
    - data/metadata/class_distribution.png
    - data/metadata/skin_tone_distribution.png
    - data/metadata/image_quality_histogram.png
"""

import csv
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from rich.console import Console
from rich.table import Table
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler("data/inspect.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("dermai.inspect")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_METADATA = PROJECT_ROOT / "data" / "metadata"
DATA_METADATA.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}

# Matplotlib style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


# ---------------------------------------------------------------------------
# Dataset Scanners
# ---------------------------------------------------------------------------
class DatasetScanner:
    """Base scanner for individual datasets."""

    def __init__(self, name: str, root_dir: Path) -> None:
        self.name = name
        self.root_dir = root_dir

    def scan(self) -> list[dict]:
        """Scan dataset and return list of image metadata dicts."""
        raise NotImplementedError

    def _get_image_info(
        self,
        img_path: Path,
        label: str = "unknown",
        skin_tone: str = "",
        split_source: str = "",
        is_dermoscopy: bool = False,
    ) -> Optional[dict]:
        """Extract image metadata."""
        try:
            with Image.open(img_path) as img:
                width, height = img.size
            file_size_kb = img_path.stat().st_size / 1024
            return {
                "image_path": str(img_path.relative_to(PROJECT_ROOT)),
                "dataset_source": self.name,
                "label": label,
                "skin_tone_fitzpatrick": skin_tone,
                "split_source": split_source,
                "image_width": width,
                "image_height": height,
                "file_size_kb": round(file_size_kb, 1),
                "is_dermoscopy": is_dermoscopy,
            }
        except Exception as e:
            logger.warning(f"Could not read {img_path}: {e}")
            return None


class ISICScanner(DatasetScanner):
    """Scan ISIC 2019 dataset."""

    def __init__(self) -> None:
        super().__init__("isic_2019", DATA_RAW / "isic_2019")

    def scan(self) -> list[dict]:
        records = []
        if not self.root_dir.exists():
            logger.warning(f"ISIC directory not found: {self.root_dir}")
            return records

        # Try to load ground truth CSV
        gt_file = self.root_dir / "ISIC_2019_Training_GroundTruth.csv"
        label_map = {}
        if gt_file.exists():
            df = pd.read_csv(gt_file)
            # ISIC uses one-hot encoding: MEL, NV, BCC, AK, BKL, DF, VASC, SCC, UNK
            label_cols = [c for c in df.columns if c != "image"]
            for _, row in df.iterrows():
                img_id = row["image"]
                for col in label_cols:
                    if row[col] == 1.0:
                        label_map[img_id] = col
                        break

        # Scan images
        images_dir = self.root_dir / "images"
        if not images_dir.exists():
            images_dir = self.root_dir

        for img_path in tqdm(
            sorted(images_dir.rglob("*")), desc="Scanning ISIC 2019"
        ):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_id = img_path.stem
            label = label_map.get(img_id, "unknown")
            info = self._get_image_info(
                img_path, label=label, is_dermoscopy=True, split_source="isic_2019"
            )
            if info:
                records.append(info)

        return records


class HAM10000Scanner(DatasetScanner):
    """Scan HAM10000 dataset."""

    def __init__(self) -> None:
        super().__init__("ham10000", DATA_RAW / "ham10000")

    def scan(self) -> list[dict]:
        records = []
        if not self.root_dir.exists():
            logger.warning(f"HAM10000 directory not found: {self.root_dir}")
            return records

        # Load metadata CSV
        meta_file = None
        for candidate in [
            "HAM10000_metadata.csv",
            "HAM10000_metadata",
            "hmnist_28_28_RGB.csv",
        ]:
            p = self.root_dir / candidate
            if p.exists():
                meta_file = p
                break

        label_map = {}
        if meta_file and meta_file.suffix == ".csv":
            df = pd.read_csv(meta_file)
            if "image_id" in df.columns and "dx" in df.columns:
                for _, row in df.iterrows():
                    label_map[row["image_id"]] = row["dx"]

        for img_path in tqdm(
            sorted(self.root_dir.rglob("*")), desc="Scanning HAM10000"
        ):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img_id = img_path.stem
            label = label_map.get(img_id, "unknown")
            info = self._get_image_info(
                img_path, label=label, is_dermoscopy=True, split_source="ham10000"
            )
            if info:
                records.append(info)

        return records


class Fitzpatrick17KScanner(DatasetScanner):
    """Scan Fitzpatrick17K dataset."""

    def __init__(self) -> None:
        super().__init__("fitzpatrick17k", DATA_RAW / "fitzpatrick17k")

    def scan(self) -> list[dict]:
        records = []
        if not self.root_dir.exists():
            logger.warning(f"Fitzpatrick17K directory not found: {self.root_dir}")
            return records

        # Load CSV with skin tone labels
        csv_path = self.root_dir / "fitzpatrick17k.csv"
        meta_df = None
        if csv_path.exists():
            meta_df = pd.read_csv(csv_path)

        images_dir = self.root_dir / "images"
        if not images_dir.exists():
            images_dir = self.root_dir

        for img_path in tqdm(
            sorted(images_dir.rglob("*")), desc="Scanning Fitzpatrick17K"
        ):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label = "unknown"
            skin_tone = ""

            if meta_df is not None:
                idx_str = img_path.stem.replace("fitz_", "")
                try:
                    idx = int(idx_str)
                    if idx < len(meta_df):
                        row = meta_df.iloc[idx]
                        label = str(row.get("label", row.get("three_partition_label", "unknown")))
                        fitz = row.get("fitzpatrick_scale", row.get("fitzpatrick", ""))
                        skin_tone = str(fitz) if pd.notna(fitz) else ""
                except (ValueError, IndexError):
                    pass

            info = self._get_image_info(
                img_path,
                label=label,
                skin_tone=skin_tone,
                is_dermoscopy=False,
                split_source="fitzpatrick17k",
            )
            if info:
                records.append(info)

        return records


class PADUFES20Scanner(DatasetScanner):
    """Scan PAD-UFES-20 dataset."""

    def __init__(self) -> None:
        super().__init__("pad_ufes_20", DATA_RAW / "pad_ufes_20")

    def scan(self) -> list[dict]:
        records = []
        if not self.root_dir.exists():
            logger.warning(f"PAD-UFES-20 directory not found: {self.root_dir}")
            return records

        # PAD-UFES-20 often uses folder names as labels
        for img_path in tqdm(
            sorted(self.root_dir.rglob("*")), desc="Scanning PAD-UFES-20"
        ):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # Infer label from parent folder
            label = img_path.parent.name
            if label in ("images", "pad_ufes_20"):
                label = "unknown"

            info = self._get_image_info(
                img_path,
                label=label,
                is_dermoscopy=False,
                split_source="pad_ufes_20",
            )
            if info:
                records.append(info)

        return records


class DermNetNZScanner(DatasetScanner):
    """Scan DermNet NZ dataset."""

    def __init__(self) -> None:
        super().__init__("dermnet_nz", DATA_RAW / "dermnet_nz")

    def scan(self) -> list[dict]:
        records = []
        if not self.root_dir.exists():
            logger.warning(f"DermNet NZ directory not found: {self.root_dir}")
            return records

        for img_path in tqdm(
            sorted(self.root_dir.rglob("*")), desc="Scanning DermNet NZ"
        ):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            # DermNet uses folder hierarchy: category/condition/image
            label = img_path.parent.name
            if label in ("dermnet_nz", "images", "train", "test"):
                label = "unknown"

            info = self._get_image_info(
                img_path,
                label=label,
                is_dermoscopy=False,
                split_source="dermnet_nz",
            )
            if info:
                records.append(info)

        return records


SCANNERS = [
    ISICScanner,
    HAM10000Scanner,
    Fitzpatrick17KScanner,
    PADUFES20Scanner,
    DermNetNZScanner,
]


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def generate_class_distribution_chart(df: pd.DataFrame) -> None:
    """Generate class distribution bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Overall class distribution
    class_counts = df["label"].value_counts().head(30)
    ax1 = axes[0]
    bars = ax1.barh(class_counts.index, class_counts.values, color=sns.color_palette("viridis", len(class_counts)))
    ax1.set_xlabel("Number of Images")
    ax1.set_title("Class Distribution (Top 30)")
    ax1.invert_yaxis()

    # Per-dataset breakdown
    ax2 = axes[1]
    pivot = df.groupby(["dataset_source", "label"]).size().unstack(fill_value=0)
    top_classes = df["label"].value_counts().head(15).index
    pivot_top = pivot[pivot.columns.intersection(top_classes)]
    pivot_top.T.plot(kind="barh", stacked=True, ax=ax2, colormap="Set2")
    ax2.set_xlabel("Number of Images")
    ax2.set_title("Class Distribution by Dataset (Top 15)")
    ax2.invert_yaxis()
    ax2.legend(title="Dataset", bbox_to_anchor=(1.05, 1), loc="upper left")

    plt.tight_layout()
    out_path = DATA_METADATA / "class_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path}")


def generate_skin_tone_chart(df: pd.DataFrame) -> None:
    """Generate Fitzpatrick skin tone distribution chart."""
    df_tone = df[df["skin_tone_fitzpatrick"].astype(str).str.strip() != ""]
    df_tone = df_tone[df_tone["skin_tone_fitzpatrick"].notna()]

    if len(df_tone) == 0:
        logger.warning("No skin tone labels available for charting.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Skin tone distribution
    ax1 = axes[0]
    tone_counts = df_tone["skin_tone_fitzpatrick"].value_counts().sort_index()
    colors = ["#FDDCB5", "#F2C492", "#D4A574", "#A67B5B", "#6B4226", "#3B2214"]
    tone_colors = colors[: len(tone_counts)]
    ax1.bar(tone_counts.index.astype(str), tone_counts.values, color=tone_colors)
    ax1.set_xlabel("Fitzpatrick Type")
    ax1.set_ylabel("Number of Images")
    ax1.set_title("Skin Tone Distribution (Fitzpatrick Scale)")

    # Cross-tab: skin tone vs top diseases
    ax2 = axes[1]
    top_diseases = df_tone["label"].value_counts().head(10).index
    cross = pd.crosstab(
        df_tone[df_tone["label"].isin(top_diseases)]["label"],
        df_tone[df_tone["label"].isin(top_diseases)]["skin_tone_fitzpatrick"],
    )
    cross.plot(kind="barh", stacked=True, ax=ax2, colormap="YlOrBr")
    ax2.set_xlabel("Number of Images")
    ax2.set_title("Skin Tone × Disease (Top 10)")
    ax2.legend(title="Fitzpatrick", bbox_to_anchor=(1.05, 1))

    plt.tight_layout()
    out_path = DATA_METADATA / "skin_tone_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path}")


def generate_image_quality_histogram(df: pd.DataFrame) -> None:
    """Generate image size / quality histogram."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Image width distribution
    ax1 = axes[0, 0]
    ax1.hist(df["image_width"], bins=50, color="#3498db", alpha=0.7, edgecolor="white")
    ax1.set_xlabel("Width (px)")
    ax1.set_ylabel("Count")
    ax1.set_title("Image Width Distribution")
    ax1.axvline(x=224, color="red", linestyle="--", label="Target (224px)")
    ax1.legend()

    # Image height distribution
    ax2 = axes[0, 1]
    ax2.hist(df["image_height"], bins=50, color="#2ecc71", alpha=0.7, edgecolor="white")
    ax2.set_xlabel("Height (px)")
    ax2.set_ylabel("Count")
    ax2.set_title("Image Height Distribution")
    ax2.axvline(x=224, color="red", linestyle="--", label="Target (224px)")
    ax2.legend()

    # Aspect ratio
    ax3 = axes[1, 0]
    aspect_ratios = df["image_width"] / df["image_height"].replace(0, 1)
    ax3.hist(aspect_ratios, bins=50, color="#e74c3c", alpha=0.7, edgecolor="white")
    ax3.set_xlabel("Aspect Ratio (W/H)")
    ax3.set_ylabel("Count")
    ax3.set_title("Aspect Ratio Distribution")
    ax3.axvline(x=1.0, color="blue", linestyle="--", label="Square (1:1)")
    ax3.legend()

    # File size distribution
    ax4 = axes[1, 1]
    ax4.hist(df["file_size_kb"], bins=50, color="#9b59b6", alpha=0.7, edgecolor="white")
    ax4.set_xlabel("File Size (KB)")
    ax4.set_ylabel("Count")
    ax4.set_title("File Size Distribution")

    plt.tight_layout()
    out_path = DATA_METADATA / "image_quality_histogram.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {out_path}")


def print_summary_table(df: pd.DataFrame) -> None:
    """Print rich summary table."""
    table = Table(title="📊 DermAI — Dataset Inventory Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green", justify="right")

    table.add_row("Total images", f"{len(df):,}")
    table.add_row("Unique labels", str(df["label"].nunique()))
    table.add_row("Datasets", str(df["dataset_source"].nunique()))
    table.add_row(
        "With skin tone labels",
        str(len(df[df["skin_tone_fitzpatrick"].astype(str).str.strip() != ""])),
    )
    table.add_row("Dermoscopy images", str(len(df[df["is_dermoscopy"] == True])))
    table.add_row("Clinical images", str(len(df[df["is_dermoscopy"] == False])))
    table.add_row(
        "Avg image size",
        f"{df['image_width'].mean():.0f} × {df['image_height'].mean():.0f} px",
    )
    table.add_row("Total size", f"{df['file_size_kb'].sum() / 1024:.1f} MB")

    # Imbalance ratio
    class_counts = df["label"].value_counts()
    if len(class_counts) > 1:
        imbalance = class_counts.iloc[0] / class_counts.iloc[-1]
        table.add_row("Imbalance ratio (max/min)", f"{imbalance:.1f}×")

    console.print()
    console.print(table)

    # Per-dataset table
    ds_table = Table(title="📁 Per-Dataset Breakdown")
    ds_table.add_column("Dataset", style="cyan")
    ds_table.add_column("Images", justify="right", style="green")
    ds_table.add_column("Labels", justify="right")
    ds_table.add_column("Dermoscopy", justify="center")

    for ds_name, group in df.groupby("dataset_source"):
        ds_table.add_row(
            ds_name,
            f"{len(group):,}",
            str(group["label"].nunique()),
            "✅" if group["is_dermoscopy"].any() else "❌",
        )

    console.print(ds_table)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Scan all datasets and generate master inventory."""
    console.print("\n[bold cyan]🔍 DermAI Dataset Inspector[/bold cyan]\n")

    all_records = []

    for ScannerClass in SCANNERS:
        scanner = ScannerClass()
        logger.info(f"Scanning: {scanner.name}")
        records = scanner.scan()
        all_records.extend(records)
        logger.info(f"  Found {len(records)} images in {scanner.name}")

    if not all_records:
        console.print(
            "[yellow]No images found. Run 'python scripts/download_datasets.py' first.[/yellow]"
        )
        return

    # Create DataFrame
    df = pd.DataFrame(all_records)

    # Save master inventory
    inventory_path = DATA_METADATA / "master_inventory.csv"
    df.to_csv(inventory_path, index=False)
    logger.info(f"Master inventory saved: {inventory_path} ({len(df):,} records)")

    # Print summary
    print_summary_table(df)

    # Generate charts
    console.print("\n[bold]Generating charts...[/bold]")
    generate_class_distribution_chart(df)
    generate_skin_tone_chart(df)
    generate_image_quality_histogram(df)

    console.print(f"\n[green]✅ Inspection complete. {len(df):,} images inventoried.[/green]\n")


if __name__ == "__main__":
    main()
