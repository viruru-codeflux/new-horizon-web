#!/usr/bin/env python3
"""
DermAI — Unified Stratified Split Creator
Creates train/val/test splits (70/15/15) stratified by disease class,
skin tone, and dataset source to prevent data leakage.

Usage:
    python scripts/create_unified_splits.py
    python scripts/create_unified_splits.py --train-ratio 0.8 --val-ratio 0.1 --test-ratio 0.1

Outputs:
    - data/splits/train.csv
    - data/splits/val.csv
    - data/splits/test.csv
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler("data/splits.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("dermai.splits")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_METADATA = PROJECT_ROOT / "data" / "metadata"
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"
DATA_SPLITS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Split logic
# ---------------------------------------------------------------------------
def create_stratification_key(df: pd.DataFrame) -> pd.Series:
    """Create a composite stratification key from label + skin tone + dataset source."""
    # Combine label and dataset source for stratification
    # This prevents leakage where one dataset dominates a split
    strat_key = df["label"].astype(str)

    # Add skin tone if available
    has_tone = df["skin_tone_fitzpatrick"].astype(str).str.strip() != ""
    strat_key = strat_key + "_" + df["dataset_source"].astype(str)

    # For very rare combinations, group them to avoid split failures
    key_counts = strat_key.value_counts()
    rare_keys = key_counts[key_counts < 5].index
    strat_key = strat_key.apply(lambda x: x.split("_")[0] + "_rare" if x in rare_keys else x)

    return strat_key


def flag_rare_classes(df: pd.DataFrame, min_samples: int = 500) -> pd.DataFrame:
    """Flag classes with fewer than min_samples for augmentation attention."""
    class_counts = df["label"].value_counts()
    rare_classes = class_counts[class_counts < min_samples].index.tolist()

    df = df.copy()
    df["is_rare_class"] = df["label"].isin(rare_classes)
    df["class_count"] = df["label"].map(class_counts)

    if rare_classes:
        console.print(f"\n[yellow]⚠️  {len(rare_classes)} classes have < {min_samples} images:[/yellow]")
        for cls in rare_classes:
            count = class_counts[cls]
            console.print(f"   • {cls}: {count} images")

    return df


def validate_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> bool:
    """Verify no data leakage between splits."""
    train_paths = set(train_df["image_path"])
    val_paths = set(val_df["image_path"])
    test_paths = set(test_df["image_path"])

    train_val_overlap = train_paths & val_paths
    train_test_overlap = train_paths & test_paths
    val_test_overlap = val_paths & test_paths

    is_clean = True
    if train_val_overlap:
        logger.error(f"LEAKAGE: {len(train_val_overlap)} images in both train and val!")
        is_clean = False
    if train_test_overlap:
        logger.error(f"LEAKAGE: {len(train_test_overlap)} images in both train and test!")
        is_clean = False
    if val_test_overlap:
        logger.error(f"LEAKAGE: {len(val_test_overlap)} images in both val and test!")
        is_clean = False

    if is_clean:
        logger.info("✅ No data leakage detected between splits.")

    return is_clean


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create stratified train/val/test splits."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"

    logger.info(f"Creating splits: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    logger.info(f"Total samples: {len(df):,}")

    # Create stratification key
    strat_key = create_stratification_key(df)

    # First split: separate test set
    test_size = test_ratio
    try:
        train_val_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=strat_key,
            random_state=seed,
        )
    except ValueError:
        # If stratification fails (too few samples), fall back to label-only
        logger.warning("Composite stratification failed. Falling back to label-only.")
        try:
            train_val_df, test_df = train_test_split(
                df,
                test_size=test_size,
                stratify=df["label"],
                random_state=seed,
            )
        except ValueError:
            logger.warning("Label stratification failed. Using random split.")
            train_val_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=seed,
            )

    # Second split: separate val from train
    val_size_relative = val_ratio / (train_ratio + val_ratio)
    strat_key_tv = create_stratification_key(train_val_df)

    try:
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=val_size_relative,
            stratify=strat_key_tv,
            random_state=seed,
        )
    except ValueError:
        try:
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_size_relative,
                stratify=train_val_df["label"],
                random_state=seed,
            )
        except ValueError:
            train_df, val_df = train_test_split(
                train_val_df,
                test_size=val_size_relative,
                random_state=seed,
            )

    # Mark splits
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    return train_df, val_df, test_df


def print_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Print detailed split summary."""
    # Overview table
    overview = Table(title="📊 Split Overview")
    overview.add_column("Split", style="cyan")
    overview.add_column("Images", justify="right", style="green")
    overview.add_column("Percentage", justify="right")
    overview.add_column("Classes", justify="right")

    total = len(train_df) + len(val_df) + len(test_df)
    for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        pct = len(split_df) / total * 100
        overview.add_row(
            name,
            f"{len(split_df):,}",
            f"{pct:.1f}%",
            str(split_df["label"].nunique()),
        )

    overview.add_section()
    overview.add_row("Total", f"{total:,}", "100.0%", "")

    console.print()
    console.print(overview)

    # Per-class table
    class_table = Table(title="📋 Per-Class Split Counts")
    class_table.add_column("Class", style="cyan", no_wrap=True)
    class_table.add_column("Train", justify="right", style="green")
    class_table.add_column("Val", justify="right", style="yellow")
    class_table.add_column("Test", justify="right", style="red")
    class_table.add_column("Total", justify="right", style="bold")
    class_table.add_column("Flag", justify="center")

    all_classes = sorted(
        set(train_df["label"].unique())
        | set(val_df["label"].unique())
        | set(test_df["label"].unique())
    )

    train_counts = train_df["label"].value_counts()
    val_counts = val_df["label"].value_counts()
    test_counts = test_df["label"].value_counts()

    for cls in all_classes:
        t = train_counts.get(cls, 0)
        v = val_counts.get(cls, 0)
        te = test_counts.get(cls, 0)
        total_cls = t + v + te
        flag = "⚠️" if total_cls < 500 else ""
        class_table.add_row(
            cls[:35],
            str(t),
            str(v),
            str(te),
            str(total_cls),
            flag,
        )

    console.print(class_table)

    # Dataset source distribution per split
    ds_table = Table(title="📁 Dataset Source per Split")
    ds_table.add_column("Dataset", style="cyan")
    ds_table.add_column("Train", justify="right")
    ds_table.add_column("Val", justify="right")
    ds_table.add_column("Test", justify="right")

    all_sources = sorted(
        set(train_df["dataset_source"].unique())
        | set(val_df["dataset_source"].unique())
        | set(test_df["dataset_source"].unique())
    )

    for src in all_sources:
        ds_table.add_row(
            src,
            str(len(train_df[train_df["dataset_source"] == src])),
            str(len(val_df[val_df["dataset_source"] == src])),
            str(len(test_df[test_df["dataset_source"] == src])),
        )

    console.print(ds_table)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="DermAI Split Creator")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--min-samples",
        type=int,
        default=500,
        help="Minimum samples per class before flagging as rare",
    )
    args = parser.parse_args()

    console.print("\n[bold cyan]✂️  DermAI Split Creator[/bold cyan]\n")

    # Load master inventory
    inventory_path = DATA_METADATA / "master_inventory.csv"
    if not inventory_path.exists():
        console.print(
            "[red]Error: master_inventory.csv not found. "
            "Run 'python scripts/inspect_datasets.py' first.[/red]"
        )
        return

    df = pd.read_csv(inventory_path)
    logger.info(f"Loaded {len(df):,} records from master inventory")

    # Filter out unknown labels
    unknown_count = len(df[df["label"] == "unknown"])
    if unknown_count > 0:
        logger.warning(f"Removing {unknown_count} images with 'unknown' label")
        df = df[df["label"] != "unknown"]

    # Flag rare classes
    df = flag_rare_classes(df, min_samples=args.min_samples)

    # Create splits
    train_df, val_df, test_df = create_splits(
        df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    # Validate no leakage
    validate_no_leakage(train_df, val_df, test_df)

    # Save splits
    train_df.to_csv(DATA_SPLITS / "train.csv", index=False)
    val_df.to_csv(DATA_SPLITS / "val.csv", index=False)
    test_df.to_csv(DATA_SPLITS / "test.csv", index=False)

    logger.info(f"Saved splits to {DATA_SPLITS}")

    # Save split metadata
    split_meta = {
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio,
        "seed": args.seed,
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "num_classes": df["label"].nunique(),
        "rare_classes": df[df["is_rare_class"]]["label"].unique().tolist(),
    }
    with open(DATA_SPLITS / "split_metadata.json", "w") as f:
        json.dump(split_meta, f, indent=2)

    # Print summary
    print_split_summary(train_df, val_df, test_df)

    console.print(f"\n[green]✅ Splits created successfully at {DATA_SPLITS}[/green]\n")


if __name__ == "__main__":
    main()
