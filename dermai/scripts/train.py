"""
DermAI — Main Training Script
Reads config, instantiates model/data/trainer, and runs training.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/best_hparams.yaml
    python scripts/train.py --model hybrid --epochs 50 --batch_size 32
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("dermai.train")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DermAI Training Script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Config
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    # Model
    parser.add_argument("--model", type=str, default="efficientnet_b5",
                        choices=["resnet50", "efficientnet_b5", "vit_base", "swin_base", "hybrid"],
                        help="Model architecture")
    parser.add_argument("--num_classes", type=int, default=24)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--pretrained", action="store_true", default=True)
    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--scheduler", type=str, default="cosine_warmup")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    # Data
    parser.add_argument("--splits_dir", type=str, default="data/splits")
    parser.add_argument("--image_root", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=8)
    # Hardware
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--accumulate", type=int, default=1)
    # Output
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--experiment_name", type=str, default="dermai_run")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )

    # Load config from YAML if provided (overrides CLI defaults)
    config = vars(args)
    if args.config and Path(args.config).exists():
        with open(args.config) as f:
            yaml_config = yaml.safe_load(f)
        if "training" in yaml_config:
            config.update(yaml_config["training"])
        if "loss" in yaml_config:
            config["loss"] = yaml_config["loss"]
        logger.info(f"Loaded config from {args.config}")

    # Seed
    import torch
    torch.manual_seed(config["seed"])

    # === Model ===
    logger.info(f"Creating model: {config['model']}")
    if config["model"] == "hybrid":
        from src.models.hybrid import SkinDiseaseHybridModel
        model = SkinDiseaseHybridModel(
            num_classes=config["num_classes"],
            img_size=config["img_size"],
            pretrained=config.get("pretrained", True),
        )
    else:
        from src.models.baselines import ModelFactory
        model = ModelFactory.create_model(
            model_name=config["model"],
            num_classes=config["num_classes"],
            pretrained=config.get("pretrained", True),
            img_size=config["img_size"],
        )

    # === Data ===
    from src.data.dataset import DermAIDataModule
    dm = DermAIDataModule({
        "splits_dir": config["splits_dir"],
        "image_root": config["image_root"],
        "batch_size": config["batch_size"],
        "num_workers": config["num_workers"],
        "pin_memory": True,
        "prefetch_factor": 2,
        "use_augmented_dataset": True,
    })

    # === Lightning Module ===
    from src.training.trainer import DermAILightningModule
    module = DermAILightningModule(
        model=model,
        config=config,
        num_classes=config["num_classes"],
    )

    # === Trainer ===
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )

    output_dir = Path(config["output_dir"]) / config["experiment_name"]
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(output_dir / "checkpoints"),
            filename="{epoch}-{val/auroc:.4f}",
            monitor="val/auroc",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val/auroc",
            patience=15,
            mode="max",
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    # Try to add fairness callback
    try:
        from src.training.trainer import EarlyStoppingOnFairness
        callbacks.append(EarlyStoppingOnFairness(max_disparity=0.15))
    except Exception:
        pass

    trainer = pl.Trainer(
        max_epochs=config["epochs"],
        accelerator="auto",
        devices=config["gpus"],
        precision=config["precision"],
        accumulate_grad_batches=config["accumulate"],
        callbacks=callbacks,
        gradient_clip_val=1.0,
        deterministic=True,
        default_root_dir=str(output_dir),
    )

    # === Train ===
    logger.info("Starting training...")
    trainer.fit(module, datamodule=dm)

    # === Test ===
    if dm.test_dataset is not None:
        logger.info("Running test evaluation...")
        trainer.test(module, datamodule=dm)

    logger.info(f"Training complete. Outputs: {output_dir}")


if __name__ == "__main__":
    main()
