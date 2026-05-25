"""
DermAI — Hyperparameter Optimization with Optuna
Complete HPO study with TPE sampling, median pruning, and results analysis.

Run:
    python scripts/hparam_search.py --n_trials 50 --n_jobs 2
    python scripts/hparam_search.py --analyze  # analyze a completed study

Search space:
    - model, lr, backbone_lr_mult, batch_size, dropout, focal_gamma,
      lambda_attr, augmentation, weight_decay, img_size, warmup_epochs
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("dermai.hparam_search")

# Lazy imports
try:
    import optuna
    from optuna.trial import Trial
    _OPTUNA_AVAILABLE = True
except ImportError:
    _OPTUNA_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


# ============================================================
# 1. Objective Function
# ============================================================

def objective(trial: "Trial", base_config: dict) -> float:
    """Optuna objective — trains a model and returns val_auc.

    Search space:
        - model architecture
        - learning rate (log-uniform)
        - backbone LR multiplier
        - batch size
        - dropout rate
        - focal loss gamma
        - multi-task attribute weight
        - augmentation level
        - weight decay
        - image size
        - warmup epochs

    Args:
        trial: Optuna Trial object.
        base_config: Base configuration dict.

    Returns:
        val_auc score (maximize).
    """
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import EarlyStopping

    # === Suggest hyperparameters ===
    model_name = trial.suggest_categorical(
        "model", ["efficientnet_b5", "swin_base", "vit_base"]
    )
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    backbone_lr_mult = trial.suggest_float("backbone_lr_multiplier", 0.05, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    dropout = trial.suggest_float("dropout_rate", 0.1, 0.5)
    focal_gamma = trial.suggest_float("focal_gamma", 1.0, 3.0)
    lambda_attr = trial.suggest_float("lambda_attr", 0.1, 0.5)
    aug_level = trial.suggest_categorical(
        "augmentation_level", ["light", "heavy", "extreme"]
    )
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    img_size = trial.suggest_categorical("img_size", [224, 299, 384])
    warmup_epochs = trial.suggest_int("warmup_epochs", 2, 10)

    # === Build config ===
    config = {
        "model": model_name,
        "lr": lr,
        "backbone_lr_multiplier": backbone_lr_mult,
        "weight_decay": weight_decay,
        "optimizer": "adamw",
        "scheduler": "cosine_warmup",
        "warmup_epochs": warmup_epochs,
        "min_lr": 1e-7,
        "num_epochs": 15,
        "max_grad_norm": 1.0,
        "loss": {
            "num_classes": base_config.get("num_classes", 24),
            "focal_gamma": focal_gamma,
            "label_smoothing": 0.1,
            "lambda_attr": lambda_attr,
        },
    }

    # === Create model ===
    from src.models.baselines import ModelFactory
    model = ModelFactory.create_model(
        model_name=model_name,
        num_classes=config["loss"]["num_classes"],
        pretrained=True,
        img_size=img_size,
    )

    # === Create data module ===
    from src.data.dataset import DermAIDataModule
    data_config = {
        "splits_dir": base_config.get("splits_dir", "data/splits"),
        "image_root": base_config.get("image_root", ""),
        "batch_size": batch_size,
        "num_workers": base_config.get("num_workers", 4),
        "pin_memory": True,
        "prefetch_factor": 2,
        "use_augmented_dataset": True,
    }
    dm = DermAIDataModule(data_config)
    dm.setup("fit")

    if dm.train_dataset is None or dm.val_dataset is None:
        logger.error("Dataset not found. Skipping trial.")
        raise optuna.TrialPruned()

    # === Create Lightning module ===
    from src.training.trainer import DermAILightningModule
    module = DermAILightningModule(
        model=model,
        config=config,
        num_classes=config["loss"]["num_classes"],
    )

    # === Pruning callback ===
    class OptunaPruningCallback(pl.Callback):
        def __init__(self, trial, monitor="val/auroc"):
            self.trial = trial
            self.monitor = monitor

        def on_validation_epoch_end(self, trainer, pl_module):
            val = trainer.callback_metrics.get(self.monitor)
            if val is not None:
                self.trial.report(float(val), step=trainer.current_epoch)
                if self.trial.should_prune():
                    raise optuna.TrialPruned()

    # === Train ===
    trainer = pl.Trainer(
        max_epochs=15,
        accelerator="auto",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        callbacks=[
            EarlyStopping(
                monitor="val/auroc",
                patience=10,
                mode="max",
            ),
            OptunaPruningCallback(trial),
        ],
        enable_checkpointing=False,
        enable_progress_bar=False,
        logger=False,
        gradient_clip_val=1.0,
    )

    try:
        trainer.fit(module, datamodule=dm)
    except optuna.TrialPruned:
        raise
    except Exception as e:
        logger.error(f"Trial {trial.number} failed: {e}")
        raise optuna.TrialPruned()

    # === Return metric ===
    val_auroc = trainer.callback_metrics.get("val/auroc")
    if val_auroc is None:
        raise optuna.TrialPruned()

    return float(val_auroc)


# ============================================================
# 2. Study Runner
# ============================================================

def run_study(
    n_trials: int = 50,
    n_jobs: int = 1,
    storage: str = "sqlite:///optuna.db",
    study_name: str = "dermai_hpo",
    base_config: Optional[dict] = None,
) -> "optuna.Study":
    """Run Optuna hyperparameter search.

    Args:
        n_trials: Number of trials.
        n_jobs: Number of parallel workers.
        storage: Optuna storage URL (SQLite for persistence).
        study_name: Study name for resumability.
        base_config: Base configuration dict.

    Returns:
        Completed Optuna study.
    """
    if not _OPTUNA_AVAILABLE:
        raise ImportError("Install optuna: pip install optuna optuna-dashboard")

    base_config = base_config or {}

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=3,
            interval_steps=1,
        ),
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, base_config),
        n_trials=n_trials,
        n_jobs=n_jobs,
        show_progress_bar=True,
    )

    return study


# ============================================================
# 3. Results Analysis
# ============================================================

def analyze_study(
    storage: str = "sqlite:///optuna.db",
    study_name: str = "dermai_hpo",
    export_best: bool = True,
) -> None:
    """Analyze completed HPO study.

    Prints top-10 trials, parameter importance, and exports best config.
    """
    if not _OPTUNA_AVAILABLE:
        raise ImportError("Install optuna")

    study = optuna.load_study(study_name=study_name, storage=storage)

    print("=" * 70)
    print(f"Study: {study_name}")
    print(f"Total trials: {len(study.trials)}")
    print(f"Completed: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
    print(f"Pruned: {len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])}")
    print("=" * 70)

    # Top-10 trials
    print("\nTop-10 Trials:")
    print("-" * 70)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    top_trials = sorted(completed, key=lambda t: t.value or 0, reverse=True)[:10]

    for i, trial in enumerate(top_trials):
        print(f"\n  #{i+1} | Trial {trial.number} | val_auroc = {trial.value:.4f}")
        for key, val in trial.params.items():
            print(f"    {key}: {val}")

    # Best trial
    print("\n" + "=" * 70)
    print(f"BEST TRIAL: #{study.best_trial.number}")
    print(f"  val_auroc: {study.best_value:.4f}")
    for key, val in study.best_params.items():
        print(f"  {key}: {val}")

    # Parameter importance
    try:
        importance = optuna.importance.get_param_importances(study)
        print("\nParameter Importance:")
        print("-" * 40)
        for param, imp in importance.items():
            bar = "█" * int(imp * 30)
            print(f"  {param:<25} {imp:.3f} {bar}")
    except Exception as e:
        logger.warning(f"Could not compute importance: {e}")

    # Export best config
    if export_best:
        best_config = {
            "training": {
                "model": study.best_params.get("model", "efficientnet_b5"),
                "learning_rate": study.best_params.get("learning_rate", 1e-4),
                "backbone_lr_multiplier": study.best_params.get("backbone_lr_multiplier", 0.1),
                "batch_size": study.best_params.get("batch_size", 32),
                "dropout_rate": study.best_params.get("dropout_rate", 0.3),
                "weight_decay": study.best_params.get("weight_decay", 1e-4),
                "img_size": study.best_params.get("img_size", 224),
                "warmup_epochs": study.best_params.get("warmup_epochs", 5),
                "augmentation_level": study.best_params.get("augmentation_level", "heavy"),
            },
            "loss": {
                "focal_gamma": study.best_params.get("focal_gamma", 2.0),
                "lambda_attr": study.best_params.get("lambda_attr", 0.3),
            },
            "best_val_auroc": study.best_value,
            "trial_number": study.best_trial.number,
        }

        config_path = PROJECT_ROOT / "configs" / "best_hparams.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            yaml.dump(best_config, f, default_flow_style=False, sort_keys=False)

        print(f"\nBest config exported to: {config_path}")

    # Plot (if plotly available)
    try:
        import plotly

        fig1 = optuna.visualization.plot_optimization_history(study)
        fig1.write_html(str(PROJECT_ROOT / "outputs" / "hpo_history.html"))

        fig2 = optuna.visualization.plot_param_importances(study)
        fig2.write_html(str(PROJECT_ROOT / "outputs" / "hpo_importance.html"))

        fig3 = optuna.visualization.plot_parallel_coordinate(study)
        fig3.write_html(str(PROJECT_ROOT / "outputs" / "hpo_parallel.html"))

        print("Plots saved to outputs/")
    except ImportError:
        logger.info("Install plotly for visualization: pip install plotly")
    except Exception as e:
        logger.warning(f"Plotting failed: {e}")

    print("=" * 70)


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="DermAI Hyperparameter Optimization",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n_trials", type=int, default=50, help="Number of trials")
    parser.add_argument("--n_jobs", type=int, default=1, help="Parallel workers")
    parser.add_argument("--study_name", type=str, default="dermai_hpo", help="Study name")
    parser.add_argument("--storage", type=str, default="sqlite:///optuna.db", help="Optuna storage")
    parser.add_argument("--analyze", action="store_true", help="Analyze existing study")
    parser.add_argument("--splits_dir", type=str, default="data/splits", help="Path to data splits")
    parser.add_argument("--image_root", type=str, default="", help="Image root directory")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--num_classes", type=int, default=24, help="Number of disease classes")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(message)s")

    if args.analyze:
        analyze_study(storage=args.storage, study_name=args.study_name)
        return

    base_config = {
        "splits_dir": args.splits_dir,
        "image_root": args.image_root,
        "num_workers": args.num_workers,
        "num_classes": args.num_classes,
    }

    print(f"Starting HPO: {args.n_trials} trials, {args.n_jobs} jobs")
    print(f"Storage: {args.storage}")

    study = run_study(
        n_trials=args.n_trials,
        n_jobs=args.n_jobs,
        storage=args.storage,
        study_name=args.study_name,
        base_config=base_config,
    )

    analyze_study(storage=args.storage, study_name=args.study_name)


if __name__ == "__main__":
    main()
