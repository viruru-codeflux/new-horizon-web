# 🔬 DermAI — Skin Disease Classification System

> Production-grade AI system for classifying **24+ skin diseases** from clinical and dermoscopic images, with fairness-aware evaluation across Fitzpatrick skin types I–VI.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    DermAI System                         │
├──────────┬──────────┬──────────┬────────────────────────┤
│  Data    │  Models  │ Training │    Serving             │
│  Layer   │  Layer   │  Layer   │    Layer               │
├──────────┼──────────┼──────────┼────────────────────────┤
│ 5 Data   │ EffNet   │ PyTorch  │ FastAPI REST           │
│ Sources  │ ViT      │ Lightning│ React Frontend         │
│ 24+      │ Ensemble │ Hydra    │ React Native Mobile    │
│ Classes  │ GradCAM  │ W&B     │ Docker Deploy          │
└──────────┴──────────┴──────────┴────────────────────────┘
```

## 📋 Disease Classes (24)

**Tier 1 — Critical/Common:**
Melanoma · Basal Cell Carcinoma · Squamous Cell Carcinoma · Actinic Keratosis · Melanocytic Nevi · Psoriasis · Eczema · Dermatofibroma · Vascular Lesion · Benign Keratosis

**Tier 2 — Extended:**
Acne · Rosacea · Vitiligo · Fungal Infection · Bacterial Infection · Viral Infection · Urticaria · Contact Dermatitis · Alopecia Areata · Lupus Cutaneous · Lichen Planus · Scabies · Seborrheic Dermatitis · Normal/Healthy

## 📁 Project Structure

```
dermai/
├── configs/              # Hydra YAML config files
│   ├── base_config.yaml  # Master config
│   ├── model/            # Model-specific configs
│   └── data/             # Data pipeline configs
├── data/
│   ├── raw/              # Downloaded datasets (gitignored)
│   ├── processed/        # Cleaned, standardized images
│   ├── splits/           # train/val/test CSV splits
│   └── metadata/         # Per-image metadata CSVs
├── src/
│   ├── data/             # Dataset classes, loaders, augmentation
│   ├── models/           # Model architectures (EffNet, ViT)
│   ├── training/         # Training loops, losses, schedulers
│   ├── evaluation/       # Metrics, fairness audits, calibration
│   ├── preprocessing/    # Image preprocessing pipeline
│   ├── explainability/   # Grad-CAM, attention maps
│   ├── uncertainty/      # MC Dropout, conformal prediction
│   └── utils/            # Helpers, logging, visualization
├── notebooks/            # EDA and experiment notebooks
├── tests/                # Unit tests for all modules
├── api/                  # FastAPI backend
├── frontend/             # React web app
├── mobile/               # React Native mobile app
├── mlops/                # MLflow, DVC, monitoring configs
├── scripts/              # CLI scripts (download, train, evaluate)
├── docker/               # Dockerfiles for all services
└── docs/                 # Architecture diagrams, API docs
```

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/dermai/dermai.git
cd dermai

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
make install-dev
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your API keys (WANDB, Kaggle, ISIC)
```

### 3. Download & Prepare Data

```bash
make download    # Download all 5 datasets
make inspect     # Generate master inventory
make splits      # Create stratified train/val/test splits
```

### 4. Train

```bash
# Default training (EfficientNet-B4)
make train

# Train with ViT
make train-vit

# Override config via CLI (Hydra)
python -m src.training.train \
    --config-path=../configs \
    --config-name=base_config \
    training.lr=0.0003 \
    training.batch_size=64 \
    model.backbone=efficientnet_b4
```

### 5. Evaluate

```bash
make evaluate        # Full evaluation on test set
make fairness-audit  # Fairness analysis across skin tones
```

### 6. Serve

```bash
make api  # Start FastAPI server at localhost:8000
```

## 📊 Datasets

| Dataset | Images | Classes | Skin Tone Labels | Type |
|---------|--------|---------|-----------------|------|
| ISIC 2019 | ~25,000 | 9 | No | Dermoscopy |
| HAM10000 | 10,015 | 7 | No | Dermoscopy |
| Fitzpatrick17K | 16,577 | 114 | Yes (I–VI) | Clinical |
| PAD-UFES-20 | 2,298 | 6 | Yes (partial) | Clinical |
| DermNet NZ | ~23,000 | 600+ | No | Clinical |

## ⚙️ Configuration

All hyperparameters are managed via Hydra YAML configs with CLI overrides:

```yaml
# configs/base_config.yaml
model:
  backbone: efficientnet_b4
  num_classes: 24
  pretrained: true

training:
  lr: 0.0001
  batch_size: 32
  max_epochs: 100
  img_size: 224
```

## 🧪 Testing

```bash
make test           # Run all tests
make test-cov       # Run with coverage report
pytest tests/ -k "test_label_mapping"  # Run specific tests
```

## 🐳 Docker

```bash
make docker-build   # Build training + API images
docker-compose up   # Start all services
```

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.

## ⚠️ Disclaimer

DermAI is a **research tool** and is NOT a substitute for professional medical diagnosis. Always consult a qualified dermatologist for skin concerns. This system is designed to assist — not replace — clinical decision-making.
