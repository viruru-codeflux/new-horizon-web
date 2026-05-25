# ============================================================
# DermAI — Makefile
# Usage: make <target>
# ============================================================

.PHONY: install install-dev train evaluate api test lint format clean docker-build docker-run download inspect splits help

PYTHON := python
PIP := pip
HYDRA := $(PYTHON) -m src.training.train

# --- Default target ---
help:  ## Show this help message
	@echo "DermAI — Available commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ===================
# Setup
# ===================

install:  ## Install production dependencies
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

install-dev:  ## Install all dependencies including dev tools
	$(PIP) install -r requirements.txt
	$(PIP) install -e ".[dev,notebook]"
	pre-commit install

# ===================
# Data Pipeline
# ===================

download:  ## Download all datasets
	$(PYTHON) scripts/download_datasets.py

inspect:  ## Inspect downloaded datasets and generate inventory
	$(PYTHON) scripts/inspect_datasets.py

splits:  ## Create stratified train/val/test splits
	$(PYTHON) scripts/create_unified_splits.py

data-pipeline: download inspect splits  ## Run full data pipeline

# ===================
# Training
# ===================

train:  ## Train model with default config
	$(HYDRA) --config-path=../configs --config-name=base_config

train-efficientnet:  ## Train EfficientNet-B4
	$(HYDRA) --config-path=../configs --config-name=base_config model=efficientnet

train-vit:  ## Train Vision Transformer
	$(HYDRA) --config-path=../configs --config-name=base_config model=vit

train-sweep:  ## Run Optuna hyperparameter sweep
	$(PYTHON) scripts/run_sweep.py

# ===================
# Evaluation
# ===================

evaluate:  ## Evaluate model on test set
	$(PYTHON) -m src.evaluation.evaluate \
		--checkpoint checkpoints/best_model.ckpt \
		--data-dir data/splits/test.csv \
		--output-dir reports/evaluation

fairness-audit:  ## Run fairness audit across skin tones
	$(PYTHON) -m src.evaluation.fairness_audit \
		--checkpoint checkpoints/best_model.ckpt \
		--output-dir reports/fairness

# ===================
# API
# ===================

api:  ## Start FastAPI server
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

api-prod:  ## Start production API server
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4

# ===================
# Code Quality
# ===================

lint:  ## Run linter (ruff)
	ruff check src/ scripts/ tests/ api/
	mypy src/

format:  ## Format code (black + ruff)
	black src/ scripts/ tests/ api/
	ruff check --fix src/ scripts/ tests/ api/

test:  ## Run test suite
	pytest tests/ -v --tb=short

test-cov:  ## Run tests with coverage report
	pytest tests/ -v --cov=src --cov-report=html:reports/coverage --cov-report=term-missing

# ===================
# Docker
# ===================

docker-build:  ## Build Docker images
	docker build -f docker/Dockerfile.train -t dermai-train .
	docker build -f docker/Dockerfile.api -t dermai-api .

docker-run-api:  ## Run API in Docker container
	docker run -p 8000:8000 --gpus all dermai-api

docker-run-train:  ## Run training in Docker container
	docker run --gpus all -v $(PWD)/data:/app/data -v $(PWD)/checkpoints:/app/checkpoints dermai-train

# ===================
# Docker
# ===================

docker-build: ## Build docker images
	docker-compose build

docker-up: ## Start docker containers in background
	docker-compose up -d

docker-down: ## Stop and remove docker containers
	docker-compose down

docker-logs: ## View live docker logs
	docker-compose logs -f

docker-api-shell: ## Access backend container shell
	docker-compose exec api bash

docker-rebuild-api: ## Rebuild and restart only the backend service
	docker-compose up -d --build api

clean-data:  ## Remove processed data (keeps raw)
	rm -rf data/processed/*
	rm -rf data/splits/*
	rm -rf data/metadata/*
