# Makefile for The Quantization Tax project

.PHONY: help install install-uv install-dev test clean data run-baseline run-full analyze

help:
	@echo "Available commands:"
	@echo "  make install      - Install dependencies (pip)"
	@echo "  make install-uv   - Install dependencies (uv, faster)"
	@echo "  make install-dev  - Install with dev dependencies (uv)"
	@echo "  make test         - Run quick environment test"
	@echo "  make data         - Generate synthetic data"
	@echo "  make run-baseline - Run baseline experiment"
	@echo "  make run-full     - Run full experiment"
	@echo "  make analyze      - Run hidden states analysis"
	@echo "  make clean        - Clean generated files"

install:
	pip install -r requirements.txt

install-uv:
	@echo "Installing dependencies with uv (much faster)..."
	@command -v uv >/dev/null 2>&1 || { echo "uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
	uv venv --allow-existing
	uv pip install -e .

install-dev:
	@echo "Installing dependencies with dev extras using uv..."
	@command -v uv >/dev/null 2>&1 || { echo "uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
	uv venv --allow-existing
	uv pip install -e ".[dev]"

test:
	python scripts/quick_test.py

data:
	python experiments/generate_data.py \
		--data_type stack \
		--depth_range 2,4,6,8,10,15,20,25 \
		--samples_per_depth 100 \
		--output data/synthetic/stack_baseline.jsonl

run-baseline:
	python experiments/run_depth_probing.py --config configs/baseline.yaml

run-full:
	python experiments/run_depth_probing.py --config configs/full_experiment.yaml

analyze:
	python experiments/analyze_hidden_states.py \
		--config configs/full_experiment.yaml \
		--num_samples 20

clean:
	rm -rf data/synthetic/*.jsonl
	rm -rf outputs/results/*
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

