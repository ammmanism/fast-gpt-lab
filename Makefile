# --- Makefile for fast-gpt-lab ---

.PHONY: setup train bench profile check typecheck test serve tui clean

# Virtual Environment & Dependencies
setup:
	@echo "🚀 Setting up environment with uv..."
	uv venv
	uv sync

# Training Entrypoint (config-driven: configs/gpt2_small.yaml)
train:
	@echo "🔥 Starting training..."
	uv run python -m src.vanilla.train --config configs/gpt2_small.yaml

# Performance Benchmarking (prints a throughput table)
bench:
	@echo "⚡ Running speed benchmarks..."
	uv run python benchmarks/run_bench.py --steps 20

# Parity + training-step timing (writes benchmarks/data/minimal_repro.csv)
profile:
	@echo "📊 Parity + training-step timing..."
	uv run python fast_gpt_minimal.py

# Quality Checks (this is the CI lint gate; mypy is NOT enforced, see typecheck)
check:
	@echo "🔍 Linting..."
	uv run ruff check .

# Type checking (informational: currently failing, not CI-enforced)
typecheck:
	uv run mypy src

# Tests
test:
	@echo "🧪 Running scientific validation..."
	uv run pytest eval/

# Inference Gateway (FastAPI + SSE)
serve:
	@echo "🚪 Serving FastAPI gateway at http://localhost:8000 ..."
	uv run uvicorn deploy.api:app --host 0.0.0.0 --port 8000

# Terminal chat client (streams from the gateway)
tui:
	uv run python deploy/tui.py

# Cleanup
clean:
	@echo "🧹 Cleaning up artifacts..."
	rm -rf `find . -name __pycache__`
	rm -rf .ruff_cache
	rm -rf .pytest_cache
	rm -rf .mypy_cache
