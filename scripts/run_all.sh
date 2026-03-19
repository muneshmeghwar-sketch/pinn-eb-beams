#!/usr/bin/env bash
# run_all.sh
# End-to-end pipeline: validate → test → convert notebooks → run
# Usage:  bash scripts/run_all.sh

set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=================================================="
echo "  PINN Euler-Bernoulli Eigenvalue Solver Pipeline"
echo "=================================================="

echo ""
echo "Step 1: Validate FEM references"
python scripts/validate_fem.py

echo ""
echo "Step 2: Run unit tests"
python tests/test_components.py

echo ""
echo "Step 3: Execute notebooks (requires GPU)"
echo "  Running notebook_01_baseline ..."
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=36000 \
    notebooks/notebook_01_baseline.ipynb

echo "  Running notebook_02_ablation ..."
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=36000 \
    notebooks/notebook_02_ablation.ipynb

echo "  Running notebook_03_comparison ..."
jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=3600 \
    notebooks/notebook_03_comparison.ipynb

echo ""
echo "Pipeline complete. Results in results/ and figures/"
