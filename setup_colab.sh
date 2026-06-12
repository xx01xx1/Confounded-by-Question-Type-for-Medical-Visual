#!/bin/bash
# Run inside a Colab/Kaggle notebook cell (prefix with !), THEN restart the session.
pip -q install -U transformers==5.11.0 accelerate qwen-vl-utils datasets
pip -q install "pillow<12"
echo "Done. Now RESTART the runtime/session before running src/run_experiments.py"
