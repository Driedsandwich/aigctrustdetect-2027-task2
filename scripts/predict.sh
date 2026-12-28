#!/usr/bin/env bash
# Label data/2_test.json one passage at a time, then compare with the submitted file.
# Usage: scripts/predict.sh [MODEL_DIRECTORY]   (default: runs/final/model)
set -euo pipefail
python -m detector.predict --input data/2_test.json --model "${1:-runs/final/model}" --out runs/test --device cuda
python -m detector.compare submission/prediction.json runs/test/prediction.json
