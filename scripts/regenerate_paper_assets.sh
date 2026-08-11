#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

"$PYTHON" experiments/build_paper_tables.py
"$PYTHON" experiments/build_paper_figures.py
"$PYTHON" experiments/verify_paper_figures.py

echo "Regenerated verifier-backed tables and figures."
