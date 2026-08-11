#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[1/6] unit tests"
"$PYTHON" -m pytest -q

echo "[2/6] physical type constraints"
"$PYTHON" experiments/verify_physical_type_constraints.py > /tmp/unitrepair3d_physical_types.json

echo "[3/6] declarative contract specs"
"$PYTHON" experiments/verify_contract_specs.py > /tmp/unitrepair3d_contract_specs.json

echo "[4/6] annotation burden"
"$PYTHON" experiments/audit_annotation_burden.py > /tmp/unitrepair3d_annotation_burden.json

echo "[5/6] strict headline claims"
"$PYTHON" experiments/verify_headline_claims.py --require-compiled-84 > /tmp/unitrepair3d_headline.json

echo "[6/6] paper figure integrity"
"$PYTHON" experiments/verify_paper_figures.py > /tmp/unitrepair3d_figures.json

"$PYTHON" - <<'PY'
import json
from pathlib import Path
root = Path('.')
headline = json.loads((root / 'results/headline_claim_verifier.json').read_text())
figures = json.loads((root / 'results/paper_figure_verification.json').read_text())
physical = json.loads((root / 'results/physical_type_constraint_summary.json').read_text())
contracts = json.loads((root / 'results/contract_spec_summary.json').read_text())
print(f"headline claims: {headline['passed']} / {headline['total']}")
print(f"paper figure verification: {figures['passed']} / {figures['total']}")
print(f"physical type constraints: {'PASS' if physical['all_pass'] else 'FAIL'}")
print(f"contract specs: {'PASS' if contracts['all_pass'] else 'FAIL'}")
if not (
    headline['status'] == 'PASS'
    and headline['passed'] == headline['total'] == 41
    and figures['all_pass'] and figures['passed'] == figures['total'] == 6
    and physical['all_pass']
    and contracts['all_pass']
):
    raise SystemExit(1)
PY

echo "UnitRepair3D release verification: PASS"
