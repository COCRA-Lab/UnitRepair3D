#!/usr/bin/env python3
"""Development replay for whole-model learned-boundary candidate ranking.

This script consumes a previously collected *full* untyped runtime scan.  It
uses only each module's per-channel empirical exponent histogram and input shape;
it does not read semantic contracts, expected module paths, channel ids, repair
groups, or physical exponents.

The score favors a strong dominant local orbit with one/few dissenting channels.
Crucially, it does NOT require the dissenting channels' fitted exponent to be
reliable.  This is candidate ranking only, not semantic type inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _counts(row: dict) -> dict[int, int]:
    return {int(k): int(v) for k, v in row.get("best_fit_exponent_counts", {}).items()}


def sparse_disagreement_score(row: dict) -> tuple[float, dict]:
    counts = _counts(row)
    n = sum(counts.values())
    if n < 2:
        return 0.0, {"channels": n, "minority_channels": 0}
    dominant_k, dominant_n = max(counts.items(), key=lambda kv: (kv[1], -abs(kv[0])))
    minority = n - dominant_n
    if minority == 0:
        return 0.0, {
            "channels": n,
            "dominant_exponent": dominant_k,
            "dominant_channels": dominant_n,
            "minority_channels": 0,
            "dominant_fraction": 1.0,
            "mean_exponent_disagreement": 0.0,
        }
    dominant_fraction = dominant_n / n
    sparse_factor = min(1.0, 4.0 / minority)
    mean_disagreement = (
        sum(v * abs(k - dominant_k) for k, v in counts.items() if k != dominant_k)
        / minority
    )
    score = (
        math.log1p(n)
        * dominant_fraction
        * sparse_factor
        * math.log1p(mean_disagreement)
    )
    return score, {
        "channels": n,
        "dominant_exponent": dominant_k,
        "dominant_channels": dominant_n,
        "minority_channels": minority,
        "dominant_fraction": dominant_fraction,
        "mean_exponent_disagreement": mean_disagreement,
        "sparse_factor": sparse_factor,
    }


def dedup_signature(row: dict) -> tuple:
    # Parent/first-child wrappers may observe the exact same input.  Keep only
    # the earliest execution-order representative of an identical shape and
    # exponent histogram.  This is intentionally source-name agnostic.
    return (
        tuple(int(x) for x in row.get("shape", [])),
        tuple(sorted(_counts(row).items())),
    )


def rank_rows(rows: list[dict]) -> list[dict]:
    scored = []
    for row in rows:
        score, diagnostics = sparse_disagreement_score(row)
        scored.append({
            "execution_index": int(row["execution_index"]),
            "module_path": row["module_path"],
            "input_port": row.get("input_port"),
            "shape": row.get("shape"),
            "best_fit_exponent_counts": row.get("best_fit_exponent_counts", {}),
            "reliable_exponent_counts": row.get("reliable_exponent_counts", {}),
            "boundary_histogram_score": score,
            "score_diagnostics": diagnostics,
        })
    scored.sort(key=lambda r: (-r["boundary_histogram_score"], r["execution_index"]))
    deduped = []
    seen = set()
    original_by_key = {
        (int(r["execution_index"]), r["module_path"]): r for r in rows
    }
    for row in scored:
        source = original_by_key[(row["execution_index"], row["module_path"])]
        sig = dedup_signature(source)
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(row)
    return deduped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scan_path = Path(args.scan)
    scan = json.loads(scan_path.read_text())
    rows = scan.get("ranked_candidates", [])
    captured = int(scan.get("metadata", {}).get("captured_modules", len(rows)))
    if len(rows) != captured:
        raise RuntimeError(
            f"development replay requires a full scan, stored={len(rows)} captured={captured}"
        )
    ranked = rank_rows(rows)
    payload = {
        "metadata": {
            "role": "retrospective development replay; not prospective evidence",
            "algorithm": "experiments/replay_boundary_histogram_ranking.py",
            "algorithm_sha256": sha256(Path(__file__)),
            "source_scan": str(scan_path),
            "source_scan_sha256": sha256(scan_path),
            "source_scan_role": scan.get("metadata", {}).get("selection_role"),
            "captured_modules": captured,
            "stored_modules": len(rows),
            "reads_semantic_contracts": False,
            "reads_expected_module": False,
            "reads_expected_channel": False,
            "reads_expected_exponent": False,
            "score_requires_reliable_exponent": False,
            "score_uses_module_name": False,
            "claim_boundary": "development-only module candidate ranking from an existing full runtime scan; no semantic type or repair is certified",
        },
        "ranked_candidates": ranked[: args.top],
        "deduplicated_count": len(ranked),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "result": str(out),
        "top": [
            {
                "rank": i + 1,
                "module_path": r["module_path"],
                "score": r["boundary_histogram_score"],
                "counts": r["best_fit_exponent_counts"],
                "diagnostics": r["score_diagnostics"],
            }
            for i, r in enumerate(ranked[: args.top])
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
