#!/usr/bin/env python3
"""Clone the exact third-party source revisions used by UnitRepair3D.

Checkpoint/model downloads are intentionally left to the upstream projects.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "reproducibility" / "assets.json"


def run(*args: str) -> None:
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-pf3plat", action="store_true", help="also clone the static-audit-only PF3Plat checkout")
    args = ap.parse_args()
    data = json.loads(ASSETS.read_text())
    for row in data["third_party"]:
        if row["name"] == "PF3Plat" and not args.include_pf3plat:
            continue
        dst = ROOT / row["path"]
        if not (dst / ".git").exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            run("git", "clone", "--filter=blob:none", row["url"], str(dst))
        run("git", "-C", str(dst), "fetch", "origin", row["commit"], "--depth", "1")
        run("git", "-C", str(dst), "checkout", "--detach", row["commit"])

    print("\nSource checkouts are pinned. Download released checkpoints using each upstream project's instructions, then run:")
    print("  python scripts/check_external_assets.py --repos")
    print("  python scripts/check_external_assets.py --checkpoints")


if __name__ == "__main__":
    main()
