#!/usr/bin/env python3
"""Aggregate tracked DepthSplat Unit-GCG image-space results across datasets."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    dl = json.loads((RESULTS / "stage0_render_gcg_summary.json").read_text())["rows"]
    re = json.loads((RESULTS / "depthsplat_re10k_unit_gcg_summary.json").read_text())["rows"]

    rows = []
    for r in dl:
        rows.append({
            "dataset": "DL3DV",
            "checkpoint": "base-dl3dv",
            "scene": r["scene"],
            "views": r["views"],
            "scale": r["scale"],
            "num_targets": 50,
            "raw_psnr": r["raw_psnr"],
            "dim_psnr": r["dim_psnr"],
            "gain": r["psnr_gain"],
            "raw_ssim": r["raw_ssim"],
            "dim_ssim": r["dim_ssim"],
        })
    for r in re:
        rows.append({
            "dataset": "RE10K",
            "checkpoint": "base-re10k",
            "scene": r["scene"],
            "views": 2,
            "scale": r["scale"],
            "num_targets": 3,
            "raw_psnr": r["raw_psnr"],
            "dim_psnr": r["dim_psnr"],
            "gain": r["gain"],
            "raw_ssim": r["raw_ssim"],
            "dim_ssim": r["dim_ssim"],
        })

    def summarize(dataset: str) -> dict:
        rs = [r for r in rows if r["dataset"] == dataset]
        return {
            "configs": len(rs),
            "target_render_comparisons": sum(r["num_targets"] for r in rs),
            "raw_psnr_mean": mean(r["raw_psnr"] for r in rs),
            "dim_psnr_mean": mean(r["dim_psnr"] for r in rs),
            "gain_mean": mean(r["gain"] for r in rs),
            "raw_ssim_mean": mean(r["raw_ssim"] for r in rs),
            "dim_ssim_mean": mean(r["dim_ssim"] for r in rs),
        }

    dl_s = summarize("DL3DV")
    re_s = summarize("RE10K")
    output = {
        "summary": {
            "DL3DV": dl_s,
            "RE10K": re_s,
            "combined": {
                "configs": len(rows),
                "target_render_comparisons": sum(r["num_targets"] for r in rows),
                "gain_mean_config_weighted": mean(r["gain"] for r in rows),
            },
        },
        "rows": rows,
    }
    path = RESULTS / "depthsplat_cross_dataset_unit_gcg_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
