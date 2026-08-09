#!/usr/bin/env python3
"""Aggregate DepthSplat RE10K raw/dimensional Unit-GCG render outputs."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "render_gcg"
RESULTS = ROOT / "results"


def main() -> None:
    rows = []
    for scene in (0, 1):
        raw = json.loads((OUT / f"depthsplat_re10k_raw_scene{scene}_2v.json").read_text())
        dim = json.loads((OUT / f"depthsplat_re10k_dimensional_scene{scene}_2v.json").read_text())
        assert raw["metadata"]["scene"] == dim["metadata"]["scene"]
        assert raw["metadata"]["native_quality"] == dim["metadata"]["native_quality"]
        assert raw["metadata"]["checkpoint_sha256"] == dim["metadata"]["checkpoint_sha256"]
        assert set(raw["scales"]) == set(dim["scales"])
        for scale_key in sorted(raw["scales"], key=float):
            r = raw["scales"][scale_key]
            d = dim["scales"][scale_key]
            rows.append({
                "scene": scene,
                "scale": float(scale_key),
                "raw_psnr": r["psnr_to_reference_mean"],
                "dim_psnr": d["psnr_to_reference_mean"],
                "gain": d["psnr_to_reference_mean"] - r["psnr_to_reference_mean"],
                "raw_ssim": r["ssim_to_reference_mean"],
                "dim_ssim": d["ssim_to_reference_mean"],
                "raw_depth": r["depth_relative_mae"],
                "dim_depth": d["depth_relative_mae"],
                "raw_cov": r["cov_relative_mae"],
                "dim_cov": d["cov_relative_mae"],
            })
    path = RESULTS / "depthsplat_re10k_unit_gcg_summary.json"
    path.write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()
