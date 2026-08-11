#!/usr/bin/env python3
"""Generate verifier-backed UnitRepair3D paper figures.

No model inference is performed. Every plotted quantity is read from committed
machine-readable evidence already covered by the strict headline verifier.
The generator fails closed on unexpected counts or verifier status.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "paper_assets" / "figures"
SUMMARY = R / "paper_figure_numbers.json"


def load(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, stem: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    png = OUT / f"{stem}.png"
    # Suppress wall-clock PDF metadata so repeated generation is byte-stable.
    pdf_metadata = {"Creator": "UnitRepair3D", "CreationDate": None, "ModDate": None}
    fig.savefig(pdf, bbox_inches="tight", metadata=pdf_metadata)
    fig.savefig(png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return {
        "pdf": str(pdf.relative_to(ROOT)),
        "png": str(png.relative_to(ROOT)),
        "pdf_sha256": sha(pdf),
        "png_sha256": sha(png),
    }


def collect_dl3dv99() -> dict[str, dict[str, list[float]]]:
    result: dict[str, dict[str, list[float]]] = {}

    def collect_pair(model: str, raw_pattern: str, compiled_pattern: str, key: str):
        raw_vals, comp_vals = [], []
        raw_files = sorted(glob.glob(str(ROOT / raw_pattern)))
        comp_files = sorted(glob.glob(str(ROOT / compiled_pattern)))
        if len(raw_files) != 33 or len(comp_files) != 33:
            raise RuntimeError(f"{model}: expected 33 raw/compiled files, got {len(raw_files)}/{len(comp_files)}")
        for f in raw_files:
            x = load(Path(f))
            for row in x["rows"]:
                for scale in ("0.5", "2.0"):
                    raw_vals.append(float(row["scales"][scale][key]))
        for f in comp_files:
            x = load(Path(f))
            for row in x["rows"]:
                for scale in ("0.5", "2.0"):
                    comp_vals.append(float(row["scales"][scale][key]))
        if len(raw_vals) != 198 or len(comp_vals) != 198:
            raise RuntimeError(f"{model}: expected 198 cases, got {len(raw_vals)}/{len(comp_vals)}")
        result[model] = {"raw": raw_vals, "compiled": comp_vals}

    collect_pair(
        "DepthSplat",
        "results/dl3dv_99scene/depthsplat/depthsplat_raw_*.json",
        "results/dl3dv_99scene/depthsplat/depthsplat_compiled_*.json",
        "mae_mean",
    )
    collect_pair(
        "MVSplat",
        "results/dl3dv_99scene/mvsplat/mvsplat_raw_*.json",
        "results/dl3dv_99scene/mvsplat/mvsplat_compiled_*.json",
        "rgb_mae_mean",
    )

    raw_vals, comp_vals = [], []
    files = sorted(glob.glob(str(ROOT / "results/dl3dv_99scene/f4splat/f4splat_compiled_*.json")))
    if len(files) != 33:
        raise RuntimeError(f"F4Splat: expected 33 files, got {len(files)}")
    for f in files:
        x = load(Path(f))
        for row in x["rows"]:
            for scale in ("0.5", "2.0"):
                raw_vals.append(float(row["raw"][scale]["render_mae"]))
                comp_vals.append(float(row["compiled"][scale]["render_mae"]))
    if len(raw_vals) != 198 or len(comp_vals) != 198:
        raise RuntimeError("F4Splat case count mismatch")
    result["F4Splat"] = {"raw": raw_vals, "compiled": comp_vals}
    return result


def figure_dl3dv99(data: dict[str, dict[str, list[float]]]) -> tuple[dict, dict]:
    models = ["DepthSplat", "MVSplat", "F4Splat"]
    floor = 1e-7
    vals = []
    labels = []
    positions = []
    pos = 1
    for model in models:
        vals += [np.maximum(data[model]["raw"], floor), np.maximum(data[model]["compiled"], floor)]
        labels += ["raw", "compiled"]
        positions += [pos, pos + 1]
        pos += 3

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    bp = ax.boxplot(
        vals,
        positions=positions,
        widths=0.72,
        patch_artist=True,
        showfliers=False,
        medianprops={"linewidth": 1.4},
    )
    colors = ["C3", "C0"] * 3
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    for med in bp["medians"]:
        med.set_color("black")
    ax.set_yscale("log")
    ax.set_ylabel("Rendered RGB / render MAE")
    tick_labels = []
    for model in models:
        tick_labels.extend([f"{model}\nraw", f"{model}\ncompiled"])
    ax.set_xticks(positions, tick_labels, rotation=0, fontsize=8)
    ax.grid(axis="y", which="both", alpha=0.22)
    ax.set_title("Passive-unit error distribution on 99 independent DL3DV scenes")
    ax.text(0.012, 0.975, "Each model: 198/198 raw failures; 198/198 repair passes",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.5)
    ax.text(0.995, 0.015, "Exact zeros are displayed at 1e-7 for the log axis.", transform=ax.transAxes, ha="right", va="bottom", fontsize=7)
    fig.tight_layout()
    files = save(fig, "fig_dl3dv99_raw_vs_compiled")
    stats = {
        model: {
            mode: {
                "cases": len(data[model][mode]),
                "min": min(data[model][mode]),
                "median": float(np.median(data[model][mode])),
                "max": max(data[model][mode]),
            }
            for mode in ("raw", "compiled")
        }
        for model in models
    }
    return files, stats


def collect_acid() -> dict[str, dict[str, list[float]]]:
    result = {}
    for model, pattern, rgb_key in (
        ("DepthSplat", "results/acid_94scene/depthsplat/*.json", "mae_mean"),
        ("MVSplat", "results/acid_94scene/mvsplat/*.json", "rgb_mae_mean"),
    ):
        rgb, geom, cov = [], [], []
        files = sorted(glob.glob(str(ROOT / pattern)))
        if len(files) != 20:
            raise RuntimeError(f"{model}: expected 20 ACID files, got {len(files)}")
        for f in files:
            x = load(Path(f))
            for row in x["rows"]:
                for scale in ("0.5", "2.0"):
                    r = row["raw"][scale]
                    rgb.append(float(r[rgb_key]))
                    components = [
                        float(r["depth_rel_l2_after_undo"]),
                        float(r["means_rel_l2_after_undo"]),
                        float(r["cov_rel_l2_after_undo"]),
                    ]
                    geom.append(max(components))
                    cov.append(components[-1])
        if len(rgb) != 188:
            raise RuntimeError(f"{model}: expected 188 raw cases, got {len(rgb)}")
        result[model] = {"rgb": rgb, "geom": geom, "cov": cov}
    return result


def figure_acid(data: dict[str, dict[str, list[float]]]) -> tuple[dict, dict]:
    fig, ax = plt.subplots(figsize=(6.1, 3.7))
    markers = {"DepthSplat": "o", "MVSplat": "^"}
    for model in ("DepthSplat", "MVSplat"):
        ax.scatter(data[model]["rgb"], data[model]["geom"], s=20, alpha=0.52, marker=markers[model], label=model)
    ax.axvline(0.01, color="black", linestyle="--", linewidth=1.0, label="frozen raw-RGB threshold = 0.01")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Raw rendered-RGB MAE")
    ax.set_ylabel("max(depth, means, covariance) relative-L2")
    ax.set_title("ACID: small visual drift can hide large physical-type error")
    ax.grid(which="both", alpha=0.18)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    low_counts = {}
    for model in ("DepthSplat", "MVSplat"):
        rgb = np.asarray(data[model]["rgb"])
        geom = np.asarray(data[model]["geom"])
        mask = rgb <= 0.01
        low_counts[model] = {
            "rgb_at_or_below_0.01": int(mask.sum()),
            "total": len(rgb),
            "low_rgb_geometry_min": float(geom[mask].min()),
            "low_rgb_geometry_median": float(np.median(geom[mask])),
        }
    note = (
        f"RGB <= 0.01: DS {low_counts['DepthSplat']['rgb_at_or_below_0.01']}/188, "
        f"MV {low_counts['MVSplat']['rgb_at_or_below_0.01']}/188\n"
        "Yet many typed geometry errors remain O(1)."
    )
    ax.text(0.985, 0.025, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.84, "edgecolor": "0.75"})
    fig.tight_layout()
    files = save(fig, "fig_acid_visual_vs_geometry")
    return files, low_counts


def closure_score(candidate: dict, thresholds: dict[str, float]) -> float:
    m = candidate["maxima"]
    return max(
        float(m["rgb_mae"]) / thresholds["rgb_mae"],
        float(m["depth_rel_l2_after_undo"]) / thresholds["depth"],
        float(m["means_rel_l2_after_undo"]) / thresholds["means"],
        float(m["cov_rel_l2_after_undo"]) / thresholds["cov"],
    )


def figure_closure() -> tuple[dict, dict]:
    ds = load(R / "depthsplat_repair_group_hypothesis.json")
    mv = load(R / "mvsplat_repair_group_hypothesis.json")
    ds_thr = {"rgb_mae": 0.002, "depth": 0.01, "means": 0.01, "cov": 0.03}
    mv_thr = {"rgb_mae": 0.005, "depth": 0.02, "means": 0.02, "cov": 0.03}
    ds_labels = {
        "none": "none",
        "inverse_depth_refiner": "depth",
        "gaussian_regressor": "regressor",
        "gaussian_size": "size",
        "inverse_depth_refiner+gaussian_regressor": "depth+reg",
        "inverse_depth_refiner+gaussian_size": "depth+size",
        "gaussian_regressor+gaussian_size": "reg+size",
        "inverse_depth_refiner+gaussian_regressor+gaussian_size": "all three",
    }
    mv_labels = {"none": "none", "input_only": "input only", "output_only": "output only", "both": "input+output"}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1.35, 1]})
    summary = {}
    for ax, title, payload, thresholds, mapping in (
        (axes[0], "DepthSplat", ds, ds_thr, ds_labels),
        (axes[1], "MVSplat", mv, mv_thr, mv_labels),
    ):
        names = list(payload["candidates"].keys())
        scores = [closure_score(payload["candidates"][n], thresholds) for n in names]
        accepted = [bool(payload["candidates"][n]["certificate"]["accepted"]) for n in names]
        y = np.arange(len(names))
        colors = ["C0" if ok else "C3" for ok in accepted]
        ax.barh(y, scores, color=colors, alpha=0.76)
        ax.set_yticks(y, [mapping[n] for n in names], fontsize=7.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.grid(axis="x", which="both", alpha=0.18)
        ax.set_title(title)
        for yi, score, ok in zip(y, scores, accepted):
            if ok:
                ax.text(score * 1.12, yi, "accepted", va="center", fontsize=7.2, fontweight="bold")
        summary[title] = {
            n: {
                "worst_boundary_ratio": score,
                "accepted": ok,
                "typed_closure": bool(payload["candidates"][n]["certificate"]["typed_closure"]),
            }
            for n, score, ok in zip(names, scores, accepted)
        }
    axes[0].set_xlabel("worst metric / threshold")
    axes[1].set_xlabel("worst metric / threshold")
    fig.suptitle("Complete repair closure uniquely satisfies all frozen laws", y=0.995, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    files = save(fig, "fig_repair_closure_selection")
    return files, summary


def main() -> None:
    verifier = load(R / "headline_claim_verifier.json")
    if verifier["status"] != "PASS" or verifier["passed"] != 41 or verifier["total"] != 41:
        raise RuntimeError(f"strict verifier must be exactly 41/41 PASS, got {verifier['status']} {verifier['passed']}/{verifier['total']}")

    dl = collect_dl3dv99()
    dl_files, dl_stats = figure_dl3dv99(dl)
    acid = collect_acid()
    acid_files, acid_stats = figure_acid(acid)
    closure_files, closure_stats = figure_closure()

    payload = {
        "metadata": {
            "strict_verifier": {"passed": verifier["passed"], "total": verifier["total"]},
            "generator": "experiments/build_paper_figures.py",
            "scientific_policy": "derived visualization only; no new model inference, thresholds, scene selection, or acceptance criteria",
        },
        "figures": {
            "dl3dv99_raw_vs_compiled": {"files": dl_files, "numbers": dl_stats},
            "acid_visual_vs_geometry": {"files": acid_files, "numbers": acid_stats},
            "repair_closure_selection": {"files": closure_files, "numbers": closure_stats},
        },
    }
    SUMMARY.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({
        "strict_verifier": "41/41",
        "figure_dir": str(OUT.relative_to(ROOT)),
        "summary": str(SUMMARY.relative_to(ROOT)),
        "figures": [x["files"] for x in payload["figures"].values()],
    }, indent=2))


if __name__ == "__main__":
    main()
