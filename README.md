# SoftGauge3D

Research scaffold for **view-set-stable coordinate-gauge canonicalization in feed-forward 3D Gaussian reconstruction**.

The project was created independently on `research-host`. It does not modify or vendor code from `AI_Emoji_Kitchen_Lab`; only high-level positional-training ideas were used as inspiration.

## Current verdict

**PROCEED WITH CAUTION.** The idea is worth a cheap inference-only pilot before any large-scale training. See `idea-stage/IDEA_REPORT.md` for the final thesis, novelty risks, scores, and kill criteria.

## Main files

- `idea-stage/IDEA_REPORT.md` — final research idea and initial judgment.
- `NOVELTY_DOSSIER.md` — claim-by-claim novelty dossier following the Auto Research novelty-check workflow.
- `CROSS_MODEL_STATUS.md` — transparent record of the failed external Codex reviewer attempts.
- `refs/verified_arxiv.json` — verified core prior-work arXiv IDs.
- `refs/verified_robo3r.json` — verified learned-Sim(3) near neighbor.
- `refs/verified_subset_neighbors.json` — verified MV-DUSt3R+ / Free Geometry near neighbors.
- `src/softgauge.py` — differentiable content-conditioned soft anchor/scale canonicalizer.
- `src/camera_gauge.py` — consistent Sim(3) transforms for cameras, bounds, and Gaussian primitives.
- `tests/test_softgauge.py` — invariance/gradient tests.

## Baselines inspected

Read-only shallow clones are kept locally but ignored by the parent repository:

- `third_party/mvsplat` @ `01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01`
- `third_party/depthsplat` @ `2dad25a7b9ba7c5537aba08463ef88d8511a06be`

DepthSplat is the recommended first pilot because it supports variable view counts up to 12 and exposes both depth and Gaussian outputs.

## Verified core smoke test

Using the server's existing `python` (PyTorch 2.5.1+cu124):

- maximum normalized-coordinate difference after random global translation/scale: `7.95e-14`;
- soft view-weight head gradient norm: `0.08097`;
- learned scale-head gradient norm: `0.65349`.

The system `python3` has neither PyTorch nor pytest, so runtime tests should use a proper research environment rather than the system interpreter.

## Next experiment

Run an inference-only **Gauge Consistency Gap** stress test on a released DepthSplat checkpoint before training anything:

1. take identical scenes and target views;
2. apply mathematically equivalent global camera/world translation and scale reparameterizations, consistently transforming near/far and target cameras;
3. repeat for 2/4/6/12 context views and multiple context subsets;
4. compare render/depth/Gaussian outputs after undoing the gauge transform;
5. only if a material gap exists, compare deterministic canonicalization and then train the SoftGauge adapter.

The project should be abandoned or narrowed if modern baselines are already invariant at numerical-noise level or if a deterministic centroid/RMS normalization closes essentially the full gap.
