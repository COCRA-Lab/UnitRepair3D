# SoftGauge3D

Research project for **auditing and repairing length-unit equivariance in feed-forward 3D reconstruction**, with the original SoftGauge canonicalization hypothesis retained as historical context and as a possible fallback when no explicit gauge carrier exists.

The project was created independently on `research-host`. It does not modify or vendor code from `AI_Emoji_Kitchen_Lab`; only high-level positional-training ideas were used as inspiration.

## Current verdict

**PIVOT / PROCEED.** Stage-0 triggered the original learned-SoftGauge kill criterion: deterministic gauge handling closes the dominant failure, and a dimensional wrapper can preserve the released checkpoint exactly in its native unit convention. The primary thesis is now **unit-equivariant feed-forward 3D reconstruction: diagnose dimensional leakage and repair learned dimensional interfaces without changing native-gauge predictions**. See `idea-stage/PIVOT_UNIT_EQUIVARIANCE.md` for the evidence and revised thesis; `idea-stage/IDEA_REPORT.md` is retained as the pre-pilot hypothesis and kill criteria.

## Main files

- `idea-stage/IDEA_REPORT.md` — original pre-pilot research idea, controls, and kill criteria.
- `idea-stage/PIVOT_UNIT_EQUIVARIANCE.md` — Stage-0 evidence, pivot decision, revised unit-equivariance thesis, and next experiments.
- `NOVELTY_DOSSIER.md` — claim-by-claim novelty dossier following the Auto Research novelty-check workflow; includes the post-pilot UnitGauge3D narrowing.
- `DIMENSIONAL_AUDIT.md` — architecture-by-architecture length-exponent audit of DepthSplat and MVSplat, with static failure sites and dynamic causal evidence.
- `CROSS_MODEL_STATUS.md` — transparent record of the failed external Codex reviewer attempts.
- `refs/verified_arxiv.json` — verified core prior-work arXiv IDs.
- `refs/verified_robo3r.json` — verified learned-Sim(3) near neighbor.
- `refs/verified_subset_neighbors.json` — verified MV-DUSt3R+ / Free Geometry near neighbors.
- `src/softgauge.py` — differentiable content-conditioned soft anchor/scale canonicalizer from the original hypothesis.
- `src/camera_gauge.py` — consistent Sim(3) transforms for cameras, bounds, and Gaussian primitives.
- `src/unit_equivariance.py` — reusable `LengthGauge` API for `L^k` canonicalization/restoration and unit-GCG measurement.
- `src/unit_trace.py` — runtime metamorphic fitter for local `L^k` transformation laws; compares best numerical exponent against the semantic dimensional contract.
- `experiments/probe_depth_unit_path.py` — forward-hook localization of DepthSplat's inverse-depth residual failure.
- `experiments/probe_unit_equivariant_adapter.py` — zero-training identity-preserving unit adapter probes.
- `results/unit_adapter_near_mild_summary.json` — complete 12-case mild-scale vanilla-vs-adapter aggregate.
- `results/depthsplat_cross_dataset_unit_gcg_summary.json` — DL3DV + RE10K cross-checkpoint image-space replication.
- `results/unittrace_summary.json` — two-scene DepthSplat/MVSplat layerwise dimensional-localization aggregate.
- `tests/` — gauge, dimensional-type, impossibility, and unit-equivariance tests.

## Baselines inspected

Read-only shallow clones are kept locally but ignored by the parent repository:

- `third_party/mvsplat` @ `01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01`
- `third_party/depthsplat` @ `2dad25a7b9ba7c5537aba08463ef88d8511a06be`
- `third_party/tokengs` @ `b16269c500a8894cda342bc9cf406e31169541e3`
- `third_party/pf3plat` @ `ec4d1b294a3b9d54ed2123019214eed736858660` (static audit; released-checkpoint download currently blocked by server network)
- `third_party/f4splat` — pose-free internal-gauge probe target; external clone remains ignored.

DepthSplat is the main causal pilot, MVSplat is the second posed dynamic baseline, TokenGS is a third dynamic canonicalization/control case, and F4Splat supplies a fourth dynamic **pose-free internal-gauge** control. TokenGS is especially useful because its repository already contains deterministic distance/bound/pointmap scale canonicalizers: they can remove scale GCG, but switching a released constant-scale checkpoint to distance normalization causes large native-output intervention drift. F4Splat independently exposes an absolute Gaussian-scale head: after an internal world-unit intervention, every other primitive channel is exactly consistent while Gaussian scale follows the wrong law, and multiplying only scale by the unit factor closes that primitive gap exactly.

## Verified core smoke test

Using the server's existing `python` (PyTorch 2.5.1+cu124):

- maximum normalized-coordinate difference after random global translation/scale: `7.95e-14`;
- soft view-weight head gradient norm: `0.08097`;
- learned scale-head gradient norm: `0.65349`.

The system `python3` has neither PyTorch nor pytest, so runtime tests should use a proper research environment rather than the system interpreter.

## Stage-0 result and next experiment

The released DepthSplat model is already nearly invariant to global translation/rotation but is strongly sensitive to equivalent changes of world **length unit**. Causal ablations localize the dominant depth failure to an absolute inverse-depth residual; Gaussian covariance has a second dimensional failure, and extreme-scale stress tests expose a third class: fixed numerical constants such as a metric-depth `1e-3` clamp also need a physical dimension.

The current runtime now freshly reproduces the complete image-space evidence. On the released DL3DV base checkpoint, 24 scene/view/scale configurations and 1200 official target renders improve from **16.49 -> 69.08 dB** mean render-to-reference Unit-GCG PSNR. The same reference-unit wrapper was then rerun on the independently released RE10K base checkpoint with its own `near/far=0.5/100` reference convention: 8 scene/scale configurations improve from **20.12 -> 74.06 dB** (**+53.94 dB**) while native-gauge NVS metrics remain exactly unchanged. MVSplat independently improves from **17.76 -> 63.40 dB**, and F4Splat supplies a pose-free internal representation-gauge control whose one-line Gaussian-scale repair makes the render readout essentially identical.

Immediate next work:

1. increase scene count within DL3DV/RE10K rather than adding another tiny two-scene benchmark;
2. replicate the cross-checkpoint test on MVSplat if a verifiable mirror of its Google-Drive-only RE10K checkpoint is found;
3. dynamically test PF3plat's scanner-predicted `L^1` depth/pose residual and `[-5,5]` metric shift clamp when its checkpoint becomes reachable;
4. combine runtime UnitTrace with static operand-exponent inference so learned residuals and dimensionful constants can be ranked automatically before intervention;
5. keep learned SoftGauge only as a fallback for models that lack a reliable explicit unit carrier.
