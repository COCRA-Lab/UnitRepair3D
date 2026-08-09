# UnitRepair3D (repository lineage: SoftGauge3D)

Research project for **auditing and repairing dimensional type errors in frozen feed-forward 3D reconstruction**. The original learned SoftGauge canonicalization hypothesis is retained only as historical context; the active method is UnitTrace + UnitRepair.

The project was created independently on `research-host`. It does not modify or vendor code from `AI_Emoji_Kitchen_Lab`; only high-level positional-training ideas were used as inspiration.

## Current verdict

**GO for CVPR main-track submission hardening (internal research bar, not an acceptance guarantee).** The frozen six-item method/evidence gate is closed on machine: real compiler equality, 84 compiler-generated DepthSplat/MVSplat scene-scale cases, first-leak-to-contract selection, proposition/code/intervention correspondence, a heterogeneous F4Splat Gaussian-size failure, and an executable claim verifier. Across DepthSplat, MVSplat, and F4Splat on the same fixed 21-scene / two-scale protocol, raw rendered RGB fails in **126/126** tested scene-scale cases and typed repair passes in **126/126**.

Start with `CVPR_MAIN_READINESS.md` and `CLAIM_LEDGER.md`. The original SoftGauge and 3DV planning documents are historical chronology, not the current go/no-go state.

## Main files

- `CVPR_MAIN_READINESS.md` — current six-gate CVPR main-track readiness audit, headline evidence, controls, and novelty boundary.
- `CLAIM_LEDGER.md` — evidence-backed paper claims and exact artifact paths.
- `idea-stage/NOVELTY_AUDIT_2026-08-09_CVPR.md` — current primary-source novelty attack and explicit ceded claims.
- `idea-stage/IDEA_REPORT.md` — original pre-pilot research idea, controls, and kill criteria.
- `idea-stage/PIVOT_UNIT_EQUIVARIANCE.md` — Stage-0 evidence, pivot decision, revised unit-equivariance thesis, and next experiments.
- `NOVELTY_DOSSIER.md` — claim-by-claim novelty dossier following the Auto Research novelty-check workflow; includes the post-pilot UnitGauge3D narrowing.
- `DIMENSIONAL_AUDIT.md` — architecture-by-architecture length-exponent audit of DepthSplat and MVSplat, with static failure sites and dynamic causal evidence.
- `CROSS_MODEL_STATUS.md` — transparent record of the failed external Codex reviewer attempts.
- `refs/verified_arxiv.json` — verified core prior-work arXiv IDs.
- `refs/verified_robo3r.json` — verified learned-Sim(3) near neighbor.
- `refs/verified_subset_neighbors.json` — verified MV-DUSt3R+ / Free Geometry near neighbors.
- `refs/verified_unit_neighbors.json` — verified units-equivariance, passive-symmetry, GARI diagnostic, and E3DGS novelty neighbors.
- `src/softgauge.py` — differentiable content-conditioned soft anchor/scale canonicalizer from the original hypothesis.
- `src/camera_gauge.py` — consistent Sim(3) transforms for cameras, bounds, and Gaussian primitives.
- `src/unit_equivariance.py` — reusable `LengthGauge` API for `L^k` canonicalization/restoration and unit-GCG measurement.
- `src/unit_trace.py` — early runtime metamorphic fitter retained for chronology.
- `src/contract_trace.py` — current typed-port runtime audit and first-failing-frontier logic.
- `src/reconstruction_contracts.py` — sparse semantic `L^k` contracts for released 3D models.
- `src/unit_repair.py` — call-path-agnostic native-identity repair compiler.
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

Runtime UnitTrace now spans 2 official scenes x `{2,4,6}` context views for both DepthSplat and MVSplat. DepthSplat's projective low-resolution inverse depth obeys `L^-1` in `6/6` raw cases, while its DPT residual obeys the required exponent in `0/6`; the wrapper restores `6/6`. MVSplat shows the same projective-core / learned-refinement boundary, and repaired metric depth returns from `0/6` to `6/6` semantic-exponent matches.

Immediate work is now **submission hardening**, not proof-of-concept expansion:

1. generate paper-quality figures/tables only from verifier-backed artifacts;
2. report audit/repair runtime overhead and standard native-quality identity controls compactly;
3. rerun the primary-source novelty attack immediately before submission;
4. add a fourth architecture only if it introduces a genuinely new dimensional carrier rather than inflating model count;
5. preserve all headline numbers through `experiments/verify_headline_claims.py --require-compiled-84` rather than hand-maintained prose.
