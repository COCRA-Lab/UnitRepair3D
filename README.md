# UnitRepair3D (repository lineage: SoftGauge3D)

Research project for **auditing and repairing dimensional type errors in frozen feed-forward 3D reconstruction**. The original learned SoftGauge canonicalization hypothesis is retained only as historical context; the active method is UnitTrace + UnitRepair.

The project was created independently on `research-host`. It does not modify or vendor code from `AI_Emoji_Kitchen_Lab`; only high-level positional-training ideas were used as inspiration.

## Current verdict

**GO as a CVPR main-track submission candidate; strong-main-track breadth hardening is still active (not an acceptance guarantee).** The original six-item method/evidence gate is closed, but the stricter workload bar is intentionally **not** treated as finished until model-family and independent-dataset breadth improve. The strict executable ledger is now **30/30 PASS** and the full unit-test suite is **66/66 PASS**. On the fixed 21 physical DL3DV scenes, four passive unit actions (`0.25x/0.5x/2x/4x`) and five released checkpoint instances across DepthSplat, MVSplat, and F4Splat give **420/420 raw RGB failures and 420/420 compiler successes**. This is `model-checkpoint x scene x unit-action` evidence, not 420 independent scenes. A separate two-scene RE10K replication gives **16/16 -> 16/16**, while a 21-scene TokenGS control shows that camera-distance canonicalization can close **84/84** scale cases yet materially changes the released native mapping on **21/21** scenes.

The physical-type layer is also less hand-authored than the original gate: live `L^k` exponents are derived from conservative symbolic constraints, real-checkpoint hypothesis searches uniquely recover F4Splat Gaussian scale `L^1` and MVSplat learned disparity `L^-1`, and missing/wrong F4Splat semantic contracts are rejected by independent boundary laws even when an internal typed re-audit self-closes. The same declarative DepthSplat/MVSplat specs also port prospectively from 2-view to 4/6-view inference in **16/16** paired scale cases with exact native identity. A held-out F4Splat scene further shows that, with the exponent fixed at `L^1`, executable boundary certificates uniquely select the correct `scales` sibling path over the wrong `means` path. The current three adapters require **3 length anchors, 12 symbolic physical relations, and 11 semantic type-to-interface attachments**, while storing zero explicit compiled repair-factor fields. Semantic **port/path candidate generation** still requires model knowledge; the project does not claim arbitrary source-code semantic inference or zero annotation.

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
- `src/physical_type_graph.py` — conservative symbolic `L^k` constraint propagation with unresolved/contradiction fail-closed behavior.
- `src/contract_spec.py` — compiler for declarative semantic ports, physical relations, dynamic model-attribute channel locations, and dimensionful literals.
- `specs/{depthsplat,mvsplat,f4splat}.json` — auditable model adapters with no explicit compiled repair-factor fields.
- `src/unitrepair_cli.py` — minimal `derive-types` / `compile-spec` CLI for portable contract inspection and identity certificates.
- `src/reconstruction_type_constraints.py` — executable physical relations that derive the live DepthSplat/MVSplat/F4Splat contract exponents.
- `src/reconstruction_contracts.py` — sparse semantic physical ports for released 3D models, consuming the derived exponents.
- `src/repair_validation.py` — native-identity + typed-closure + independent-boundary-law acceptance certificates and unique hypothesis selection.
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

Immediate work is now **submission hardening**, not proof-of-concept rescue:

1. generate paper-quality figures/tables directly from verifier-backed JSON artifacts rather than manually copying headline values;
2. package the audit/constraint/hypothesis/compile flow as a minimal reproducible entry point and report the remaining semantic-port adapter burden explicitly;
3. rerun the primary-source novelty attack immediately before submission;
4. add a genuinely heterogeneous fourth identity-preserving model (PF3plat/InstantNuRec or another released checkpoint) and expand the second physical dataset beyond the current two RE10K scenes; asset acquisition is active, but nothing is counted until real inference succeeds;
5. reduce the remaining semantic-port adapter burden by extending held-out candidate generation/selection beyond F4Splat, without pretending physical semantics are identifiable from scale orbits alone;
6. preserve all headline numbers through `experiments/verify_headline_claims.py --require-compiled-84` and the generated paper tables.
