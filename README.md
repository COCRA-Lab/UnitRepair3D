# UnitRepair3D (repository lineage: SoftGauge3D)

Research project for **auditing and repairing dimensional type errors in frozen feed-forward 3D reconstruction**. The original learned SoftGauge canonicalization hypothesis is retained only as historical context; the active method is UnitTrace + UnitRepair.

The project was created independently on `research-host`. It does not modify or vendor code from `AI_Emoji_Kitchen_Lab`; only high-level positional-training ideas were used as inspiration.

## Current verdict

**GO as a CVPR main-track submission candidate; strong-main-track hardening remains active (not an acceptance guarantee).** The strict executable ledger is now **41/41 PASS** and the current full unit-test suite is **74/74 PASS**. Independent-scene breadth is no longer limited to the original 21-scene pilot: on a prospectively frozen **99-scene DL3DV** cohort, DepthSplat, MVSplat, and F4Splat each give **198/198 raw failures and 198/198 compiler successes** at `0.5x/2x`. The earlier four-scale/five-checkpoint robustness study remains **420/420 -> 420/420**, but is explicitly secondary because those 420 evaluations reuse the same 21 physical scenes.

A distinct **94-scene ACID** test set is also complete using RE10K-trained DepthSplat/MVSplat and F4Splat. All three compilers succeed in **188/188** scene-scale cases and measured native identity is exact on **94/94** scenes per model. The prospectively frozen posed-model *raw RGB prevalence* prediction is intentionally preserved as a negative result: DepthSplat exceeds the `0.01` raw-RGB failure threshold in only **123/188 (65.4%)** cases and MVSplat in **130/188 (69.1%)**, below the preregistered 90% prevalence gate; F4Splat fails raw in **188/188**. Post-hoc analysis does not reclassify those RGB cases: it shows that visually sub-threshold DS/MV cases can still have large depth/mean/covariance unit-law errors, motivating typed intermediate audits rather than image-only testing. The 20 frozen ACID chunks are byte/SHA-identical to the public `lhmd/acid_torch` preprocessed release used by VolSplat/ZPressor.

The architecture story is also broader. Released Instant-NuRec PA-front is now a fourth **identity-preserving positive control** with an explicit checkpoint unit carrier rather than another repairable leak: strict checkpoint loading succeeds, the generic scalar-carrier compiler derives `scene_rescale : L^-1`, preserves every measured native output bitwise, closes all four `0.25x/0.5x/2x/4x` actions, and is tensor-exact to the manually written typed action. TokenGS remains a separate normalization/native-identity negative control. Across the four declarative typed adapters there are **4 length anchors, 13 symbolic physical relations, 12 semantic type-to-interface/scalar attachments, 19 derived physical types, and 0 explicit compiled repair-factor fields**. Port **candidate generation** still requires model knowledge, but candidate evaluation/selection is now executable beyond a single example: a prospectively frozen 12-scene replication across DepthSplat input channels, MVSplat input channels, and F4Splat output paths gives **12/12 unique correct location selections, 0 wrong candidates accepted, and exact native identity for every candidate**. Repair closure membership is also executable conditional on a model-informed candidate grouping space: a separate frozen 8-scene replication gives **8/8 correct complete-closure recoveries, 0 improper closures accepted, and exact native identity for every candidate**. Generic subset enumeration and inclusion-minimal selection fail closed on ambiguity; proposing trustworthy semantic/location/grouping candidates remains model-informed. The project still does not claim arbitrary source-code semantic inference or zero annotation.

A standard native NVS sanity is now verifier-backed rather than implicit. On the fixed 21-scene DL3DV cohort, all 48 upstream non-context views per scene are rendered for the released DepthSplat and MVSplat checkpoints: **1008 novel GT targets per model**, **2016 target images per mode**, and **4032 raw-native/compiler-native paired renders**. DepthSplat's descriptive native mean quality is `21.048 dB / 0.7256 SSIM`; MVSplat's is `16.252 dB / 0.4755 SSIM`. Installing UnitRepair at `a=1` leaves every measured model tensor and rendered pixel bitwise exact, so all 1008 per-target PSNR/SSIM values per model are exactly unchanged. This is checkpoint-preservation presentation, **not a native-quality improvement claim**. LPIPS is deliberately not claimed in this frozen gate because the host did not have a complete locally frozen VGG16 weight.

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
- `specs/{depthsplat,mvsplat,f4splat,instant_nurec}.json` — auditable model adapters with no explicit compiled repair-factor fields; Instant-NuRec exercises the scalar checkpoint-unit-carrier path.
- `src/unitrepair_cli.py` — minimal `derive-types` / `compile-spec` CLI for portable contract inspection and identity certificates.
- `src/reconstruction_type_constraints.py` — executable physical relations that derive the live DepthSplat/MVSplat/F4Splat contract exponents.
- `src/reconstruction_contracts.py` — sparse semantic physical ports for released 3D models, consuming the derived exponents.
- `src/repair_validation.py` — native-identity + typed-closure + independent-boundary-law certificates, unique semantic-hypothesis selection, deterministic repair-group subset enumeration, and fail-closed inclusion-minimal closure selection.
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
- `third_party/pf3plat` @ `ec4d1b294a3b9d54ed2123019214eed736858660` (static audit; not counted as a released-checkpoint dynamic result)
- `third_party/f4splat` — pose-free internal-gauge probe target; external clone remains ignored.
- `third_party/instant_nurec` @ `1ce2288e646548e61fea6100bc58de3acd4bc8d0` — released PA-front explicit-unit-carrier positive control, executed in its isolated upstream-pinned Python 3.11 / Torch 2.7+cu128 environment.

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
4. turn the completed 99-scene DL3DV / 94-scene ACID / Instant-NuRec / 12-scene port-location / 8-scene closure-selection / 4032-render native-quality evidence into paper-quality **figures**, preserving the ACID preregistered raw-prevalence miss rather than retuning it;
5. reduce the remaining model-informed candidate-generation burden only where it can be done without pretending arbitrary source-code semantic understanding;
6. consider an additional fifth identity-preserving architecture only if it adds a genuinely new physical carrier rather than redundant case count;
7. preserve all headline numbers through `experiments/verify_headline_claims.py --require-compiled-84` and the generated paper tables.
