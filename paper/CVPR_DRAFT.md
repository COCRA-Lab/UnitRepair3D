# UnitRepair3D: Executable Physical Interfaces for Diagnosing and Linking Frozen 3D Reconstruction

> **Working CVPR manuscript draft.** All quantitative statements below are tied to committed machine-readable artifacts and the strict claim verifier. The Related Work identifiers are pre-search verified in `refs/verified_novelty_abi.json`. This draft deliberately avoids any claim that units equivariance, dimensional analysis, generic unit-error detection, neural repair, or metamorphic testing is itself new.

## Abstract

Feed-forward 3D reconstruction has a hidden software ABI: **world gauge**. Models mix projective geometry with learned modules, dataset preprocessors, renderers, and checkpoint adapters that encode numerical conventions for depth, disparity, Gaussian size, camera translation, and hard-coded length constants. A model can therefore map physically equivalent descriptions of the same scene to inconsistent geometry. For a **known global** change of world unit, this observation alone is not a difficult repair problem: any deterministic frozen model can be conjugated at a fully typed outer API by converting its inputs to the checkpoint unit and its outputs back. We instead study the harder interface problem: **where do physical-unit assumptions enter a frozen learned computation, and how can independently calibrated components be linked when an internal physical carrier crosses a different numerical unit convention?**

We introduce UnitTrace, UnitRepair, and a physical-unit ABI layer. UnitTrace uses passive unit orbits to expose typed transformation failures. A new runtime candidate generator locates mixed-dimensional input channels or structured output attributes without reading the target semantic location; on 12/12 search-held-out replications across DepthSplat, MVSplat, and F4Splat, it recovers the expected repair candidate set/location before semantic certification. Crossing generated locations with finite physical-type hypotheses and independent physical laws then yields **12/12 prospective joint-synthesis successes over 280 blind hypotheses across three architectures**. The strongest MVSplat variant starts only from a broad predictor scope and jointly recovers learned input location, learned output location, shared inverse-length type, and atomic residual closure; a typed-closed wrong output interface is rejected on all four held-out scenes. A separate prospective DepthSplat study removes the supplied target-module path entirely for one learned input: a name-agnostic whole-model ranker followed by local channel/type synthesis recovers `gaussian_regressor/arg0/ch3:L^1` on 4/4 task-held-out scenes after 280 complete hypotheses. UnitRepair compiles the certified contracts into local reference-unit conversions that are exactly identity at the released checkpoint's native convention. Across 99 independent DL3DV scenes, three released architectures fail every raw tested passive-unit case and pass every compiled case; a 94-scene ACID extension preserves a preregistered negative raw-RGB prevalence result while all compiled cases and native-identity checks pass. Five released checkpoint instances give 420/420 raw failures and 420/420 compiled successes on a fixed four-scale protocol.

Finally, we formulate **physical unit ABIs** for component composition and show that this is not only an injected stress-test concern. Across six pre-existing pinned reconstruction repositories, all six expose explicit source-level world-scale conventions and five have dynamic unit evidence in our current suite. In MVSplat, the repository-default RE10K baseline normalization differs from the released experiment convention; composing that default with the released checkpoint materially changes one real sequence and UnitRepair restores the released mapping on both tested sequences. Separately, we formulate controlled internal physical-unit ABIs: In a controlled meter/centimeter internal-API mismatch, a frozen grid of whole-model scale changes does not repair the internal fault, whereas local typed linking is exact for DepthSplat and reduces MVSplat's worst reported error by over two orders of magnitude on four replication scenes. MVSplat nevertheless misses a stricter pre-frozen `1e-5` centimeter gate; a separately labeled power-of-two control is exact, exposing finite-precision amplification rather than relabeling the failed result. The resulting contribution is an executable physical-interface discipline for frozen 3D systems, not a claim of universal semantic inference or metric-scale estimation.

## 1. Introduction

Modern feed-forward reconstruction systems are increasingly assembled from pretrained visual backbones, geometric matching, learned depth/disparity refinement, Gaussian parameter heads, rendering kernels, and external camera conventions. These components exchange tensors whose numerical values are not merely arbitrary features: some represent world lengths, inverse lengths, or squared lengths. The software API, however, usually records only shape and dtype. A tensor can therefore be syntactically compatible and semantically meaningful while still being expressed in the wrong physical numerical convention for the frozen component that consumes it.

This matters even when no model is asked to recover absolute metric scale. Changing the numerical unit used to describe an unchanged physical scene is a passive reparameterization. RGB, opacity, rotation, and normalized appearance should remain `L^0`; camera translation, metric depth, and Gaussian standard deviation should transform as `L^1`; inverse depth and disparity as `L^-1`; covariance as `L^2`. A released model that violates these laws has an implicit numerical contract hidden in its learned interfaces.

A tempting formulation is simply: “make a frozen model unit-equivariant.” That formulation is too weak. If the external unit ratio is known and the model has a fully typed outer API, then for any deterministic map `F`,

\[
C_s[F](x)=\rho_{out}(s)F(\rho_{in}(s^{-1})x)
\]

is an exact black-box transport of the known global unit action. No internal diagnosis is needed. Our first design principle is therefore to make this obvious baseline explicit rather than claiming novelty for it.

The nontrivial questions are local. Which learned interface first violates its physical transformation law? Which channel or structured output is the relevant physical carrier if a semantic location has not already been annotated? Which set of interfaces must be closed together? And, critically, what if one internal component emits a physically typed tensor in a numerical unit convention different from the one expected by the frozen downstream checkpoint while the rest of the pipeline remains native? A single global scene-scale change is then not a universal repair.

UnitRepair3D addresses these questions with three separable layers. **UnitTrace** measures empirical length exponents and first failures under controlled passive unit actions. **Runtime candidate generation** scans mixed-dimensional inputs and structured outputs to propose interface/channel/attribute locations without treating empirical scaling as semantic truth. **UnitRepair** then compiles only independently certified semantic contracts, preserving the released checkpoint exactly at its native unit. We extend this compiler with a **physical unit ABI linker** that routes different local unit ratios to independently frozen interfaces.

Our experiments are designed around falsifiable boundaries rather than an all-positive narrative. The large DL3DV study establishes breadth; ACID preserves a failed preregistered raw-RGB prevalence hypothesis for two posed models; TokenGS shows more strongly that **two distinct repository canonicalizers can both close the same scale orbit while disagreeing with the released native mapping and with each other**; and the MVSplat meter/centimeter benchmark retains a failed strict numerical gate. These controls are central because internal dimensional consistency, visual similarity, orbit closure, and checkpoint preservation are not interchangeable claims.

### Contributions

1. **A sharper problem formulation for frozen 3D physical interfaces.** We distinguish the trivial known-global-unit transport baseline from internal or heterogeneous physical-unit ABI mismatches, and give a minimal counterexample showing why outer global conjugation is not a universal repair of an internal mismatch.
2. **Runtime candidate generation and executable contract synthesis.** Without reading the target semantic location, unit-orbit generators recover candidate locations on 12/12 search-held-out replications across three architectures and two location forms. Crossing runtime-generated locations with finite integer `L^k` hypotheses and independent physical certificates then prospectively recovers joint physical contracts on **12/12 task-held-out scenes over 280 blind hypotheses across three architectures and three interface forms**: F4Splat structured outputs (4/4, 100 hypotheses), DepthSplat mixed learned inputs (4/4, 60), and an MVSplat paired residual input/output interface synthesized from only a broad `depth_predictor` scope (4/4, 120). The MVSplat search jointly recovers input location, output location, shared `L^-1`, and atomic learned closure. A separate DepthSplat prospective search removes the supplied target-module path: whole-model ranking, local channel generation, and type search uniquely recover `gaussian_regressor/arg0/ch3:L^1` on 4/4 task-held-out scenes from 280 complete hypotheses. Surrounding contracts remain fixed in that whole-model experiment; the MVSplat broad scope and one validated projective literal also remain supplied.
3. **Executable, native-preserving physical contracts.** Sparse `L^k` relations are constraint-derived where possible and compiled into frozen-interface conversions; missing/contradictory types, ambiguous candidate selections, incomplete closures, and missing local gauges fail closed.
4. **Broad released-checkpoint evidence.** On 99 independent DL3DV scenes, all 594 raw model×scene×scale evaluations fail and all 594 compiled evaluations pass across three architectures. A 94-scene ACID extension preserves its negative raw-RGB prevalence result while all 564 compiled evaluations and all measured native identities pass. Five released checkpoint instances give 420/420 raw failures and 420/420 compiled successes over four unit scales.
5. **World-gauge ABI evidence from real software composition and controlled internal faults.** A pinned MVSplat dataset-default/released-experiment convention mismatch gives a real repository configuration surface with 2/2 mapping recovery and an intentionally mixed 1/2 raw material-change outcome. Across the six pre-existing pinned repositories, 6/6 contain explicit world-scale convention anchors (5/6 with dynamic evidence; PF3Plat static-only). A controlled internal meter/centimeter mismatch is additionally not rescued by the frozen whole-model scale grid. Across four additional scenes per posed model, local linking is exact for DepthSplat and bounds MVSplat's worst reported error below `0.009`, a `112–143x` reduction relative to the injected fault; a stricter development-scene MVSplat `1e-5` gate remains negative.

## 2. Related Work and Novelty Boundary

### Units-equivariant learning and dimensional analysis

Exact units equivariance is prior art. Villar et al. formulate changes of units as a group action and construct dimensionless machine-learning representations (arXiv:2204.00887). Our contribution is not the group action. We use physical unit actions as executable metamorphic probes of **released frozen reconstruction systems**, then localize and link their learned physical interfaces while preserving the checkpoint's native function.

### Unit errors and physical types in software

Software analysis has long studied units and semantic physical types. SA4U uses program analysis, simulation traces, and protocol information to infer/check units and finds real unit-type errors (arXiv:2210.09136). Physical-type correctness work emphasizes that dimensional compatibility does not by itself establish semantic meaning (arXiv:1807.07643). Cyber-physical specification-mismatch work similarly uses traces to expose unstated assumptions between components (arXiv:1806.09224). These works rule out broad claims such as “first automatic unit bug detector.” Our runtime scanner is narrower: under a controlled passive-unit orbit it proposes **learned tensor locations**; it does not infer semantic `L^k` type from arbitrary source. Independent physical boundary laws remain required for acceptance.

### Equivariance diagnostics, metamorphic testing, and neural repair

Recent GARI work studies representation-level interfaces and frozen-checkpoint equivariance diagnostics (arXiv:2607.25988), while model-level metamorphic testing provides general no-oracle testing methodology for deep-learning systems (arXiv:2507.04354). DNN fault localization and repair are also established topics, e.g. DeepLocalize (arXiv:2103.03376) and provable network repair (arXiv:2104.04413). UnitRepair differs in specification and intervention: the object is a physical representation law at a learned 3D interface; the repair edits no weights and is exactly identity at the checkpoint-native convention.

### Scale in feed-forward 3D reconstruction

Metric-scale recovery is orthogonal to our goal. Recent work can inject external references to recover metric scale in feed-forward reconstruction (arXiv:2606.08205). We do not estimate physical scale. We test whether equivalent numerical unit descriptions and internal typed API conversions obey the declared physical law.

## 3. Physical Types and the Global Baseline

Let a tensor have length exponent `k` if under a passive numerical unit action `s>0` it should transform as

\[
\rho_k(s)x=s^k x.
\]

A physical computation graph is typed by ordinary rules: addition requires equal exponents; multiplication adds exponents; division subtracts them; inversion negates them; integer powers multiply them. The current declarative adapters contain four length anchors, 13 symbolic relations, and 12 semantic attachments, from which 19 physical types are derived. They store no compiled repair-factor fields.

### 3.1 Known global unit transport is a baseline

For any deterministic frozen `F` between fully declared outer ports,

\[
C_s[F](x)=\rho_{out}(s)F(\rho_{in}(s^{-1})x)
\]

maps a globally rescaled input to the correspondingly rescaled native output. At `s=1`, it is exactly `F`. This baseline is important for interpretation: global passive-unit correctness is a useful audit and deployment property, but once the ratio and all outer types are known, internal repair machinery is not mathematically necessary merely to transport that action.

### 3.2 Internal physical unit ABIs

Suppose instead that an internal `L^k` carrier is emitted under source numerical length unit `u_s` and consumed by a frozen component calibrated in target unit `u_t`. The same physical quantity is linked by

\[
x_t=x_s(u_s/u_t)^k.
\]

For an internal ABI error `T_r(z)=r^kz`, the elementary pipeline `G_r=I\circ T_r\circ I` satisfies

\[
\rho_k(s)G_r(\rho_k(s^{-1})x)=r^k x,
\]

so the internal mismatch survives every outer global compensation scale. This is a counterexample to a universal “just rescale the entire pipeline” repair argument; it does not claim that global canonicalization is useless for external mismatches.

`UnitGaugeRegistry` assigns a potentially different current/reference ratio to each contract or repair group. `install_multigauge_repair` delegates each local contract to the original UnitRepair compiler and fails closed on missing or nonpositive gauge bindings.

For component composition, we expose the same semantics as a typed software-linking IR. A `PhysicalInterfaceLink` names source and target gauges and a set of physical ports, allowing one boundary to convert depth (`L^1`), inverse depth (`L^-1`), covariance (`L^2`), and appearance (`L^0`) with one ratio. Links compose only when the intermediate ABI and typed port sets agree; inversion and identity certificates are executable. Thus preprocessing conventions, internal learned interfaces, and explicit checkpoint carriers can share one linker abstraction rather than separate project-specific normalization code.

## 4. Runtime Candidate Generation and Semantic Certification

The original system could automatically evaluate a supplied candidate set but still relied on model/source-informed candidate generation. We separate **location proposal** from **semantic proof**.

### 4.1 Mixed-dimensional input scanner

For every runtime module input under a base run and passive unit actions, we fit an integer empirical exponent independently per channel. We rank interfaces that exhibit a reliable mixture of dimensionless channels and a small number of nonzero-exponent channels. The scanner does not read `specs/*.json` or the known UnitRepair semantic port.

After one development-scene pilot, a frozen four-scene replication per architecture gives:

- DepthSplat: 4/4 rank-1 candidates in the same upsampler boundary, with one reliable nonzero channel, channel 352 at empirical `L^-1`;
- MVSplat: 4/4 rank-1 candidates at `depth_predictor.refine_unet`, with one reliable nonzero channel, channel 35 at empirical `L^-1`.

### 4.2 Structured output candidate generation

F4Splat's failure is output-side. A recursive output-tree scan under its predicted-world gauge observes Gaussian means at empirical `L^1` while four sibling attributes are reliable `L^0`: harmonics, opacities, rotations, and scales. The generator therefore proposes these siblings as possible missing `L^1` outputs in a process isolated from UnitRepair semantic contracts and without reading the target scale path. On 4/4 search-held-out replication scenes, the unchanged candidate certificate uniquely selects `scales`.

The combined automatic location-candidate result is 12/12 across three architectures. This does **not** mean UnitRepair infers arbitrary semantics. F4Splat still assumes an already declared complete postprocess method boundary, the shared candidate hypothesis is supplied as `L^1`, and repair grouping remains model-informed.

### 4.3 Fail-closed semantic certificates

A self-consistent wrong type can make an internal re-audit look closed. Each candidate must therefore pass all of:

1. exact native checkpoint identity;
2. typed re-audit closure;
3. independent physical boundary laws such as RGB `L^0`, means/depth `L^1`, or covariance `L^2`.

Zero accepted hypotheses and multiple accepted hypotheses both fail closed. Repair-closure search likewise selects only a unique inclusion-minimal accepted closure.

## 5. UnitRepair Compiler

A complete frozen learned interface `F` with input exponent `k_in` and output exponent `k_out` is wrapped by

\[
C_s[F](x)=\rho_{k_{out}}(s)F(\rho_{k_{in}}(s^{-1})x).
\]

No homogeneity assumption is made about the internal convolution, attention, activation, bias, or normalization. The critical requirement is that the wrapped boundary is a complete learned interface and that all relevant dimensionful carriers are included in the closure.

The implementation supports tensor channels, nested output paths, dimensionful function literals, and scalar attributes. It wraps named methods directly rather than relying only on PyTorch hooks because released research code may call `child.forward(...)` explicitly. At the native gauge every synthesized factor is exactly one by construction.

## 6. Experimental Design

### Models and datasets

We use released checkpoints for DepthSplat, MVSplat, F4Splat, TokenGS, and Instant-NuRec, with PF3Plat retained as a static audit only. Major breadth experiments use 99 independent physical DL3DV scenes and 94 independent ACID scenes. Repeated model/checkpoint/scale evaluations are never relabeled as independent scenes.

### Primary metamorphic action

For posed models, camera translations and length-valued near/far bounds change consistently under `s`; RGB, rotations, normalized intrinsics, and other `L^0` channels do not. F4Splat uses an internal predicted-world intervention because its cameras and geometry are produced by the model itself.

### Controls

TokenGS tests the difference between orbit closure and native checkpoint identity, and then the stronger question of whether equivariance can uniquely identify a checkpoint convention. Instant-NuRec is a positive control with an explicit `L^-1` scene-rescale carrier. Native NVS experiments test exact preservation rather than quality improvement. ACID intentionally retains the failed raw-RGB prevalence preregistration. The internal unit-ABI experiment is explicitly a **controlled integration-fault benchmark**, not evidence that the upstream repositories currently contain a meter/centimeter API bug.

## 7. Results

### 7.1 Independent-scene breadth

On DL3DV, each of DepthSplat, MVSplat, and F4Splat has 198/198 raw failures and 198/198 compiled passes at `0.5x` and `2x` over 99 independent scenes. Median rendered error falls from approximately `0.1074`, `0.0749`, and `0.0978` to `1.07e-4`, `3.90e-4`, and `0`, respectively.

On ACID, compiled correctness is 188/188 and native identity is 94/94 for all three models. The raw-RGB prevalence prediction is **negative** for the posed models: DepthSplat exceeds the frozen `0.01` threshold in 123/188 cases and MVSplat in 130/188, below the preregistered 90% gate; F4Splat is 188/188. Post-hoc typed-geometry analysis shows that low RGB drift can coexist with substantial geometry-law error, but does not relabel the preregistered RGB outcome.

### 7.2 Checkpoint and scale robustness

Five released checkpoint instances over the same 21 physical scenes and four unit scales yield 420 checkpoint×scene×scale evaluations: all 420 raw cases fail and all 420 compiled cases pass their frozen thresholds. This is robustness evidence, not 420 independent scenes.

### 7.3 Candidate generation and closure

The new unit-orbit candidate generators succeed on 12/12 search-held-out replications across three architectures. Separately, earlier prospectively frozen semantic-port evaluation recovers 12/12 supplied-candidate locations with zero wrong candidates accepted, and repair-closure selection recovers 8/8 complete closures with zero improper closures accepted. These experiments answer different questions: the new scanner generates candidate locations; the older certificate layer adjudicates semantic hypotheses and closure membership.

### 7.4 Native preservation

For DepthSplat and MVSplat, installing UnitRepair at the native gauge preserves all measured model tensors, every rendered pixel, and every per-target PSNR/SSIM value across 1008 novel GT targets per model. The absolute native quality is descriptive; no quality-improvement claim is made.

### 7.5 Internal physical-unit ABI benchmark

A frozen development protocol changes one internal physical carrier from the receiver checkpoint's meter convention to a centimeter numerical convention while leaving the external camera convention native. A whole-model scale grid is therefore a strong but mismatched baseline.

For DepthSplat, the best global-grid point still has worst reported relative error `4.55` and RGB MAE `0.196`; the local ABI link restores all reported metrics exactly. For MVSplat, the best global point has worst error `0.993` and RGB MAE `0.0677`; the local link reduces the worst reported error to `0.00724` and RGB MAE to about `1e-4`, but misses the pre-frozen `1e-5` all-metric gate.

A separately labeled post-hoc `1/8` power-of-two conversion is exact for both checkpoints. Four additional scenes per model then test robustness under replication gates fixed after the development result: DepthSplat remains exact on all four; MVSplat local worst-error ranges from about `0.0070` to `0.0089`, a `112–143x` reduction relative to the injected fault; all eight power-of-two controls are exact. The strict development-scene centimeter gate remains negative.

### 7.6 Real repository configuration compatibility

The MVSplat repository itself exposes two RE10K preprocessing conventions: its dataset default enables two-view baseline normalization and bound scaling, whereas the released RE10K experiment explicitly disables both. The override is intentional, so this is not an upstream-bug claim. It nevertheless creates a concrete compatibility surface when repository components are reused independently.

For a real RE10K sequence whose official two-view baseline is `2.00007`, applying the repository default before the released checkpoint changes the native mapping by RGB MAE `0.02522` and maximum geometry relative-L2 `0.9477`. UnitRepair restores these to `3.80e-5` and `0.001066` (about `889x` lower maximum geometry error). A second sequence is a natural negative control: its baseline is already `0.98759`, so the frozen raw `0.01` RGB material-change gate does not fire (`5.75e-4`), while UnitRepair again restores the mapping to `3.93e-5` RGB MAE. Thus recovery is 2/2 while material raw change is 1/2.

This experiment also prevents a tempting but incorrect quality story. The raw default convention happens to increase PSNR by `0.31 dB` on the first sequence while reducing SSIM; compiled outputs return to the released checkpoint's PSNR/SSIM. We therefore claim compatibility with the frozen checkpoint's physical mapping, not monotonic improvement in reconstruction quality.

We then freeze a within-sequence dose-response study before inference on 36 additional legal RE10K context pairs. Baseline deviation predicts the raw checkpoint mapping error: all 23 pairs whose baseline differs from one by at least `1.5x` exceed the raw RGB material-change gate, while all 4 pairs within `10%` of baseline one remain non-material. Absolute log-baseline deviation has Spearman correlation `0.910` with raw RGB MAE and `0.807` with maximum geometry error. UnitRepair satisfies the compiled RGB and geometry gates on all 36 pairs; among the far-baseline group the median reduction in maximum geometry error is about `993x`. A deliberately strict `1e-5` RGB gate for the simple whole-model outer adapter remains negative (`max 5.17e-5`). This negative is important: known global unit transport is already a strong baseline, so our nontrivial claim concerns hidden local/internal ABIs and their synthesis rather than global rescaling itself.

### 7.7 World-gauge conventions are ecosystem-wide

A fail-closed source audit over the six repositories already fixed by our experimental scope finds an explicit numerical world-scale convention in 6/6 pinned revisions. DepthSplat contains fixed dimensionful bounds/literals; MVSplat and PF3Plat separate dataset-default and experiment world normalizations; F4Splat contains an absolute Gaussian-size multiplier; TokenGS exposes constant/distance/bound/pointmap scene-scale modes; and Instant-NuRec explicitly links sensor-space translation, depth, flow, and Gaussian scale through `scene_rescale`. Five repositories have dynamic unit evidence in this work; PF3Plat is kept static-only. The point is not that every convention is a bug. The commonality is that **world gauge is already part of the software interface of modern feed-forward 3D systems, but each project handles it ad hoc.**

TokenGS additionally gives a direct identifiability counterexample. Its released latent checkpoint uses mean-camera normalization with constant scene scale `0.15`, while the same repository implements homogeneous `distance` and `bound` canonicalizers. In a protocol frozen before any bound-mode inference, both alternatives satisfy RGB/means/scales scale-orbit gates on **84/84 cases each**. Yet all three native pairings—constant vs distance, constant vs bound, and distance vs bound—differ materially on **21/21 scenes**. Distance and bound are not near-duplicates: their scale factors differ by at least `2.005x` on every scene, and their native RGB rel-L2 difference has median `0.209`. Thus equivariance closure is **non-identifying**: it can reject an inconsistent representation law, but cannot by itself select the numerical ABI intended by a frozen checkpoint.

## 8. Discussion

The evidence supports a narrower but stronger claim than “3D reconstruction needs units equivariance.” The released models already contain projective computations that behave correctly under unit changes; failures concentrate at learned residuals, absolute representation parameters, and dimensionful literals. This suggests that physical correctness is often an **interface property** rather than a reason to redesign the entire architecture.

The candidate-generation results also change the annotation story. The original system required humans to supply small candidate location sets. Runtime unit orbits now generate useful locations across three architectures, including both input-channel and structured-output cases. Scaling behavior alone is not a semantic proof. We therefore jointly synthesize location and integer physical exponent by crossing runtime-generated locations with a finite `L^k` hypothesis space and requiring exact native identity, typed closure, and independent physical boundary laws. This now succeeds prospectively on **12/12 task-held-out scenes over 280 blind hypotheses across three architectures and three interface forms**. F4Splat uniquely recovers `scales : L^1` on 4/4 scenes (100 hypotheses). DepthSplat independently recovers `gaussian_regressor` channel 3 as `L^1` on 4/4 (60), even though the selected channel's raw unit orbit fits `L^2` on all four scenes; empirical orbit fitting is therefore not semantic typing. MVSplat goes further: from only a broad `depth_predictor` scope, separate answer-free generators propose a mixed input neighborhood and all compact direct-child output heads, and a 30-hypothesis residual-interface search jointly recovers `refine_unet` channel 35, `to_disparity` channel 0, shared `L^-1`, and their atomic learned closure on 4/4 scenes (120 hypotheses). On every MVSplat scene, the wrong output-channel-1 `L^-1` interface is also typed-closed under its own contract but fails independent RGB/depth/means/covariance laws. Thus neither observed orbit nor typed self-consistency is a semantic oracle. We then remove the supplied target-module path for the tested DepthSplat interface: a full-runtime, name-agnostic module ranker proposes a frozen top five; local channel neighborhoods crossed with five exponents give 70 hypotheses per scene; and 4/4 additional task-held-out scenes rank `gaussian_regressor` first and uniquely recover `gaussian_regressor/arg0/ch3:L^1` (280 complete hypotheses). This is the first prospective step in the current system from a human-delimited learned scope toward whole-model physical-interface discovery.

Physical unit ABIs expose a deployment-facing distinction. When one entire scene is merely described in another known global unit, outer conjugation is sufficient. When independently frozen components exchange a typed carrier in different numerical conventions, the conversion belongs at that internal ABI. This is analogous to a software linking problem: shape and dtype compatibility are insufficient when a numerical convention is part of the hidden contract.

The TokenGS control sharpens this point further. Metamorphic equivariance is not an oracle for representation choice: multiple incompatible canonical gauges can satisfy the same group law. A repair system therefore needs a second criterion—here, exact checkpoint-native identity plus independently certified physical semantics—to identify a compatible ABI rather than merely an equivariant one.

## 9. Limitations

The real MVSplat default-versus-released configuration study reduces, but does not eliminate, the ecological-validity limitation of the injected internal ABI benchmark. It demonstrates a naturally existing configuration compatibility surface, a preregistered 36-pair dose-response, and convention-dependent mapping/quality degradation. However, those 36 pairs come from only **two independent RE10K sequences**, so they are mechanism-level repeated measures rather than 36 independent scenes. We still do not claim that the injected meter/centimeter fault occurs upstream. Genuinely cross-repository robotics/AR/SLAM-to-reconstruction compositions and more independent natural sequences would strengthen the deployment claim further.

Automatic synthesis is not universal. DepthSplat/MVSplat input scans and F4Splat output-attribute scans are replicated, and prospective joint synthesis spans F4Splat structured output, DepthSplat mixed input, and MVSplat paired residual input/output interfaces. The new whole-model DepthSplat study removes the supplied target-module path for one learned input and prospectively recovers module/channel/type on 4/4 scenes, but previously validated surrounding contracts remain fixed and the sparse-histogram proposal signature has not been established as universal. MVSplat still receives a broad `depth_predictor` scope, the residual structural relation `k_input == k_output`, and a validated projective literal. Scalar attributes/dimensionful literals are not yet generated end-to-end. Trace-bracket CEGIS separately removes manual repair grouping from already-typed traces. General whole-program scope discovery, scalar/literal discovery, and unconstrained source semantics therefore remain open rather than hidden assumptions.

The MVSplat centimeter result also exposes numerical sensitivity: mathematically inverse unit conversions need not cancel bitwise in FP32, and a downstream network can amplify small round-trip errors. The exact power-of-two control diagnoses this behavior but does not erase the failed strict centimeter gate.

Finally, PF3Plat remains static-only in the current evidence because a released checkpoint/runtime was not available locally during this extension. It is not counted as a fourth dynamic repair architecture.

## 10. Conclusion

UnitRepair3D treats physical units as an executable interface contract for frozen 3D reconstruction. The key boundary is not global unit transport, which has a simple black-box baseline when the ratio and outer types are known. The useful problem is local: discovering where learned components acquire physical numerical conventions, certifying and synthesizing those semantics without circularity, preserving released checkpoints at their native convention, and linking internal components when their unit ABIs differ. Across released models and large scene cohorts, the resulting audit/compiler closes systematic unit-law failures; prospective joint synthesis succeeds on **12/12 held-out scenes across three architectures and three interface forms**, with MVSplat jointly recovering learned input/output locations, shared type, and atomic residual closure from a broad scope; and prospective trace-bracket CEGIS closes 8/8 already-typed held-out traces. The broader evidence suggests a systems direction: replace project-specific world-gauge normalization code with auditable physical ABIs whose contracts can be discovered, checked, linked, and synthesized across frozen components. A prospective whole-model DepthSplat search now removes one supplied target-module path and closes 4/4 additional task-held-out scenes, narrowing the remaining challenge to generalizing whole-model discovery beyond that interface, automating scalar/literal and structural-relation discovery, and obtaining stronger naturally composed deployment evidence.

## Verified Related-Work Identifiers to Convert to BibTeX

The canonical metadata should be fetched when the final LaTeX bibliography is assembled; existence was verified before this draft.

- arXiv:2204.00887 — Dimensionless machine learning: Imposing exact units equivariance
- arXiv:2210.09136 — SA4U: Practical Static Analysis for Unit Type Error Detection
- arXiv:1807.07643 — Physical-type correctness in scientific Python
- arXiv:1806.09224 — Cyber-Physical Specification Mismatches
- arXiv:2607.25988 — Generator-Aligned Representation Interfaces for Diagnostic Soft Equivariance
- arXiv:2507.04354 — Improving Deep Learning Framework Testing with Model-Level Metamorphic Testing
- arXiv:2103.03376 — DeepLocalize: Fault Localization for Deep Neural Networks
- arXiv:2104.04413 — Provable Repair of Deep Neural Networks
- arXiv:2606.08205 — Empowering Feed-Forward Reconstruction Models with Metric Scale via Satellite Images
