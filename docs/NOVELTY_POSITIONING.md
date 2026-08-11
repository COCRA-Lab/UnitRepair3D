# Novelty positioning for UnitRepair3D / physical unit ABIs

This note is intentionally written as a **claim boundary**, not as a list of papers to cite decoratively. Every arXiv identifier below was re-verified with the ARIS `verify_papers.py` helper in `refs/verified_novelty_abi.json` before this note was added.

## Claims that are not available to us

UnitRepair3D should **not** claim any of the following as new:

- exact units equivariance as a machine-learning principle;
- dimensional analysis or physical type checking;
- automatic detection of physical-unit errors in software;
- dynamic specification-mismatch detection;
- generic neural-network fault localization or repair;
- metamorphic testing of neural/software systems;
- generic representation-interface equivariance diagnostics;
- scene-scale canonicalization or metric-scale estimation.

The paper should be stronger, not weaker, for stating these exclusions explicitly.

## Closest prior-work families

| Prior family | Verified example | What it already establishes | Consequence for our positioning |
|---|---|---|---|
| Exact units-equivariant ML | Villar et al., *Dimensionless machine learning: Imposing exact units equivariance*, arXiv:2204.00887 | Units changes can be represented as a group action; dimensional analysis can construct dimensionless representations that make learning exactly units-equivariant. | The group action and global conjugation/canonicalization idea are not the contribution. Our frozen-checkpoint work must be about diagnosis, local interfaces, native preservation, and component composition. |
| Automatic unit-error detection in software | Taylor et al., *SA4U: Practical Static Analysis for Unit Type Error Detection*, arXiv:2210.09136 | Unit types can be inferred/detected in real unmanned-aircraft firmware using simulation traces and protocol definitions, without developer annotations, and used to detect unit bugs. | We cannot claim the first annotation-free unit-error detector or the first trace-based unit inference. Our scanner is narrower: it uses a controlled passive-unit orbit to generate candidate **learned tensor interfaces/channels**, and it does not relabel empirical exponents as semantic types. |
| Physical-type correctness | Foster & Tregeagle, *Physical-type correctness in scientific Python*, arXiv:1807.07643 | Unit compatibility alone can be semantically insufficient; kind-of-quantity / physical type matters. | The distinction between dimensional consistency and semantic physical meaning is prior art and supports our decision to require independent semantic/boundary certificates. |
| Cyber-physical specification mismatch | Nguyen et al., *Cyber-Physical Specification Mismatches*, arXiv:1806.09224 | Dynamic traces can expose unstated assumptions and mismatches between software and physical components. | “Component assumptions can mismatch” is not novel. The targeted delta is the frozen learned-interface unit ABI, its group law, and native-preserving neural repair/linking. |
| Representation-interface equivariance diagnostics | Li & Cheng, *Generator-Aligned Representation Interfaces for Diagnostic Soft Equivariance*, arXiv:2607.25988 | A representation-level interface can expose transformation generators to generic backbones, and a frozen-checkpoint diagnostic can measure prescribed representation relations. | “Interface-level equivariance diagnosis” is no longer a safe generic novelty claim. Our distinction must be physical unit types, internal heterogeneous-unit component ABIs, exact local conversions, and frozen 3D reconstruction evidence. |
| Model-level metamorphic testing | Mu et al., *Improving Deep Learning Framework Testing with Model-Level Metamorphic Testing*, arXiv:2507.04354 | Metamorphic relations can test complex multi-interface DL framework behavior without a conventional oracle. | Metamorphic testing itself is not new; our scientific object is a specific passive physical-unit action and typed learned-interface localization/repair. |
| DNN fault localization | Wardat et al., *DeepLocalize: Fault Localization for Deep Neural Networks*, arXiv:2103.03376 | Runtime/training traces can localize faulty layers in DNN applications. | “Runtime localization of a neural bug” is not enough. UnitTrace/scanning must be sold through the physical transformation law and the fact that the candidate is an ABI boundary, not generic numerical anomaly detection. |
| DNN repair | Sotoudeh & Thakur, *Provable Repair of Deep Neural Networks*, arXiv:2104.04413 | Neural networks can be repaired against formal specifications, including provable minimal repair under their assumptions. | Generic “repairing a frozen neural network” is prior art. UnitRepair does not edit weights: it compiles physical representation conversions that are identity at the checkpoint's native convention. |
| Metric scale for feed-forward reconstruction | *Empowering Feed-Forward Reconstruction Models with Metric Scale via Satellite Images*, arXiv:2606.08205 | Feed-forward reconstruction can be augmented to recover absolute metric scale from an external reference. | Metric-scale recovery and passive numerical unit correctness are different problems. UnitRepair must not claim to estimate metric scale. |

## The strongest obvious-baseline objection

For a **known global** unit ratio at a fully typed outer API, there is a trivial exact solution for any deterministic frozen map:

\[
C_s[F](x)=\rho_{out}(s)F(\rho_{in}(s^{-1})x).
\]

Therefore the paper should never imply that internal UnitRepair machinery is required merely to transport a known global external unit action. That construction is a baseline and a useful audit oracle.

The nontrivial problem begins when the unit mismatch is **internal** or **heterogeneous**: one physical carrier crosses a component boundary in a different numeric unit while the outer API and other carriers remain native. `method/PHYSICAL_UNIT_ABI.md` gives a counterexample showing that whole-pipeline global conjugation is not a universal repair of such an internal mismatch.

## Defensible technical delta after the 2026-08-11 extension

The strongest version of the contribution is the following combination, not any individual ingredient:

1. **Physical-unit metamorphic audit of frozen feed-forward 3D reconstruction.** It identifies concrete learned and literal interfaces where equivalent unit representations produce physically inconsistent frozen outputs.
2. **Contract-free runtime candidate generation for mixed-dimensional learned inputs.** Runtime unit-orbit candidate generators recover the target location on 12/12 frozen search-held-out replications across three architectures: mixed-dimensional input interface/channels for DepthSplat/MVSplat and structured output attributes for F4Splat, with candidate generation isolated from UnitRepair semantic contracts and without reading the target semantic location.
3. **Semantic fail-closed certification rather than “empirical exponent = physical type.”** Candidate generation and semantic acceptance remain separate. This is important given the physical-type prior art above. DepthSplat makes the distinction executable: the selected anomaly fits empirical `L^2` on 4/4 prospective scenes while independent physical laws uniquely certify semantic `L^1`.
4. **Prospective joint physical-contract/interface synthesis.** Across F4Splat structured outputs, DepthSplat mixed inputs, and an MVSplat paired residual input/output interface, answer-free runners succeed on **12/12 task-held-out scenes over 280 blind hypotheses**. The MVSplat variant starts from a broad predictor scope rather than an exact learned boundary and jointly recovers input location, output location, shared `L^-1`, and atomic learned closure. A typed-closed but physically wrong output interface is rejected on 4/4 scenes, showing typed self-consistency is not a semantic oracle either.
5. **Prospective removal of one supplied module path.** On four task-held-out DepthSplat scenes, a whole-model name-agnostic runtime ranker followed by local channel generation and five `L^k` hypotheses ranks the target module first on 4/4 and uniquely recovers `gaussian_regressor/arg0/ch3:L^1` from **280 complete hypotheses**, while every candidate remains native exact. This is evidence for whole-model proposal + semantic certification on one interface, not arbitrary source understanding.
6. **Native-preserving interface compiler.** Sparse semantic contracts compile to local reference/current representations while leaving the released checkpoint function exactly unchanged at its native gauge.
7. **Physical unit ABI linking for heterogeneous frozen-component composition.** Different internal interfaces may use different numeric length units; a local typed linker repairs the internal boundary rather than pretending a single external scene scale explains the mismatch.
8. **A negative numerical result is part of the method boundary.** Under a centimeter/meter MVSplat interface conversion, the strict single-scene `1e-5` gate fails even though local linking is far better than the global-grid baseline. A separate power-of-two diagnostic is exact and is reported only as a numerical explanation, not as a relabeled success.

## Remaining novelty risk

The main remaining risk is **problem significance**, not algebra. The internal meter/centimeter benchmark deliberately injects a realistic integration-fault class rather than documenting a naturally occurring meter/centimeter bug in the upstream repositories. A reviewer may regard this as a systems-style stress test unless the paper makes clear why frozen learned 3D components are actually composed across coordinate/unit conventions in deployment.

The second risk is **scope**, but it has narrowed again. Candidate generation has 12/12 replication across three architectures and two location forms, and joint synthesis reaches **12/12 scenes / 280 hypotheses across three architectures and three forms**. A separate prospective DepthSplat study now removes the supplied target-module path: whole-model ranking + local channel generation + type search recovers `gaussian_regressor/arg0/ch3:L^1` on 4/4 task-held-out scenes from 280 complete hypotheses. The two semantic controls still matter: DepthSplat's raw orbit predicts `L^2` while the certificate selects `L^1`, and a wrong MVSplat output interface is typed-closed but physically rejected. The remaining manual assumptions are now *generalization* of whole-model scope discovery beyond this DepthSplat interface, structural relations/surrounding contracts, and scalar/literal candidates; the MVSplat paired experiment still supplies the broad `depth_predictor` scope and a validated projective literal. Unconstrained source semantics remain open. Repair grouping is additionally automated from already-typed traces via prospective trace-bracket CEGIS.

## Recommended headline

Prefer a headline in the form:

> **Executable physical interfaces for discovering, synthesizing, and linking frozen 3D reconstruction components across unit conventions**

rather than:

> **Making 3D reconstruction unit-equivariant**

The former survives the strongest prior-art and trivial-global-conjugation objections; the latter does not.
