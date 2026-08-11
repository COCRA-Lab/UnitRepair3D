# Physical Unit ABIs: the nontrivial boundary of UnitRepair3D

## Why the problem must be stated more carefully

A known *global* passive change of length unit is not, by itself, a difficult
repair problem. Let a deterministic frozen map `F` have typed external input
and output representations `rho_in(s)` and `rho_out(s)`. If the unit ratio `s`
is known at the outer API, then the black-box conjugate

\[
C_s[F](x)=\rho_{out}(s)F(\rho_{in}(s^{-1})x)
\]

is equivariant for **any** deterministic `F`. This requires no diagnosis of the
internal network. Consequently, UnitRepair3D does not claim novelty for the
fact that a known global unit action can be transported through a frozen model.
The large DL3DV/ACID passive-unit studies are useful as *metamorphic audits* of
released checkpoints and as controlled evidence about where unit assumptions
enter, not as proof that outer black-box conjugation is impossible.

The nontrivial deployment problem is a **physical unit ABI mismatch**: a typed
quantity crosses an internal software/model boundary in the numeric convention
of a source component while the receiving frozen component was calibrated in a
different reference unit. External camera/image semantics can remain unchanged.
This occurs naturally when frozen components, geometry libraries, depth
providers, robotics stacks, or checkpoints are composed independently.

## Proposition 1: outer conjugation cannot generally remove an internal ABI mismatch

Let `T_r` be a unit-ABI conversion error on an `L^k` internal carrier,

\[
T_r(z)=r^kz,\qquad r\ne1.
\]

Consider the simplest typed pipeline `G_r = I \circ T_r \circ I`, where both
surrounding components are identity maps. Applying any global outer unit
conjugation gives

\[
\rho_k(s) G_r(\rho_k(s^{-1})x)
= s^k r^k s^{-k}x
= r^kx.
\]

The internal error is invariant to the global compensation scale `s`. Thus no
choice of whole-pipeline unit action removes even this elementary internal ABI
fault. More complicated frozen components can make a particular global scale
accidentally reduce one observable, but there is no universal global repair.

This proposition is intentionally modest: it is a counterexample to a universal
"just rescale the whole model" argument for *internal* unit faults. It does not
say global canonicalization is useless. Global canonicalization is exactly the
right solution when the only mismatch is at the external boundary.

## Proposition 2: a typed local ABI link is exact in real arithmetic

If numeric tensor `x_s` represents a physical quantity of length exponent `k`
in source unit `u_s`, then the same physical quantity in target unit `u_t` is

\[
x_t=x_s (u_s/u_t)^k.
\]

`src.unit_abi.link_tensor_units` implements this law. It is a software ABI
conversion, not a learned correction. `UnitGaugeRegistry` and
`install_multigauge_repair` additionally allow different compiled frozen
interfaces to use different current/reference ratios instead of forcing one
global gauge callback.

The implementation fails closed on missing/nonpositive local gauge bindings and
keeps the original single-gauge UnitRepair API unchanged.

## Contract-free runtime candidate generation

The second limitation of the original pipeline was candidate generation: a
human supplied a small set of semantic interface locations and the executable
selector chose among them. `experiments/untyped_interface_scan.py` removes the
candidate-list requirement for an important class of learned interfaces.

The scanner:

1. does **not** read `specs/*.json` or UnitRepair semantic contracts;
2. records tensor inputs to runtime modules under a passive unit orbit;
3. fits an integer empirical `L^k` exponent independently per channel;
4. ranks interfaces containing a clean mixture of reliable `L^0` and nonzero
   channels;
5. emits candidates only. Empirical scaling is not relabeled as semantic type.

A protocol frozen after one development-scene pilot selected four physical
DL3DV scenes outside the original 21-scene cohort and outside all prior
semantic-port/closure-search scenes. On all eight DepthSplat/MVSplat model/scene searches:

- **DepthSplat 4/4:** rank 1 is
  `depth_predictor.upsampler.concat_projects.1`, with exactly one reliable
  nonzero channel, channel 352 at empirical `L^-1`;
- **MVSplat 4/4:** rank 1 is `depth_predictor.refine_unet`, with exactly one
  reliable nonzero channel, channel 35 at empirical `L^-1`.

These are the neighborhoods/channels implicated independently by the earlier
semantic UnitTrace studies. A separate F4Splat output-tree scanner, frozen after
a structure-only pilot, automatically generates the four reliable `L^0` Gaussian
sibling attributes `{harmonics, opacities, rotations, scales}` without reading
the semantic scale path. On 4/4 search-held-out replication scenes the unchanged
native/typed/RGB certificate uniquely selects `scales` under a shared `L^1`
hypothesis. Thus the current candidate-generation evidence is 12/12 searches
across three architectures and two location forms.

Machine evidence: `results/unit_abi_extension_summary.json` and the blind
`results/untyped_interface_scan_*_blind*.json` / F4 output-candidate artifacts.

## Joint location + physical-type synthesis

Candidate generation alone does not assign semantic physical type. The stronger
F4Splat protocol in `experiments/f4splat_joint_contract_synthesis_protocol.json`
therefore withholds **both** the target output attribute and its integer length
exponent. A process-isolated runtime generator supplies every reliable direct
Gaussian tensor attribute, while the evaluator crosses those locations with
`k in {-2,-1,0,1,2}` and applies exact native identity, typed closure, rendered
RGB `L^0`, and Gaussian-means `L^1` laws.

The generated location set is `{harmonics, means, opacities, rotations, scales}`,
so the frozen Cartesian product contains 25 hypotheses. Exactly one is
accepted: **`scales : L^1`**; all 24 alternatives are rejected. The evaluator
does not expose the expected target to the runner, and the candidate-generation
subprocess does not import UnitRepair semantic contracts.

A separately committed prospective replication freezes four task-held-out
scenes from four distinct DL3DV chunks before joint evaluation. The GPU runner
reads an answer-free protocol; the expected `scales : L^1` outcome exists only
in a separate preregistration. All **4/4** searches independently recover the
same unique contract after evaluating 25 hypotheses each (**100 total**), with
exact native identity for every candidate and no semantic-answer leakage.

The same synthesis principle is also prospectively tested on a **mixed learned
input** in DepthSplat. A process-isolated runtime generator proposes sibling
channels `{2,3,4}` at the declared Gaussian-regressor input, and the evaluator
crosses them with the same five integer exponents. Four task-held-out scenes
therefore evaluate 15 hypotheses each (60 total) without exposing the expected
answer. All **4/4** uniquely select **`ch3 : L^1`**, every candidate preserves
native identity, and the selected typed/RGB certificate passes. Crucially, the
raw anomaly channel fits empirical **`L^2` on all four scenes**; independent
physical laws nevertheless select semantic `L^1`. Runtime scaling behavior is
therefore useful for generating hypotheses but is not itself semantic typing.

MVSplat then tests a stronger **paired residual-interface** form. The prospective
runner receives only the broad `depth_predictor` scope, a structural residual
relation `k_input == k_output`, five shared integer exponents, and one already-
validated non-target projective literal. A process-isolated direct-child input
scanner generates the top mixed-dimensional interface and sibling channels;
a separate structural generator enumerates every compact direct-child output
head and every channel. Neither generator reads the expected learned location,
exponent, source `repair_group`, or expected closure, and the GPU runner never
reads the separate expected-result preregistration.

On four task-held-out scenes, the complete generated grid contains 30 hypotheses
per scene. All **4/4** uniquely select
`depth_predictor.refine_unet ch35 -> depth_predictor.to_disparity ch0 : L^-1`,
including the atomic learned residual closure. Every one of the 120 candidates
is checkpoint-native exact. A useful identifiability control also replicates:
on **4/4** scenes, the wrong `to_disparity` channel-1 interface at the same
`L^-1` exponent is typed-closed under its own contract but fails independent
RGB/depth/means/covariance laws. Thus typed self-consistency, like empirical
orbit fitting, is not a semantic oracle.

Together, F4Splat output synthesis, DepthSplat input synthesis, and MVSplat
paired residual synthesis provide **12/12 prospective recoveries across three
architectures and three interface forms**, with **280 blind hypotheses**
evaluated. This is executable **contract/interface synthesis inside supplied
learned scopes**, not arbitrary whole-program semantic inference. MVSplat no
longer receives the exact learned input/output boundary or repair grouping, but
the broad predictor scope and fixed projective literal remain supplied. Machine
evidence:
`results/f4splat_joint_contract_synthesis.json`,
`results/f4splat_joint_contract_replication_summary.json`,
`results/depthsplat_joint_input_contract_synthesis.json`,
`results/depthsplat_joint_input_replication_summary.json`, and
`results/mvsplat_joint_residual_replication_summary.json`.

## Prospective whole-model module -> channel -> type synthesis

The next DepthSplat experiment removes the supplied target-module path for one
previously validated learned input. `experiments/untyped_boundary_anomaly_scan.py`
observes the **full runtime module graph** and scores each tensor-input boundary
using only a sparse empirical-exponent histogram: a strong dominant channel
behavior plus a small dissenting set is treated as a candidate signal. Module
names, semantic contracts, the expected channel, and the expected exponent are
not used for ranking. The frozen protocol keeps the first five positive
deduplicated module candidates, generates the maximum-`L^0`-residual channel
and immediate siblings within each, and crosses every generated location with
`k in {-2,-1,0,1,2}`.

A public protocol/expected-result preregistration precedes inference on four
task-held-out DL3DV scenes from distinct chunks. In the preregistration parent
state, all four scenes had zero references in targeted semantic/location/closure/
joint/boundary-ranking artifacts; prior use in the broad DL3DV-99 prevalence
study was allowed. Results are **4/4**: `gaussian_regressor` is whole-model rank
1 on every scene, 14 module/channel locations are generated per scene, all 70
location-by-exponent hypotheses are evaluated, and the unique accepted contract
is `gaussian_regressor|arg0|ch3|L^1`. Thus the prospective study evaluates **280
complete hypotheses**, every candidate is native exact, and every wrong
hypothesis is rejected.

This removes a supplied *module path* for this tested interface, but it is not a
universal whole-program result. Previously validated surrounding contracts remain
fixed, the scanner's sparse-histogram signature need not characterize every
physical interface, and scalar/literal carriers remain outside this synthesis.
Machine evidence: `results/depthsplat_whole_module_joint_summary.json`.

## Counterexample-guided repair-closure synthesis

The original closure study enumerated a supplied finite grouping space. The
stronger `trace-bracket` path removes that requirement for the tested already-
typed DepthSplat/MVSplat traces. `src/trace_bracket.py` uses only execution order
and typed audit outcomes: the earliest failed typed output is bracketed with the
nearest preceding reliable dimensionful typed input(s), and the attached
semantic contracts are added atomically. Ambiguity, missing upstream input,
unknown contracts, no progress, and iteration-budget exhaustion all fail
closed.

The rule was first developed by an explicitly retrospective replay and committed
separately. A later public protocol then froze eight search-held-out scene/model
runs **before model inference**. Every prospective search starts from zero
learned contracts, reads neither `repair_group` labels nor an expected final
closure, and never enumerates all subsets. Results:

- **DepthSplat 4/4:** two CEGIS brackets, contract-count trajectory `0 -> 1 -> 3`;
- **MVSplat 4/4:** one bracket, trajectory `0 -> 2`;
- **8/8:** exact native identity, typed closure, and frozen RGB/depth/means/
  covariance boundary certificates all pass.

This establishes automatic repair grouping/partition synthesis for these
**already-typed** execution traces. It does not replace location/type discovery;
the joint F4Splat experiment and runtime scanners address that separate proof
obligation. Machine evidence: `results/trace_bracket_cegis_summary.json`.

## Real-checkpoint internal ABI fault benchmark

`experiments/internal_unit_abi_fault_protocol.json` freezes a meter/centimeter
internal API mismatch on one new DL3DV scene without modifying checkpoint
weights. The external camera input remains in its native convention. A frozen
grid of whole-model external scales is compared against a local typed ABI link.

### DepthSplat

A source API exposes the Gaussian regressor's metric-depth channel numerically
in centimeters while the frozen regressor remains in its meter convention.
The best whole-model scale on the frozen grid still has RGB MAE `0.1963` and
relative errors `4.47 / 4.55 / 2.66` for depth / means / covariance. The local
centimeter-to-meter ABI link restores every reported tensor/render metric
exactly to zero on this run.

### MVSplat

The coarse-disparity channel is exposed under the centimeter length unit while
the frozen refiner remains in its meter convention. The best global grid point
is the unchanged external scale `1.0`, with RGB MAE `0.0677` and relative errors
`0.656 / 0.674 / 0.993`. The local link reduces them to approximately
`9.98e-5 / 0.00272 / 0.00280 / 0.00724`.

The pre-frozen local acceptance gate was `<=1e-5` on all metrics, so **this
centimeter/meter MVSplat result is negative and remains negative**.

A post-hoc numerical diagnostic uses the power-of-two unit ratio `1/8`, whose
forward/inverse FP32 multiplications are exactly representable. Under that
control, both real checkpoints return exactly zero on all four metrics. This
isolates the centimeter residual to finite-precision unit round-trip
amplification in this test; the diagnostic does not replace the failed
centimeter gate.

## Novelty boundary

The defensible contribution is therefore not "units equivariance is new" and
not "global scene normalization is new." Prior work already gives general
units-equivariant learning via dimensionless representations, and scientific
software has long studied unit/type correctness. The targeted contribution is
the combination of:

- metamorphic unit-orbit auditing of frozen feed-forward 3D reconstruction;
- runtime localization of mixed-dimensional learned interfaces, including a
  contract-free candidate generator;
- executable location-by-type contract synthesis inside learned boundaries, plus a prospective DepthSplat whole-model module-to-channel-to-type synthesis that removes one supplied target-module path, and counterexample-guided repair-closure synthesis on already-typed traces;
- executable physical contracts and fail-closed semantic certificates;
- minimal/native-preserving repair of released checkpoints when a global gauge
  is the deployment action; and
- explicit physical unit ABI linking for internal heterogeneous-unit component
  composition, where outer global conjugation is not a universal repair.

This framing should be falsified against the closest 2025--2026 work before any
paper claims "first" or "novel."

## Current limitations

- Automatic candidate generation is replicated across three architectures and two location forms. Prospective joint synthesis spans F4Splat structured output, DepthSplat mixed input, and MVSplat paired residual input/output interfaces. A separate DepthSplat prospective whole-model study removes the supplied target-module path and recovers the tested module/channel/type on 4/4 scenes from 280 complete hypotheses. This does not establish universal scope discovery: MVSplat still receives a broad predictor scope in its paired study, surrounding contracts remain fixed in the whole-model DepthSplat experiment, and arbitrary source semantics are not solved.
- Trace-bracket CEGIS removes supplied grouping/subset enumeration on tested already-typed DepthSplat/MVSplat traces, and the MVSplat paired study synthesizes one atomic learned closure together with its locations/type. An end-to-end arbitrary-architecture pipeline that connects whole-model scope discovery, scalar/literal carriers, semantic relations, grouping, and repair without model-specific assumptions is still not established.
- The internal ABI benchmark injects a realistic class of integration fault; it
  does **not** claim the upstream repositories currently exchange centimeters
  and meters incorrectly.
- The MVSplat centimeter conversion exposes non-negligible numerical
  amplification and fails the strict frozen `1e-5` gate.
- PF3Plat remains static-only until its released checkpoint/runtime is available
  locally; it must not be counted as a dynamic fourth repair architecture.
- A known, single global unit action at a fully typed outer API remains solvable
  by black-box conjugation and should always be included as a baseline.
