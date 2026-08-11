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
across three architectures and two location forms. Semantic typing, complete
method-boundary discovery for structured outputs, and repair grouping remain
non-automatic.

Machine evidence: `results/unit_abi_extension_summary.json` and the eight
`results/untyped_interface_scan_*_blind*.json` files.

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
- executable physical contracts and fail-closed semantic certificates;
- minimal/native-preserving repair of released checkpoints when a global gauge
  is the deployment action; and
- explicit physical unit ABI linking for internal heterogeneous-unit component
  composition, where outer global conjugation is not a universal repair.

This framing should be falsified against the closest 2025--2026 work before any
paper claims "first" or "novel."

## Current limitations

- Automatic candidate generation is replicated across three architectures and two location forms, but it still generates candidates rather than complete semantic contracts. F4Splat output-attribute generation assumes an already-declared complete postprocess interface.
- The internal ABI benchmark injects a realistic class of integration fault; it
  does **not** claim the upstream repositories currently exchange centimeters
  and meters incorrectly.
- The MVSplat centimeter conversion exposes non-negligible numerical
  amplification and fails the strict frozen `1e-5` gate.
- PF3Plat remains static-only until its released checkpoint/runtime is available
  locally; it must not be counted as a dynamic fourth repair architecture.
- A known, single global unit action at a fully typed outer API remains solvable
  by black-box conjugation and should always be included as a baseline.
