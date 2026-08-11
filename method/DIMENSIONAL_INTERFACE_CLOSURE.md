# Dimensional Interface Closure

## Scope

This note states the algebra implemented by `src/unit_repair.py`.  It does **not**
claim that an arbitrary neural network is internally dimensionally homogeneous,
or that physical units can be inferred from tensors without semantic contracts.
The object being closed is a *complete frozen learned interface* whose physical
input/output ports are declared by sparse `L^k` contracts.

Throughout, `s>0` denotes a passive change of length unit / world scale:
a physical quantity with length exponent `k` changes numerical representation as

\[
  \rho_k(s)x = s^k x.
\]

The implementation stores `a=s^{-1}`, the current/reference inverse-length
ratio.

## Proposition 1: Exact native identity

Let `F` be any deterministic frozen map between declared typed ports.  No
assumption is made about its internal operations: it may contain bias terms,
ReLU/tanh/GELU, convolutions, attention, normalization, or arbitrary mixtures.
For a single input port of exponent `k_in` and output port of exponent `k_out`,
define the closed interface

\[
  C_s[F](x)
  = \rho_{k_{out}}(s)\,F\!\left(\rho_{k_{in}}(s^{-1})x\right).
\]

For structured interfaces, apply the corresponding representation independently
to every declared port/channel/path.

At the checkpoint's native gauge, `s=1`, every representation factor is one:

\[
  C_1[F](x)=F(x).
\]

This is an algebraic identity, not a numerical approximation.  In UnitRepair,
input contracts compile to multiplication by `a^k` before `F`, output contracts
to `a^{-k}` after `F`; both are elided to multiplication by one when `a=1`.

## Proposition 2: Declared interface equivariance for arbitrary frozen F

For any reference input `x`,

\[
  C_s[F](\rho_{k_{in}}(s)x)
  = \rho_{k_{out}}(s) F(x).
\]

Proof is direct substitution:

\[
\begin{aligned}
C_s[F](\rho_{k_{in}}(s)x)
&= \rho_{k_{out}}(s)
   F\!\left(\rho_{k_{in}}(s^{-1})\rho_{k_{in}}(s)x\right) \\
&= \rho_{k_{out}}(s)F(x).
\end{aligned}
\]

Crucially, the proof never assumes `F(sx)=sF(x)`.  UnitRepair works precisely by
presenting the frozen map with its native numerical representation and restoring
the declared physical representation only at the complete interface boundary.

## Proposition 3: Closure under composition

Consider a deterministic pipeline whose dimensionful learned-interface
boundaries are all closed as above, while the intervening geometric operations
already obey their declared dimensional laws.  If every dimensionful carrier
crossing a learned interface is included in the contract frontier, then the
composition is equivariant under the passive length action.

The proof is induction over the ordered interface/geometry graph: each closed
learned interface maps correctly transformed typed inputs to correctly
transformed typed outputs by Proposition 2; each dimensionally valid geometric
operator preserves the induction invariant.

This is why `UnitTrace` searches for the first failed typed frontier and why an
incomplete repair may intentionally fix one carrier while leaving a downstream
carrier broken.  For example, the DepthSplat first-leak intervention repairs
inverse depth but leaves Gaussian covariance inconsistent until the second
contract group is closed.

## Executable correspondence

| Mathematical object | Code object |
| --- | --- |
| typed exponent `k` | `ChannelRule.exponent`, `AttributeRule.exponent`, `OutputPathRule.exponent` |
| complete learned map `F` | `ModuleContract(module_path, method_name)` |
| input `rho_k(s^-1)` | `convert_tensor(..., to_reference=True)` |
| output `rho_k(s)` | `convert_tensor(..., to_reference=False)` |
| native identity certificate | `RepairPlan.identity_certificate()` |
| interface closure compiler | `synthesize_plan` + `install_repair` |
| first failed typed frontier | `ContractPortTracer` + `first_failing_typed_port` |
| causal group selection | `failing_repair_groups` / `select_contracts_for_first_leak` |

`install_repair` wraps the named method itself, rather than relying only on
PyTorch hooks, so released code that explicitly invokes `child.forward(...)`
still lies inside the declared interface boundary.

## Executable type derivation and fail-closed semantic validation

The algebra above assumes that a declared port really has the intended physical
meaning.  Internal typed closure alone cannot prove that assumption: a wrong
semantic exponent can be made self-consistent by compiling the same wrong
conversion.  The current implementation therefore separates **where the
physical port is** from **what exponent it carries**, and adds two independent
layers around the compiler.

First, `src/physical_type_graph.py` represents length types as integer unknowns
`k` in `L^k` and propagates ordinary physical constraints:

- equality/addition require equal exponents;
- multiplication adds exponents;
- division subtracts exponents;
- inversion negates the exponent;
- integer powers multiply the exponent.

The declarative files `specs/{depthsplat,mvsplat,f4splat}.json` are now the
single source of truth for both these physical relations and the semantic
interface locations. `src/contract_spec.py` solves the type graph and compiles
module paths, channel slices, structured output paths, and dimensionful literals
into the same generic `ModuleContract` objects used by UnitTrace/UnitRepair.
MVSplat channel positions are resolved from model attributes such as
`cfg.depth_unet_feat_dim` and `cfg.gaussians_per_pixel`, rather than frozen into
the adapter. The JSON files store type *names/relations* and never store compiled
`exponent`, `power_of_a`, or repair-factor fields. `src/reconstruction_type_constraints.py`
exposes the resolved type dictionaries for tests/reporting.

For example, `metric_depth=L^1` implies
`inverse_depth=L^-1`; additive inverse-depth/disparity residuals inherit the
same exponent; `Gaussian scale=L^1` implies `covariance=L^2`.  The solver is
conservative: an unanchored component remains unresolved and contradictory
constraints are rejected rather than guessed through.

Second, when an exponent is deliberately withheld, it can be treated as an
**executable contract hypothesis**.  The real F4Splat and MVSplat searches
enumerate `k in {-2,-1,0,1,2}` and accept a type only when exactly one candidate
passes all of:

1. exact native checkpoint identity;
2. empirical typed re-audit closure;
3. independent end-to-end physical boundary laws such as rendered RGB `L^0`,
   metric depth / Gaussian means `L^1`, and covariance `L^2`.

The two tested F4Splat scenes uniquely recover Gaussian scale `L^1`; the two
tested MVSplat scenes uniquely recover the learned disparity-refiner type
`L^-1`.  Zero accepted candidates and multiple accepted candidates both fail
closed. In these **baseline exponent-hypothesis experiments**, the semantic
port/path is still supplied by the model adapter. A later F4Splat joint-synthesis
protocol removes that particular location assumption *inside a declared complete
postprocess boundary*: a contract-free runtime generator supplies five output
locations, the evaluator crosses them with the five integer exponents, and
exactly one of 25 hypotheses (`scales : L^1`) passes. This is still **not**
arbitrary semantic discovery from Python source because the complete method
boundary and external physical laws remain supplied.

A real F4Splat mutation control makes the distinction observable.  Correct
`L^1` is accepted, while a missing scale contract and wrong `L^0`/`L^2`
contracts are rejected on two real scenes even though all three wrong variants
can make the internal typed re-audit report zero failed ports.  Their rendered
RGB boundary law remains materially wrong, so `src/repair_validation.py`
rejects the repair.

Machine evidence:

- `results/physical_type_constraint_summary.json`;
- `results/contract_spec_summary.json`;
- `results/f4splat_contract_hypothesis_search_scene{0,1}.json`;
- `results/mvsplat_contract_hypothesis_search_scene{0,1}_2v.json`;
- `results/f4splat_contract_robustness_scene{0,1}.json`;
- `results/f4splat_joint_contract_synthesis.json`;
- `results/trace_bracket_cegis_summary.json`.

## Falsifiable assumptions and non-claims

1. **Semantic physical meaning and a trustworthy search scope are required.**
   UnitRepair does not infer from arbitrary Python alone that an unconstrained
   tensor is depth, inverse depth, covariance, or Gaussian scale. Runtime orbit
   scanners can generate locations, and the F4Splat joint study can select both
   location and integer exponent inside a declared complete method boundary,
   but arbitrary whole-program boundary/semantic discovery is not claimed.
2. **The boundary must be complete.** Wrapping only an internal linear/conv layer
   while leaving a following non-homogeneous activation outside invalidates the
   proposition for the intended learned map.
3. **All relevant carriers must be closed for whole-pipeline equivariance.** A
   first-leak repair is a causal intervention, not automatically a complete
   pipeline repair. Prospectively frozen trace-bracket CEGIS synthesizes the
   complete learned closure on 8/8 tested already-typed DepthSplat/MVSplat runs,
   but this is evidence for that trace structure rather than a universal graph
   partition theorem.
4. **Deterministic geometry must itself implement the stated unit action.** A
   hidden absolute clamp, rasterizer literal, or external convention is another
   typed boundary/literal and must be declared if it becomes active.
5. **Native identity is stronger than generic scene normalization.** A
   canonicalizer can create scale consistency while changing `F` at `s=1`;
   UnitRepair's compiled factors are exactly one at `s=1`.
6. **This is not a claim of novel group theory or units equivariance.** The
   methodological claim is the use of executable dimensional contracts to
   diagnose and compile native-identity repairs for frozen feed-forward 3D
   reconstructors, with causal verification at real learned interfaces.

## Machine tests

`tests/test_unit_repair.py` exercises the propositions on an arbitrary biased
`Conv2d -> tanh` interface, mixed dimensionless / inverse-length channels,
nested structured Gaussian outputs, and direct `child.forward()` calls.
`tests/test_physical_type_graph.py`, `tests/test_contract_spec.py`,
`tests/test_reconstruction_type_constraints.py`, and `tests/test_repair_validation.py`
cover declarative-spec compilation/dynamic slice resolution, conservative exponent propagation,
contradiction/unresolved fail-closed behavior, live-contract correspondence,
and semantic-certificate rejection. The real-network compiler validation and
fixed-scene metamorphic experiments are separately verified by
`experiments/verify_headline_claims.py`.
