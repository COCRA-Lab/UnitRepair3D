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

## Falsifiable assumptions and non-claims

1. **Semantic types are required.** UnitRepair does not infer that a tensor is
   depth, inverse depth, covariance, or Gaussian scale from values alone.
2. **The boundary must be complete.** Wrapping only an internal linear/conv layer
   while leaving a following non-homogeneous activation outside invalidates the
   proposition for the intended learned map.
3. **All relevant carriers must be closed for whole-pipeline equivariance.** A
   first-leak repair is a causal intervention, not automatically a complete
   pipeline repair.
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
nested structured Gaussian outputs, and direct `child.forward()` calls.  The
real-network compiler validation and fixed-scene metamorphic experiments are
separately verified by `experiments/verify_headline_claims.py`.
