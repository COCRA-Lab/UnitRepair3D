# Dimensional Computation-Graph Audit

**Date:** 2026-08-09
**Scope:** dimensional audits and non-invasive runtime probes of checked-out feed-forward 3D reconstruction baselines. Third-party source trees are not modified; repairs are applied by wrappers/hooks in this research repository.

## 1. Audit rule

Assign each tensor a length exponent `k` such that, under a positive numerical change of world unit `x -> s x`, the tensor must transform as `z -> s^k z`.

| Quantity | Exponent |
|---|---:|
| RGB, opacity, probability, normalized visual feature, rotation | 0 |
| camera translation, metric depth, Gaussian mean / standard deviation | +1 |
| inverse depth / disparity | -1 |
| Gaussian covariance | +2 |

An addition is physically typed only when both operands have the same exponent. A learned function whose output is later added to an `L^k` tensor must itself be forced to produce `L^k`, or must operate in a dimensionless/canonical unit. Concatenating dimensional values with `L^0` visual features is not automatically wrong, but an ordinary neural block acting on the concatenation is not guaranteed to preserve the required unit action.

## 2. DepthSplat

### 2.1 Projective matching path: PASS

The plane-sweep/cost-volume geometry uses relative camera transforms and depth candidates. A direct `7x` world-scale probe changes the projected warp only at numerical precision (`~1e-6` max, `~1e-8` mean). Intermediate match probabilities are likewise nearly invariant. The low-resolution inverse-depth estimate obeys the expected `L^-1` law to roughly `1e-5` relative error after undoing the scale.

Interpretation: the dominant unit failure is **not** caused by the underlying projective geometry.

### 2.2 DPT inverse-depth residual: FAIL

Static site:

`third_party/depthsplat/src/model/encoder/unimatch/mv_unimatch.py`

The coarse estimate `depth` is inverse depth (`L^-1`). The final stage predicts

```python
residual_depth = self.upsampler(..., depth=depth)
depth = (depth_bilinear + residual_depth).clamp(...)
```

The ordinary DPT head has no structural requirement that `residual_depth` transform as `L^-1`.

Dynamic evidence:

- match-probability scale drift: about `1e-4`;
- low-resolution inverse depth after the analytically expected rescaling: about `1.8e-5` relative L2;
- DPT residual after expected rescaling: about `0.23` at `0.8x`, `0.29` at `1.25x`, `0.72` at `0.3x`, and `2.33` at `3x`;
- replacing only the learned residual by zero reduces depth scale GCG to about `1.3e-5` over the tested scales.

Verdict: **causally confirmed dimensional leakage**.

### 2.3 Metric depth mixed into Gaussian regressor: RISK / REPAIR INTERFACE

Static site:

`third_party/depthsplat/src/model/encoder/encoder_depthsplat.py`

The Gaussian regressor receives a concatenation containing RGB/features/match probability (`L^0`) and metric depth (`L^1`):

```python
concat = torch.cat((image, depth, match_prob, features), dim=1)
out = self.gaussian_regressor(concat)
```

An ordinary convolutional regressor does not know the transformation law of the depth channel. The zero-shot unit wrapper therefore expresses this channel in the checkpoint's reference unit before the learned regressor.

Verdict: **not by itself proof of failure, but a dimensional boundary that must be normalized or typed**.

### 2.4 Gaussian mean: PASS conditional on depth

Static site:

`third_party/depthsplat/src/model/encoder/common/gaussian_adapter.py`

```python
means = origins + directions * depths[..., None]
```

With camera origin and metric depth both in `L^1`, the mean follows `L^1`. After eliminating the DPT residual leak, measured Gaussian-mean GCG falls close to numerical precision.

### 2.5 Gaussian scale / covariance: FAIL

The adapter obtains Gaussian scale from a dimensionless raw neural output through a fixed numerical softplus/clamp and immediately uses it as a world length:

```python
scales = torch.clamp(F.softplus(scales - 4.), ...)
covariances = build_covariance(scales, rotations)
```

There is no multiplicative `L^1` carrier. A direct structural probe under a `5x` change of world unit observes means scaling by about `5x` but covariance extent remaining about `1x` instead of the required `25x` covariance law.

Verdict: **independent confirmed dimensional leakage**.

### 2.6 DepthSplat zero-shot repair

For the released DL3DV checkpoint, the native near/far convention is `0.5 / 200`. An explicit dimensional carrier can be formed from either the inverse-depth span

`q = 1/near - 1/far` (`L^-1`)

or, as a simpler ablation, the near bound itself (`L^1`). Relative to the native checkpoint convention, the wrapper canonicalizes only the dimensional learned interfaces and restores outputs with their proper exponent. At native gauge the factor is exactly one, so the wrapper is exactly identity.

For the complete mild-scale matrix (2 scenes x 2/4/6 views x 0.8/1.25):

| Output | Vanilla median GCG | Near-carrier median GCG | Median reduction |
|---|---:|---:|---:|
| depth | 0.8546 | 4.889e-4 | 2180x |
| Gaussian means | 0.9028 | 5.009e-4 | 2112x |
| covariance | 1.0849 | 1.635e-3 | 554x |

The near-carrier wrapper has exactly zero intervention drift on the native input because its native factor is exactly one.

## 3. MVSplat

### 3.1 Projective / coarse disparity path: structurally compatible

MVSplat builds a cost volume over disparity/depth candidates and obtains coarse disparity as an expectation. This path has the expected projective cancellation under a consistent world-unit reparameterization.

### 3.2 Learned disparity residual: FAIL / dimensional-risk site

Static site:

`third_party/mvsplat/src/model/encoder/costvolume/depth_predictor_multiview.py`

```python
delta_disps = self.to_disparity(refine_out)
fine_disps = (fullres_disps + delta_disps).clamp(...)
```

`fullres_disps` is `L^-1`, while the unrestricted neural head has no exact `L^-1` law. This is the same dimensional pattern as the DepthSplat DPT residual, although the architecture and numerical floor differ.

Dynamic dimensional-wrapper experiments reduce MVSplat's scale-specific GCG to approximately its independently measured pure-translation numerical floor across two scenes, 2/4/6 context views, and `0.3/0.8/1.25/3.0` scale changes.

### 3.3 Gaussian scale / covariance: PASS

Static site:

`third_party/mvsplat/src/model/encoder/common/gaussian_adapter.py`

MVSplat constructs a dimensionless scale fraction and explicitly multiplies by metric depth:

```python
scales = scale_min + (scale_max - scale_min) * scales.sigmoid()
multiplier = self.get_scale_multiplier(intrinsics, pixel_size)
scales = scales * depths[..., None] * multiplier[..., None]
```

Thus Gaussian standard deviation carries `L^1`; covariance built from it carries `L^2`. The direct adapter probe confirms the expected covariance scaling.

### 3.4 Preprocessing note

The dataset default configuration contains `make_baseline_1: true`, but the official MVSplat experiment YAMLs for RE10K, ACID and DTU explicitly override it to `false`. Therefore the official model cannot be described as solving units equivariance by always normalizing the camera baseline to one.

### 3.5 Dimensionful warp clamp: FAIL at extreme unit changes

Static site:

`third_party/mvsplat/src/model/encoder/costvolume/depth_predictor_multiview.py`

The projective warp clamps camera-space `Z` with a fixed

```python
clamp_min_depth = 1e-3
```

`Z` carries `L^1`, so this epsilon also needs `L^1`. After the learned disparity interface is repaired, the fixed clamp becomes the dominant unit-specific failure at `0.001x`: all-target render consistency falls to about `30.96 dB / 0.869 SSIM`. Scaling the clamp by the current length unit restores it to about `59.05 dB / 0.999676`, the architecture's ordinary numerical-consistency regime.

DepthSplat contains the same fixed `1e-3` projective-depth clamp and exhibits the same causal pattern: `43.68 -> 65.72 dB` at `0.001x` after the dimensional epsilon fix.

Verdict: **confirmed cross-codebase dimensional leakage in a hard-coded numerical constant**.

## 4. TokenGS (third dynamic architecture)

Checked-out commit: `b16269c500a8894cda342bc9cf406e31169541e3`.

TokenGS provides an important control because its released latent DL3DV 2-view evaluation preset explicitly uses `camera_normalization_method=mean_cam` with `camera_scale_method=constant`, while the same repository already implements alternative `distance`, `bound`, and `pointmap` scale canonicalizations.

### 4.1 Released constant-scale convention: large Unit-GCG

Using the released `eval_dl3dv_latent_2view_ssim` checkpoint/configuration and reproducing its image/camera preprocessing, an equivalent external rescaling of camera translations produces substantial primitive-space drift. Across two official DL3DV scenes and scales `0.8/1.25`, median relative-L2 GCG is:

| Primitive channel | Constant-mode median GCG |
|---|---:|
| Gaussian means | `0.3570` |
| Gaussian scales | `0.3425` |
| opacity | `0.5188` |
| Gaussian RGB | `0.1961` |

Common translation is essentially removed by mean-camera normalization (roughly `1e-5` numerical drift), so the measured failure is specifically tied to the positive scale gauge.

### 4.2 Repository `distance` canonicalization: invariance but not checkpoint identity

TokenGS already contains a deterministic distance normalization:

```python
dist = max(norm(c2ws[:num_input_views, :3, 3] - c2ws[0:1, :3, 3]), ...)
final_scene_scale = scene_scale / dist
```

Under the same scale probe, this existing mode reduces median internal GCG to approximately:

- means: `6.0e-6`;
- scales: `9.6e-6`;
- opacity: `2.0e-5`;
- RGB primitive coefficients: `5.6e-6`.

However, changing the native released input from `constant` to `distance` is **not** an identity-preserving retrofit: the median native intervention drift across the two scenes is about `0.58` for means, `0.57` for scales, `0.70` for opacity and `0.33` for RGB coefficients.

This independently reproduces the key distinction discovered with DepthSplat: a deterministic canonical gauge can make an architecture invariant while simultaneously moving a frozen checkpoint far outside the numeric convention on which it was trained.

Tracked data: `results/tokengs_gcg_scene0_2v.jsonl`, `results/tokengs_gcg_scene1_2v.jsonl`, and `results/tokengs_gcg_summary.json`.

### 4.3 Novelty consequence

TokenGS makes any broad claim that "scene-scale canonicalization for feed-forward 3DGS is new" untenable. The defensible UnitGauge3D delta is instead the **dimensional computation-graph audit, Unit-GCG diagnosis, and identity-preserving interface repair of a frozen model's existing convention**. TokenGS is therefore both a third-model validation and an important negative prior/control for the original SoftGauge method claim.

## 5. F4Splat (pose-free internal-gauge dynamic control)

Released Hub checkpoint locally verified:

- variant: `re10k_dl3dv_2view`;
- checkpoint size: 4,771,611,976 bytes;
- SHA256: `5cc72e14667b0a1723731a1edbf187702c87f7bce6d02882068b90ba37a63441`;
- instantiated model: 1.193B parameters.

F4Splat predicts its own cameras and 3D points, so an external posed-camera scale probe is not the right intervention. Instead, the audit rescales the frozen backbone's predicted 3D point geometry and predicted camera translations together at the backbone-to-Gaussian boundary, leaving all image/visual/appearance features unchanged.

### 5.1 Predicted geometry: PASS under the intervention

Measured Gaussian means and interpolated target-camera translations transform exactly as `L^1`. Opacity and spherical-harmonic appearance remain exactly `L^0` in the probe.

### 5.2 Gaussian scale head: FAIL

Static site:

`third_party/f4splat/src/model/encoder/encoder_f4splat.py`

The Gaussian standard deviation is produced as

```python
gs_scales = 0.001 * F.softplus(gs_scales)
gs_scales = gs_scales.clamp_max(0.3)
```

The raw head is independent of the intervened 3D unit, and neither fixed constant carries an explicit scene length. Therefore the resulting scale remains numerically fixed while the backbone world is rescaled.

Dynamic evidence across two scenes and `s={0.25,0.5,2,4}`:

- means GCG after undo: exactly `0`;
- opacity/harmonics GCG: exactly `0`;
- raw Gaussian-scale relative-L2 after undo: exactly `|1/s-1|`;
- raw scale-invariant render readout: mean `13.42 dB`, range `8.16–19.43 dB`;
- multiplying only final Gaussian scales by `s` gives exactly zero scale GCG and mean render consistency `118.88 dB` (metric cap 120 dB), mean image MAE `2.89e-8`.

This is an internal representation-gauge test, not an external-camera benchmark or GT-quality claim. It demonstrates that absolute Gaussian representation units can leak in a pose-free architecture even when the upstream predicted 3D geometry transforms correctly.

Tracked data: `results/f4splat_internal_unit_gcg_summary.json`.

**Historical renderer note for the early mechanistic audit:** a fresh primitive-only rerun on both scenes at `s={0.5,2}` exactly reproduces the causal primitive result (means/opacity/harmonics gap `0`, raw scale gap `1.0/0.5`, repaired scale gap `0`). The current server rasterizer extension is API-incompatible with the F4Splat fork (`projmatrix_raw` mismatch), so the older render rows above are retained as prior Stage-0 artifacts while the newly rerun primitive evidence is renderer-independent. Fresh files: `results/f4splat_internal_gcg_scene0_2v.jsonl`, `results/f4splat_internal_gcg_scene1_2v.jsonl`.

## 6. PF3plat (pose-free residual-risk candidate, static audit only)

Checked-out commit: `ec4d1b294a3b9d54ed2123019214eed736858660`.

This third architecture is useful because it predicts geometry/poses rather than assuming all poses are given. The current evidence here is **static only**; no PF3plat checkpoint GCG is claimed yet.

### 6.1 Monocular metric depth + learned shift: dimensional-risk site

Static site:

`third_party/pf3plat/src/model/encoder/encoder_costvolume.py`

PF3plat obtains metric depth from UniDepth and later applies

```python
_, shift = self.get_scaleshift(scale_shift, h, w)
depths = (depths + shift).clamp(near, far)
```

`depths` is `L^1`. Unless the learned `shift` is explicitly tied to an `L^1` carrier or predicted in a canonical unit, this has the same typed-residual pattern seen dynamically in the other two models.

### 6.2 Pose translation + learned pose delta: new dimensional-risk site

The pose refinement packs rotation and raw translation into one pose code and then performs

```python
pred_pose = pred_pose_enc[:, 1:] + delta_pred_pose_enc[:, 1:] * self.gamma
```

The translation components of `pred_pose_enc` are `L^1`; the unrestricted learned pose delta has no declared length exponent. This is a qualitatively new target for Unit-GCG: a pose-free model can leak the world unit through **camera translation refinement**, not only through scene depth.

### 6.3 Gaussian scale: structurally unit-aware

PF3plat's Gaussian adapter follows the MVSplat pattern and multiplies its dimensionless scale fraction by metric depth before building covariance. This supplies the required `L^1` carrier for standard deviation and therefore the expected `L^2` covariance law, conditional on the upstream depth being correctly typed.

### 6.4 Dataset preprocessing: explicit baseline normalization exists

PF3plat's dataset path can normalize camera translation by a selected-view baseline and optionally scale near/far consistently (`baseline_scale_bounds`). This is a legitimate gauge-fixing convention, but it does not by itself prove that the learned metric-depth shift or learned pose-translation delta is unit-equivariant outside that convention.

**Decision:** PF3plat is the preferred third dynamic baseline once its released checkpoint/runtime is available. Until then, these sites are hypotheses generated by the audit, not empirical failures.

## 7. Cross-model pattern

The recurring failure mode is not "bad camera geometry." It is an **architecture--units contract violation at learned interfaces**:

1. a geometric module produces a correctly typed quantity such as inverse depth;
2. an unrestricted neural block sees that dimensional value together with ordinary features;
3. the block emits a residual or representation that is subsequently treated as if it had a physical exponent;
4. a fixed training coordinate convention hides the violation in-distribution;
5. an equivalent change of numerical world unit exposes a large Gauge Consistency Gap.

The current dynamic evidence separates three recurring dimensional failure classes:

1. **Learned typed residuals:** an unrestricted network predicts a value later treated as `L^k` (DepthSplat inverse-depth residual; MVSplat disparity refinement).
2. **Absolute representation parameters:** a dimensionless head output is converted through fixed numerics and immediately treated as a world length (DepthSplat Gaussian scale; F4Splat Gaussian scale).
3. **Dimensionful hard constants:** a fixed epsilon/clamp is applied to an `L^k` operand without transforming with the unit (the independent `1e-3` camera-depth clamps in DepthSplat and MVSplat).

MVSplat supplies a useful structural positive control: its Gaussian scale is explicitly proportional to metric depth and therefore carries the correct `L^1` factor. TokenGS supplies a convention control: deterministic normalization can produce invariance but still violate frozen-checkpoint identity if the checkpoint was trained under another numeric convention.

## 8. Design rule for UnitGauge3D

The current method should be presented as a small type discipline rather than a new monolithic architecture:

- annotate geometric tensors by length exponent;
- keep projective / dimensionless computation in `L^0` whenever possible;
- before an unrestricted learned block, express dimensional channels in a declared canonical/reference unit;
- after the block, restore dimensional outputs with the declared exponent;
- never add tensors with incompatible or undeclared exponents;
- type numerical constants too: epsilons, clamps, thresholds and priors acting on `L^k` values must carry the same exponent or be evaluated in reference units;
- use Unit-GCG transformations as an executable test of the contract.

If an explicit gauge carrier is available (camera bounds, a known preprocessing scale, a supplied scalar unit token), use it. If no carrier is available, a homogeneous set statistic or a learned gauge fixer may establish a **convention**, but it must not be described as recovering physical metric scale.

## 9. Audit limitations

- This audit establishes concrete failures in the tested released checkpoints and code paths; it does not claim all 3D reconstruction models violate units equivariance.
- The earliest mechanistic probes in this audit used two DL3DV scenes. Later frozen extensions in `docs/RESULTS.md` supersede that breadth limitation with 99 independent DL3DV scenes and 94 ACID scenes; the two-scene rows here remain mechanism-localization evidence rather than the prevalence estimate.
- Exact units-equivariant machine learning is established prior art; the research contribution must be the 3D reconstruction diagnosis, benchmark, typed repair and empirical consequences.
- The all-target DepthSplat and MVSplat image-space protocols have now been freshly reproduced in the current `.venv`, including an extended `1e-3` to `1e3` unit stress test. F4Splat's official default `gsplat` CUDA extension cannot compile on this server because the CUDA toolkit is unavailable, so its dynamic image result uses a covariance rasterization readout built on the already-working `diff_gaussian_rasterization` API. The F4 image numbers are therefore a gauge-consistency diagnostic, not an official-renderer quality benchmark.
