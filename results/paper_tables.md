# UnitRepair3D — verifier-generated paper tables

Generated only after strict verifier **55/55 PASS**.

> Counting note: independent physical scenes and repeated model/checkpoint/scale evaluations are reported separately. DL3DV contributes 99 independent scenes and ACID contributes 94 independent scenes; repeated unit actions do not create new scenes.

## Table 1 — Independent-scene breadth across two datasets

| Dataset | Released model/checkpoint | Independent scenes | Scene-scale cases | Raw threshold failures | Compiled successes | Native exact scenes | Median raw metric | Median compiled metric | Frozen raw-prevalence gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DL3DV | DepthSplat | 99 | 198 | 198/198 | 198/198 | — | 0.107390 | 1.069e-04 | PASS |
| DL3DV | MVSplat | 99 | 198 | 198/198 | 198/198 | — | 0.074942 | 3.901e-04 | PASS |
| DL3DV | F4Splat | 99 | 198 | 198/198 | 198/198 | — | 0.097829 | 0 | PASS |
| ACID | DepthSplat-RE10K | 94 | 188 | 123/188 | 188/188 | 94/94 | 0.014228 | 1.833e-05 | FAIL |
| ACID | MVSplat-RE10K | 94 | 188 | 130/188 | 188/188 | 94/94 | 0.013844 | 2.305e-05 | FAIL |
| ACID | F4Splat-RE10K | 94 | 188 | 188/188 | 188/188 | 94/94 | 0.066775 | 0 | PASS |

ACID is intentionally not forced to an all-green story: the frozen posed-model raw-RGB prevalence gate fails for DepthSplat and MVSplat, while compiled correctness is 188/188 and measured native identity is 94/94 for each. F4Splat passes both raw-prevalence and compiled criteria. The 20 frozen ACID chunks are byte/SHA-identical to the author-released `lhmd/acid_torch` objects.

## Table 2 — Passive-unit correctness across released checkpoints

| Released checkpoint | Cases | Raw RGB fail | Compiled pass | Median RGB MAE raw | Median RGB MAE compiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| DepthSplat-DL3DV | 84 | 84/84 | 84/84 | 0.121320 | 7.858e-05 |
| MVSplat-DL3DV | 84 | 84/84 | 84/84 | 0.085950 | 2.697e-04 |
| F4Splat-RE10K | 84 | 84/84 | 84/84 | 0.133543 | 0 |
| DepthSplat-RE10K | 84 | 84/84 | 84/84 | 0.079804 | 6.209e-05 |
| MVSplat-RE10K | 84 | 84/84 | 84/84 | 0.071166 | 9.891e-05 |
| **Aggregate** | **420** | **420/420** | **420/420** | — | — |

## Table 3 — Explicit checkpoint-unit carrier positive control

| Instant-NuRec PA-front | Result |
| --- | ---: |
| Strict released-checkpoint load | PASS |
| Native output identity | exact |
| Compiled typed-carrier unit scales | 4/4 |
| Manual typed action = compiler | tensor-exact |
| Declarative scalar conversions | 1 |

Instant-NuRec is an explicit-carrier positive control, not another UnitRepair bug-repair success: its released `scene_rescale` already exposes the necessary inverse-length carrier. The real-checkpoint OOD probe checks physical metamorphic correctness, not reconstruction quality.

## Table 4 — Normalization/native-identity boundary control

| TokenGS fixed-21 control | Pass count | Effect size |
| --- | ---: | ---: |
| Released constant mode fails passive-unit RGB | 84/84 | median RGB rel-L2 0.320044 |
| Distance canonicalization closes RGB | 84/84 | median RGB rel-L2 1.781e-04 |
| Distance canonicalization changes native mapping | 21/21 | median RGB rel-L2 0.263646 |
| Bound canonicalization closes RGB | 84/84 | median RGB rel-L2 1.662e-04 |
| Bound canonicalization changes released native mapping | 21/21 | median RGB rel-L2 0.209757 |
| Distance and bound disagree at native scene | 21/21 | median RGB rel-L2 0.209017 |

## Table 5 — Executable physical typing

| Model | Quantity | Derived type |
| --- | --- | ---: |
| DepthSplat | `gaussian_covariance` | `L^2` |
| DepthSplat | `gaussian_scale` | `L^1` |
| DepthSplat | `inverse_depth` | `L^-1` |
| DepthSplat | `inverse_depth_residual` | `L^-1` |
| DepthSplat | `metric_depth` | `L^1` |
| DepthSplat | `projective_min_z` | `L^1` |
| DepthSplat | `refined_inverse_depth` | `L^-1` |
| MVSplat | `coarse_disparity` | `L^-1` |
| MVSplat | `delta_disparity` | `L^-1` |
| MVSplat | `metric_depth` | `L^1` |
| MVSplat | `projective_min_z` | `L^1` |
| MVSplat | `refined_disparity` | `L^-1` |
| F4Splat | `gaussian_mean` | `L^1` |
| F4Splat | `gaussian_scale` | `L^1` |
| InstantNuRec | `inverse_world_length` | `L^-1` |

Executable unknown-exponent recovery:

- F4Splat Gaussian scale: scene0 `L^1`, scene1 `L^1`; only accepted hypothesis in each run.
- MVSplat learned disparity refiner: scene0 `L^-1`, scene1 `L^-1`; only accepted hypothesis in each run.
- F4Splat mutation control: correct L1 accepted; missing-scale, L0, and L2 rejected on both scenes despite typed re-audit closure for the wrong variants.


Current declarative burden across four typed adapters: 4 anchors, 13 symbolic relations, 12 semantic attachments, 19 derived physical types, and 0 explicit compiled-factor fields.

The legacy semantic-port candidate sets remain model/source-informed. Separately, runtime unit-orbit candidate generation replicates across three architectures. Prospective joint synthesis now spans three architectures/forms: F4Splat structured output, DepthSplat mixed input, and MVSplat paired residual input/output from a broad predictor scope (12/12 scenes, 280 blind hypotheses total). DepthSplat shows empirical orbit fitting is not semantic typing (raw L^2 versus certified L^1 on 4/4); MVSplat shows typed closure is not a semantic oracle (a wrong output interface is typed-closed but physically rejected on 4/4) and synthesizes the atomic learned residual closure. Prospective trace-bracket CEGIS separately removes supplied repair-group labels/subset enumeration on tested already-typed DepthSplat/MVSplat traces. Broad-scope discovery, arbitrary source semantics, and scalar/literal discovery remain nonzero-annotation.

## Table 6 — Prospectively replicated semantic-port location selection

| Architecture | Location form | New physical scenes | Unique correct selections | Wrong candidates accepted | All candidates native exact | Correct-candidate max RGB MAE |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| DepthSplat | input channel slice | 4 | 4/4 | 0 | yes | 1.584e-04 |
| MVSplat | input channel slice | 4 | 4/4 | 0 | yes | 0.001752 |
| F4Splat | output path | 4 | 4/4 | 0 | yes | 2.470e-07 |
| **Aggregate** | — | **12** | **12/12** | **0** | **yes** | — |

All location candidates share the preregistered physical exponent within each architecture; only the semantic location changes. The 12 scenes are distinct from the earlier single held-out port-search demonstrations.

## Table 7 — Prospectively replicated repair closure-set selection

| Architecture | Candidate closure space | New physical scenes | Correct closure recoveries | Improper candidates accepted | All candidates native exact |
| --- | --- | ---: | ---: | ---: | --- |
| DepthSplat | all 8 subsets of 3 learned groups | 4 | 4/4 | 0 | yes |
| MVSplat | none / input / output / both | 4 | 4/4 | 0 | yes |
| **Aggregate** | — | **8** | **8/8** | **0** | **yes** |

The search varies only closure membership among already-typed, already-located learned interfaces; projective literals stay correct in every candidate. Candidate grouping/partition generation in this earlier experiment is model-informed, while subset enumeration, certificate evaluation, and inclusion-minimal closure selection are generic and fail closed on ambiguity.

## Table 7b — Prospective counterexample-guided closure synthesis

| Architecture | Search-held-out scenes | Start state | Closure synthesis | Iterations | Native/typed/boundary certificate |
| --- | ---: | --- | --- | --- | --- |
| DepthSplat | 4 | zero learned contracts | trace bracket; no `repair_group`, expected closure, or subset enumeration | [2, 2, 2, 2] | 4/4 pass |
| MVSplat | 4 | zero learned contracts | trace bracket; no `repair_group`, expected closure, or subset enumeration | [1, 1, 1, 1] | 4/4 pass |
| **Aggregate** | **8** | — | — | — | **8/8 closed** |

The trace-bracket rule was committed after an explicitly retrospective algorithm replay and then prospectively frozen before these eight runs. Acceptance is certificate closure itself; no expected final contract set is stored or read by the runner.

## Table 8 — Standard native NVS quality preserved exactly

| Model | Novel GT targets | Raw PSNR mean | Compiled PSNR mean | Raw SSIM mean | Compiled SSIM mean | Max pixel diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DepthSplat | 1008 | 21.048 | 21.048 | 0.7256 | 0.7256 | 0 |
| MVSplat | 1008 | 16.252 | 16.252 | 0.4755 | 0.4755 | 0 |

Across 2016 non-context target images per mode (4032 paired renders), every raw-native/compiler-native rendered pixel and every per-target PSNR/SSIM value is exactly equal. Absolute quality is descriptive; UnitRepair does not claim native NVS improvement. LPIPS is not part of this frozen gate because a complete locally frozen VGG16 weight was unavailable on the host.

## Table 9 — Native-gauge runtime sanity check

| Model | Raw median (ms) | Compiled median (ms) | Delta (ms) | Delta (%) |
| --- | ---: | ---: | ---: | ---: |
| depthsplat | 56.461 | 57.308 | +0.847 | +1.50% |
| mvsplat | 58.651 | 59.122 | +0.470 | +0.80% |
| f4splat | 134.051 | 133.876 | -0.175 | -0.13% |

The F4Splat negative delta is timing noise, not a speedup claim. The timing study is a descriptive single-scene sanity check, not an architecture-wide upper bound.

## Table 10 — Contract-free runtime interface candidate generation

| Model | Location form | Replication searches | Candidate success | Generated location detail | Target semantic location read? |
| --- | --- | ---: | ---: | --- | --- |
| DepthSplat | input channel | 4 | 4/4 | channel 352, empirical `L^-1` | no |
| MVSplat | input channel | 4 | 4/4 | channel 35, empirical `L^-1` | no |
| F4Splat | output attribute | 4 | 4/4 | four generated siblings; certificate uniquely selects `scales` | no |
| **Aggregate** | — | **12** | **12/12** | — | **no** |

Candidate generation does not read the target semantic location. Empirical unit orbits generate location hypotheses; the next table tests whether a finite location-by-type hypothesis space can be resolved executably.

## Table 10b — Joint location + physical-type synthesis across interface forms

| Model | Interface form | Generated locations | Exponents | Development hypotheses | Unique accepted | Prospective replication | Orbit-only diagnostic |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| F4Splat | structured output attribute | 5 | 5 | 25 | `scales|L^1` | 4/4, 100 hypotheses | empirical orbit generates candidates; independent laws select semantics |
| DepthSplat | mixed input channel | 3 | 5 | 15 | `ch3|L^1` | 4/4, 60 hypotheses | raw anomaly fits L^2 on 4/4; certificate selects L^1 |
| MVSplat | paired residual input/output inside broad `depth_predictor` scope | 3 input channels × 2 output channels | 5 shared exponents | 30 | `in:depth_predictor.refine_unet:ch35|out:depth_predictor.to_disparity:ch0|L^-1` | 4/4, 120 hypotheses | typed-closed wrong output interface rejected by physical laws on 4/4 |
| DepthSplat whole-model | full runtime model -> mixed input | 14 generated module/channel locations | 5 exponents | 70/scene | `gaussian_regressor|arg0|ch3|L^1` | 4/4, 280 hypotheses | target module rank <= 1 on all scenes; supplied target module path removed |

The three cross-architecture prospective studies hide the expected target from execution and preserve native identity for every candidate. F4Splat tests a structured output boundary; DepthSplat tests a mixed learned input and shows why empirical orbit fitting is not semantic typing; MVSplat starts from only a broad `depth_predictor` scope and jointly synthesizes learned input/output locations, shared exponent, and atomic residual closure. The additional DepthSplat whole-model study removes the supplied target module path for one interface: a full-runtime top-five proposal plus local channel/type search recovers the same semantic contract on 4/4 scenes from 280 hypotheses. This remains scoped because surrounding contracts are fixed.

## Table 11 — Internal unit-ABI mismatch versus global compensation

| Model | Best global scale | Best-global max error | Local cm/m max error | Frozen cm/m `1e-5` gate | Binary-exact local control |
| --- | ---: | ---: | ---: | --- | --- |
| DepthSplat | 4.0 | 4.551264 | 0 | PASS | exact |
| MVSplat | 1.0 | 0.992798 | 0.007243 | FAIL | exact |

The MVSplat centimeter/meter gate is intentionally negative. The separately labeled power-of-two diagnostic is exact on both checkpoints and diagnoses finite-precision round-trip amplification; it does not relabel the centimeter result.

## Table 12 — Real repository configuration ABI

| Real RE10K sequence | Official context baseline | Raw default→official RGB MAE | Compiled→official RGB MAE | Raw geometry max rel-L2 | Compiled geometry max rel-L2 | Frozen raw material gate | Raw PSNR Δ | Raw SSIM Δ |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 000c3ab189999a83 | 2.000072 | 0.025221 | 3.798e-05 | 0.947701 | 0.001066 | PASS | +0.3113 | -0.003927 |
| 6ca4076fadf3200e | 0.987590 | 5.750e-04 | 3.927e-05 | 0.016007 | 2.214e-04 | FAIL | +0.0031 | -0.000088 |

The upstream released experiment intentionally disables the repository dataset default, so this table is a configuration-compatibility study rather than an upstream-bug claim. Compiler recovery is 2/2 while the frozen raw material-change gate is 1/2. GT quality is descriptive and non-monotonic.

## Table 12b — Repository-default preprocessing dose response

| Evidence | Count / value | Frozen outcome |
| --- | ---: | --- |
| Independent RE10K sequences | 2 | repeated-measures mechanism study |
| Legal context pairs | 36 | never counted as independent scenes |
| Far-baseline raw material RGB | 23/23 | PASS |
| Near-1 raw non-material control | 4/4 | PASS |
| Spearman `|log b|` vs raw RGB / geometry | 0.910 / 0.807 | dose response |
| Far-group median geometry improvement | 992.8x | compiled recovery |
| Compiled max RGB / geometry error | 5.577e-05 / 0.004108 | PASS / PASS |
| Whole-model outer adapter max RGB | 5.173e-05 | frozen `1e-5` gate **FAIL** |
| **Study status** | — | **MIXED** |

The negative outer-adapter gate is preserved intentionally. A known global unit mismatch admits a simple outer transport baseline; UnitRepair's nontrivial target is hidden local/internal ABI discovery, typing, closure synthesis, and native-identity linking.

## Table 13 — World-gauge conventions across the fixed six-repository audit scope

| Repository | Source-level convention category | Source anchors present | Dynamic unit evidence in UnitRepair3D |
| --- | --- | --- | --- |
| DepthSplat | dimensionful model/geometric constants | yes | yes |
| MVSplat | preprocessor/checkpoint convention override | yes | yes |
| F4Splat | absolute learned-output scale literal | yes | yes |
| TokenGS | multiple camera/world canonicalization modes | yes | yes |
| Instant-NuRec | explicit sensor-to-checkpoint scene carrier | yes | yes |
| PF3Plat | preprocessor/checkpoint convention override | yes | static-only |

The fixed six repositories were selected before this source inventory. Source anchors establish explicit numerical world-scale conventions, not six runtime failures or six upstream bugs; PF3Plat remains static-only.

## Separate cross-dataset replication

The two-physical-scene RE10K replication contributes 16 evaluations: 16/16 raw failures and 16/16 compiled successes. It is deliberately reported separately from the fixed-21 count.
