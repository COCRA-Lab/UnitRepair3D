# UnitRepair3D — verifier-generated paper tables

Generated only after strict verifier **27/27 PASS**.

> Counting note: the 420 main evaluations reuse the same 21 physical scenes across checkpoint instances and unit actions; they are not 420 independent scenes.

## Table 1 — Passive-unit correctness across released checkpoints

| Released checkpoint | Cases | Raw RGB fail | Compiled pass | Median RGB MAE raw | Median RGB MAE compiled |
| --- | ---: | ---: | ---: | ---: | ---: |
| DepthSplat-DL3DV | 84 | 84/84 | 84/84 | 0.121320 | 7.858e-05 |
| MVSplat-DL3DV | 84 | 84/84 | 84/84 | 0.085950 | 2.697e-04 |
| F4Splat-RE10K | 84 | 84/84 | 84/84 | 0.133543 | 0 |
| DepthSplat-RE10K | 84 | 84/84 | 84/84 | 0.079804 | 6.209e-05 |
| MVSplat-RE10K | 84 | 84/84 | 84/84 | 0.071166 | 9.891e-05 |
| **Aggregate** | **420** | **420/420** | **420/420** | — | — |

## Table 2 — Normalization/native-identity boundary control

| TokenGS fixed-21 control | Pass count | Effect size |
| --- | ---: | ---: |
| Released constant mode fails passive-unit RGB | 84/84 | median RGB rel-L2 0.320044 |
| Distance canonicalization closes RGB | 84/84 | median RGB rel-L2 1.781e-04 |
| Distance canonicalization changes native mapping | 21/21 | median RGB rel-L2 0.263646 |

## Table 3 — Executable physical typing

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

Executable unknown-exponent recovery:

- F4Splat Gaussian scale: scene0 `L^1`, scene1 `L^1`; only accepted hypothesis in each run.
- MVSplat learned disparity refiner: scene0 `L^-1`, scene1 `L^-1`; only accepted hypothesis in each run.
- F4Splat mutation control: correct L1 accepted; missing-scale, L0, and L2 rejected on both scenes despite typed re-audit closure for the wrong variants.

## Table 4 — Native-gauge runtime sanity check

| Model | Raw median (ms) | Compiled median (ms) | Delta (ms) | Delta (%) |
| --- | ---: | ---: | ---: | ---: |
| depthsplat | 56.461 | 57.308 | +0.847 | +1.50% |
| mvsplat | 58.651 | 59.122 | +0.470 | +0.80% |
| f4splat | 134.051 | 133.876 | -0.175 | -0.13% |

The F4Splat negative delta is timing noise, not a speedup claim. The timing study is a descriptive single-scene sanity check, not an architecture-wide upper bound.

## Separate cross-dataset replication

The two-physical-scene RE10K replication contributes 16 evaluations: 16/16 raw failures and 16/16 compiled successes. It is deliberately reported separately from the fixed-21 count.
