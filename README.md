# UnitRepair3D

**Executable physical types for auditing and repairing frozen feed-forward 3D reconstruction.**

UnitRepair3D treats **world gauge as a software ABI** for frozen feed-forward 3D reconstruction. Passive changes of world length unit provide executable metamorphic probes of that ABI. `UnitTrace` measures scale-orbit behavior at typed intermediate boundaries; `UnitRepair` compiles checkpoint-reference-unit conversions around dimensionful learned interfaces, scalar carriers, and literals without retraining or editing checkpoint weights. At the checkpoint-native unit (`a = 1`), every compiled conversion is the identity by construction.

<p align="center">
  <img src="paper_assets/figures/fig_dl3dv99_raw_vs_compiled.png" width="760" alt="Raw versus compiled passive-unit error on 99 DL3DV scenes">
</p>

## What is in this repository

- `src/` — physical type graph, semantic contracts, UnitTrace, UnitRepair compiler, validation certificates, and unit-gauge utilities.
- `specs/` — declarative adapters for DepthSplat, MVSplat, F4Splat, and Instant-NuRec. The specs contain semantic physical relations and attachment locations, **not hand-written repair factors**.
- `tests/` — 87 unit tests covering dimensional types, compiler behavior, tracing, fail-closed constraints, trace-bracket closure synthesis, repair-group selection, and native identity logic.
- `experiments/` — frozen protocols, preregistrations, GPU runners, summarizers, paper-table/figure builders, and executable claim verifiers.
- `results/` — committed machine-readable result artifacts used by the verifiers and paper-asset generators.
- `paper_assets/` — verifier-backed figures and captions.
- `reproducibility/` — exact source/checkpoint/data pins and reference environment information.

Large datasets, released model checkpoints, and third-party source trees are deliberately **not vendored**. They are placed under ignored `external_data/` and `third_party/` directories when performing a full rerun.

## Headline evidence in the committed artifacts

| Evidence block | Frozen scope | Result |
|---|---:|---|
| DL3DV independent-scene breadth | 99 physical scenes, 3 architectures, 0.5x/2x | each architecture: 198/198 raw failures, 198/198 compiled passes |
| ACID independent second dataset | 94 physical scenes, 3 architectures, 0.5x/2x | each compiler: 188/188 passes; native identity 94/94 per model |
| Five released checkpoint instances | 21 DL3DV scenes, 4 scales | 420/420 raw failures -> 420/420 compiled passes |
| Semantic port selection | 12 prospective scene/model searches | 12/12 unique correct selections; 0 wrong candidates accepted |
| Repair closure selection | 8 prospective scene/model searches | 8/8 complete closures recovered; 0 improper closures accepted |
| Native NVS preservation | DepthSplat + MVSplat, 1008 novel targets/model | every model tensor, pixel, PSNR and SSIM value unchanged at native unit |
| Contract-free interface discovery | 12 blind replication searches, 3 architectures | 12/12 automatic candidate searches succeed: input channels for DepthSplat/MVSplat and output attributes for F4Splat, without reading the target semantic location |
| Joint location + physical-type synthesis | F4Splat output + DepthSplat input + MVSplat paired residual I/O, 12 task-held-out scenes | 12/12 prospective: F4Splat 4/4 `scales:L^1` (100 hypotheses); DepthSplat 4/4 `ch3:L^1` (60, raw orbit predicts `L^2`); MVSplat 4/4 jointly recovers input location, output location, shared `L^-1`, and atomic closure from a broad predictor scope (120) |
| Whole-model boundary-to-type synthesis | DepthSplat, 4 task-held-out scenes, full runtime model -> frozen top-5 -> local channels -> five `L^k` values | 4/4 uniquely recover `gaussian_regressor/arg0/ch3:L^1`; target module rank 1 on all four; 280 complete hypotheses; no supplied target module path |
| Prospective CEGIS closure synthesis | 8 search-held-out DepthSplat/MVSplat scenes | 8/8 close from zero learned contracts without `repair_group`, expected closure, or subset enumeration; DepthSplat takes 2 brackets, MVSplat 1 |
| Internal unit-ABI mismatch | DepthSplat + MVSplat, meter/centimeter fault | local link dominates frozen global-scale compensation; DepthSplat exact, MVSplat strict 1e-5 gate remains negative |
| Real repository configuration ABI | MVSplat released RE10K checkpoint, 2 real RE10K sequences | repo-default baseline normalization changes the released mapping materially on 1/2 sequences; compiler restores 2/2 to <4e-5 RGB MAE, with no monotonic GT-quality claim |
| Repository-default dose response | 36 legal context pairs on the same 2 independent RE10K sequences | far-from-native baselines: 23/23 raw material changes; near-1 controls: 4/4 non-material; RGB/geometry Spearman 0.910/0.807; compiled recovery 36/36; frozen outer-adapter 1e-5 gate remains negative |
| Equivariance non-identifiability | TokenGS, 21 scenes, distance + bound canonicalizers | both distinct canonicalizers close 84/84 scale cases; constant↔distance, constant↔bound, and distance↔bound native mappings differ materially on 21/21 scenes |
| World-gauge convention ecosystem | 6 pre-existing pinned 3D repositories | 6/6 contain explicit source-level world-scale conventions; dynamic unit evidence exists for 5/6, PF3Plat remains static-only |
| Strict executable claim ledger | committed artifacts | 55/55 checks pass |

The ACID raw-RGB prevalence preregistration is intentionally preserved as a **negative result** for the posed models: DepthSplat exceeds the frozen `0.01` raw-RGB threshold in 123/188 cases and MVSplat in 130/188, below the preregistered 90% prevalence gate. The post-hoc typed-geometry analysis does not relabel those cases; it shows that small RGB drift can coexist with large depth/mean/covariance unit-law error. See `paper_assets/figures/fig_acid_visual_vs_geometry.png` and the frozen JSON artifacts.

Instant-NuRec is a separate positive control with an explicit `scene_rescale : L^-1` checkpoint unit carrier. TokenGS is a boundary/identifiability control: two numerically distinct repository canonicalizers (`distance` and `bound`) both close the same scale orbit, yet both change the released checkpoint's native mapping and also disagree with each other on every tested scene. Neither is counted as an identity-preserving UnitRepair success; the result shows that equivariance closure alone cannot select a frozen-checkpoint ABI.

## Quick verification from a clone

The fastest path validates the implementation and all committed evidence without downloading datasets or checkpoints:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash scripts/verify_release.sh
```

Expected top-level outcomes:

```text
87 passed
headline claims: 55 / 55
paper figure verification: 8 / 8
```

Use `python -m pytest`, not a bare `pytest` executable, so the interpreter is unambiguous across virtual environments.

## Inspect and compile a physical contract

The strengthened method boundary is summarized in [`method/PHYSICAL_UNIT_ABI.md`](method/PHYSICAL_UNIT_ABI.md): known global unit transport is treated as a baseline, while internal unit-ABI mismatches and contract-free runtime candidate generation are the nontrivial extension.

The declarative specifications derive `L^k` exponents symbolically. For example:

```bash
python -m src.unitrepair_cli derive-types specs/depthsplat.json
python -m src.unitrepair_cli compile-spec specs/depthsplat.json
python experiments/verify_physical_type_constraints.py
python experiments/verify_contract_specs.py
```

The compiler fails closed on unresolved or contradictory physical-type systems. A successful plan produces native-unit factors equal to one and scale-dependent conversions only at declared dimensionful boundaries.

## Full GPU reproduction

A complete rerun requires the exact third-party revisions, released checkpoints, and frozen dataset chunks. Start here:

1. [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) — end-to-end reproduction order and experiment matrix.
2. [`reproducibility/ASSETS.md`](reproducibility/ASSETS.md) — third-party commits, checkpoint SHA256 values, dataset roots, and integrity checks.
3. [`reproducibility/assets.json`](reproducibility/assets.json) — machine-readable asset manifest.
4. [`reproducibility/REFERENCE_ENVIRONMENT.md`](reproducibility/REFERENCE_ENVIRONMENT.md) — the environment used for the frozen results.
5. [`docs/RESULTS.md`](docs/RESULTS.md) — claim-to-artifact mapping, negative controls, and important counting boundaries.

After placing assets, run:

```bash
python scripts/check_external_assets.py --all
```

The large study orchestrators are:

```bash
python experiments/run_dl3dv_99scene_extension.py
python experiments/run_acid_94scene_extension.py
```

Individual protocols expose `--device` and/or `--chunk` arguments for distributed reruns. The reproduction guide lists the exact commands for five-checkpoint robustness, port search, closure search, Instant-NuRec, TokenGS, and native NVS preservation.

## Regenerating paper tables and figures

All paper-facing quantitative assets are generated from committed JSON, not manually transcribed numbers:

```bash
bash scripts/regenerate_paper_assets.sh
```

This rebuilds the tables/figures and re-runs their integrity verifier. The quantitative source paths are recorded in `results/paper_table_numbers.json` and `results/paper_figure_numbers.json`.

## Claim boundary

UnitRepair3D does **not** claim arbitrary source-code semantic inference, zero annotation, universal correctness for all reconstruction systems, metric-scale estimation, or that projective geometry is intrinsically unit-incorrect. Runtime candidate-location generation is automatic on replicated DepthSplat/MVSplat input and F4Splat output scopes. Joint location-plus-integer-`L^k` synthesis now prospectively succeeds on 12/12 task-held-out scenes across three architectures and three interface forms. DepthSplat shows raw orbit fitting is not semantic truth (`L^2` empirically versus certified `L^1` on 4/4). MVSplat goes further: from only a broad `depth_predictor` scope, answer-free generators propose learned input and output locations and the certificate uniquely recovers their shared `L^-1` type plus atomic residual closure on 4/4; a typed-closed wrong output interface is physically rejected on all four. Trace-bracket CEGIS separately grows complete repair groupings from typed counterexamples without `repair_group`, expected closure, or subset enumeration. A separate prospective DepthSplat experiment now removes the supplied target module path for one learned input: a name-agnostic whole-model runtime ranker proposes five modules, local channel generation and five `L^k` values yield 70 hypotheses/scene, and 4/4 task-held-out scenes uniquely recover `gaussian_regressor/arg0/ch3:L^1` (280 total). This does not make whole-program inference universal: the surrounding contracts remain fixed, MVSplat whole-model generalization is not yet prospective, and arbitrary semantic relations plus scalar/literal discovery remain open.

The native NVS experiment is a checkpoint-preservation test, not a quality-improvement claim. Repeated scale/checkpoint evaluations are never relabeled as independent physical scenes.

## Repository provenance

This is the canonical UnitRepair3D repository. Before public release, its Git history was rewritten in place to remove internal execution traces, shared-server paths, and process-only submission notes while preserving the scientific source, specifications, protocols, experiment artifacts, and authorship. A recoverable pre-rewrite bundle is kept outside the repository on the research host and is not part of the public repository. See [`PROVENANCE.md`](PROVENANCE.md).

## License

No project license has been selected yet. Third-party repositories, checkpoints, and datasets remain governed by their respective upstream licenses/terms and are not redistributed here.
