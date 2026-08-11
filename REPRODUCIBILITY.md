# Reproducibility guide

This document separates **artifact verification** from **full GPU reruns**. The first path needs only this repository; the second additionally needs the exact third-party source trees, released checkpoints, and frozen dataset chunks.

## 1. Repository-only verification

Create a clean Python environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the non-destructive release verifier:

```bash
bash scripts/verify_release.sh
```

It executes:

```bash
python -m pytest -q
python experiments/verify_physical_type_constraints.py
python experiments/verify_contract_specs.py
python experiments/verify_headline_claims.py --require-compiled-84
python experiments/verify_paper_figures.py
```

For the current canonical repository state, the expected results are 87/87 tests, 55/55 strict headline checks, and 8/8 figure checks. These checks operate on source/specs plus the committed machine-readable result artifacts; they do not pretend to rerun the neural networks.

## 2. External source trees

Clone the exact source revisions recorded in `reproducibility/assets.json`:

```bash
python scripts/clone_third_party.py
python scripts/check_external_assets.py --repos
```

The dynamic experiments use DepthSplat, MVSplat, F4Splat, TokenGS, and Instant-NuRec. PF3Plat was used only for a static audit and can be cloned with:

```bash
python scripts/clone_third_party.py --include-pf3plat
```

Do not modify third-party source to implement UnitRepair. The intervention is installed from this repository at runtime.

## 3. Released checkpoints

Follow each upstream project's checkpoint download instructions and place the files at the exact paths listed in `reproducibility/assets.json`. Then verify byte counts and SHA256 values:

```bash
python scripts/check_external_assets.py --checkpoints
```

The checker covers seven released files: two DepthSplat checkpoints, two MVSplat checkpoints, F4Splat RE10K 2-view, TokenGS DL3DV latent 2-view SSIM, and Instant-NuRec PA-front 1.1.0. Checkpoint files are intentionally not redistributed by this repository.

## 4. Frozen datasets

### DL3DV

The 99-scene cohort is frozen by `experiments/dl3dv_99scene_manifest.json`:

- source dataset identifier: `haofeixu/dl3dv-480p-chunks`;
- split: `test`;
- 33 `.torch` chunks;
- 99 independent physical scenes;
- expected selected bytes: 8,103,964,056;
- every selected chunk has a frozen byte count and SHA256/LFS object hash in the manifest.

Place the selected files under:

```text
external_data/depthsplat/dl3dv_480p_test_large/test/
```

The local index expected by the frozen selection protocol is:

```text
external_data/depthsplat/dl3dv_480p_test_large/test/index.json
```

### ACID

The 94-scene cohort is frozen by `experiments/acid_94scene_manifest.json`:

- 20 preprocessed `.torch` chunks;
- 94 independent physical scenes selected with frozen upstream evaluation indices;
- the discovery files were cross-checked byte-for-byte/SHA against the public `lhmd/acid_torch` author-ecosystem release;
- the discovery mirror itself must **not** be relabeled as the original official ACID host.

Place the 20 frozen chunks under:

```text
external_data/acid_mirror_discovery/test/
```

Verify both datasets before any GPU run:

```bash
python scripts/check_external_assets.py --datasets
# or everything at once:
python scripts/check_external_assets.py --all
```

## 5. Reference runtime

The frozen UnitRepair3D runs used Python 3.12.13 and PyTorch 2.5.1+cu124 in the project environment. Instant-NuRec was intentionally executed in its upstream-pinned isolated environment (Python 3.11.15, PyTorch 2.7.0+cu128). Exact package versions are recorded in `reproducibility/REFERENCE_ENVIRONMENT.md`.

The core method and artifact verifiers do not require CUDA. Full neural-network reruns do.

## 6. Major GPU experiment matrix

All commands below are run from the repository root. Protocol JSON files are part of the scientific record; do not change thresholds, manifests, scale sets, or checkpoint identities and then compare the new run to the frozen headline result as if it were the same protocol.

### Repository-configuration compatibility control

The completed two-sequence MVSplat study composes the pinned repository's default RE10K baseline-normalizing dataset convention with the released checkpoint whose official experiment disables that convention. The official override is intentional; this is a compatibility-surface experiment, not an upstream-bug claim.

```bash
python experiments/mvsplat_re10k_default_preprocessor_abi.py --scene-index 0 --device cuda:0
python experiments/mvsplat_re10k_default_preprocessor_abi.py --scene-index 1 --device cuda:0
python experiments/summarize_mvsplat_re10k_default_preprocessor_abi.py
```

The frozen result is mixed by design: the raw material-change gate fires on 1/2 real sequences, while the compiled mapping-recovery gate passes on 2/2. Standard PSNR/SSIM are reported descriptively and do not support a monotonic quality-improvement claim.

### Repository-default preprocessing dose response

A second protocol freezes 36 legal context pairs on those same **two independent RE10K sequences** before model inference. The pairs span the released bounded-sampler separation range and are repeated-measures mechanism probes, not 36 independent scenes.

```bash
python experiments/mvsplat_re10k_default_preprocessor_dose.py --indices $(seq 0 35) --device cuda:0
python experiments/summarize_mvsplat_re10k_default_preprocessor_dose.py
```

Protocol and summary:

```text
experiments/mvsplat_re10k_default_preprocessor_dose_protocol.json
results/mvsplat_re10k_default_preprocessor_dose_summary.json
```

The frozen summary is intentionally `MIXED`: all 23 pairs whose baseline differs from one by at least 1.5x exceed the raw RGB material-change gate, while all four pairs within 10% of baseline one remain non-material. Absolute log-baseline deviation correlates with raw RGB/geometry error (Spearman about `0.910/0.807`), and UnitRepair passes the compiled RGB and geometry gates on all 36 pairs. A deliberately strict `1e-5` RGB gate for the simple whole-model outer unit adapter fails (`max ≈ 5.17e-5`) and must remain reported as a negative result. This global adapter is a strong baseline: the nontrivial method claim is the handling and synthesis of hidden local/internal physical ABIs, not that known global unit transport requires UnitRepair.

### Joint location + physical-type synthesis

The F4Splat study withholds both the target Gaussian output attribute and its integer length exponent. A process-isolated runtime generator supplies reliable direct Gaussian attributes without importing UnitRepair semantic contracts; the evaluator then tests the Cartesian product of five generated attributes and five frozen exponents.

```bash
python experiments/f4splat_joint_contract_synthesis.py --device cuda:0
```

Protocol and result:

```text
experiments/f4splat_joint_contract_synthesis_protocol.json
results/f4splat_joint_contract_synthesis.json
```

Exactly one of 25 hypotheses is accepted: `scales : L^1`. The other 24 are rejected by the unchanged native-identity, typed-closure, rendered-RGB `L^0`, and Gaussian-means `L^1` certificates. This is joint contract synthesis **inside an already-declared complete F4Splat postprocess boundary**, not arbitrary whole-program semantic inference.

The development result was followed by a separately committed prospective replication. Four task-held-out scenes from four distinct later DL3DV chunks were frozen before joint evaluation. The GPU runner reads an answer-free execution protocol that contains neither the expected output attribute nor expected exponent; the expected `scales : L^1` selection is stored only in a separate preregistration. All **4/4** searches uniquely recover `scales : L^1`, evaluating 25 hypotheses per scene (**100 total hypotheses**) with exact native identity and no semantic-answer leakage.

```text
experiments/f4splat_joint_contract_replication_prereg.json
experiments/f4splat_joint_contract_replication_protocol.json
results/f4splat_joint_contract_replication/scene{0,1,2,3}.json
results/f4splat_joint_contract_replication_summary.json
```

DepthSplat then tests the same synthesis principle on a different interface form: a mixed learned input channel at the declared `gaussian_regressor` boundary. A process-isolated generator scans all input channels under the passive unit orbit and emits only the strongest anomaly plus its immediate siblings. The execution protocol contains no expected channel or exponent; the expected `ch3 : L^1` outcome exists only in the separate preregistration.

```bash
python experiments/depthsplat_joint_input_replication.py --scene-index 0 --device cuda:0
python experiments/depthsplat_joint_input_replication.py --scene-index 1 --device cuda:1
python experiments/depthsplat_joint_input_replication.py --scene-index 2 --device cuda:2
python experiments/depthsplat_joint_input_replication.py --scene-index 3 --device cuda:3
python experiments/summarize_depthsplat_joint_input_replication.py
```

```text
experiments/depthsplat_joint_input_replication_prereg.json
experiments/depthsplat_joint_input_replication_protocol.json
results/depthsplat_joint_input_replication/scene{0,1,2,3}.json
results/depthsplat_joint_input_replication_summary.json
```

All **4/4** task-held-out searches uniquely recover `ch3 : L^1` from three runtime-generated sibling channels crossed with five frozen exponents (**60 total replication hypotheses**). Every candidate is checkpoint-native exact. The selected candidate passes typed re-audit closure and rendered-RGB `L^0` at all four unit actions. A key diagnostic is intentionally preserved: the anomaly channel's raw empirical orbit fit is `L^2` on all four scenes, so orbit fitting alone would assign the wrong semantic exponent.

MVSplat then raises the automation bar from a single location/type to a **paired learned residual interface**. The answer-free execution protocol supplies only the broad `depth_predictor` scope, a residual structural relation `k_input == k_output`, five shared integer exponents, and the already-validated non-target projective minimum-Z literal. A process-isolated input generator selects the mixed direct-child interface and sibling channels; a separate structural generator enumerates every compact direct-child output head and every channel. The GPU runner never reads the separate expected-result preregistration, source `repair_group`, expected closure, input/output target locations, or exponent.

```bash
python experiments/mvsplat_joint_residual_replication.py --scene-index 0 --device cuda:0
python experiments/mvsplat_joint_residual_replication.py --scene-index 1 --device cuda:1
python experiments/mvsplat_joint_residual_replication.py --scene-index 2 --device cuda:2
python experiments/mvsplat_joint_residual_replication.py --scene-index 3 --device cuda:3
python experiments/summarize_mvsplat_joint_residual_replication.py
```

```text
experiments/mvsplat_joint_residual_replication_protocol.json
experiments/mvsplat_joint_residual_replication_prereg.json
experiments/mvsplat_joint_residual_replication.py
results/mvsplat_joint_residual_replication/scene{0,1,2,3}.json
results/mvsplat_joint_residual_replication_summary.json
```

All **4/4** task-held-out searches evaluate the complete generated 30-hypothesis grid and uniquely recover `depth_predictor.refine_unet` channel 35 -> `depth_predictor.to_disparity` channel 0 with shared `L^-1`, including the atomic learned closure. Every candidate is checkpoint-native exact. On every scene, the semantically wrong output-channel-1 candidate at the same `L^-1` exponent is also typed-closed under its own contract but is rejected by independent RGB/depth/means/covariance laws. This is a direct identifiability control: typed closure, like empirical orbit fitting, is not a semantic oracle.

Together, the F4Splat, DepthSplat, and MVSplat prospective studies give **12/12 joint-synthesis replications over 280 blind hypotheses across three architectures and three interface forms**. The MVSplat study additionally synthesizes the atomic learned residual closure from a broad predictor scope. The broad scope itself and the fixed projective literal remain supplied, so this is not arbitrary whole-program semantic inference or zero annotation.

### Prospective whole-model DepthSplat boundary-to-channel-to-type synthesis

The next experiment removes one more manual hint: the target `gaussian_regressor` module path is absent from the execution runner. A name-agnostic scanner ranks the full runtime module graph using only per-channel empirical-exponent histograms, keeps the frozen top five positive module candidates, generates each candidate module's maximum-`L^0`-residual channel and immediate siblings, and crosses all generated locations with `{-2,-1,0,1,2}`. Previously validated surrounding contracts remain fixed in a separate target-free context.

```bash
python experiments/depthsplat_whole_module_joint.py --scene-index 0 --device cuda:0
python experiments/depthsplat_whole_module_joint.py --scene-index 1 --device cuda:1
python experiments/depthsplat_whole_module_joint.py --scene-index 2 --device cuda:2
python experiments/depthsplat_whole_module_joint.py --scene-index 3 --device cuda:3
python experiments/summarize_depthsplat_whole_module_joint.py
```

```text
experiments/depthsplat_whole_module_joint_protocol.json
experiments/depthsplat_whole_module_joint_prereg.json
experiments/depthsplat_whole_module_joint.py
results/depthsplat_whole_module_joint/scene{0,1,2,3}.json
results/depthsplat_whole_module_joint_summary.json
```

The protocol and expected-result preregistration were publicly committed before held-out inference. The four scenes come from distinct DL3DV chunks and had zero references in targeted semantic/location/closure/joint/boundary-ranking artifacts at freeze time; ordinary DL3DV-99 breadth use does not disqualify them. All **4/4** searches rank `gaussian_regressor` first within the frozen whole-model top five, generate 14 module/channel locations, evaluate all 70 location-by-exponent hypotheses per scene (**280 total**), and uniquely recover `gaussian_regressor|arg0|ch3|L^1`. Every candidate is checkpoint-native exact and all wrong hypotheses are rejected. This removes the supplied target module path for this tested learned input, but fixed surrounding contracts remain and universal whole-program semantics are not claimed.

### Prospective trace-bracket CEGIS closure synthesis

The trace-bracket rule was first developed retrospectively over previously collected closure artifacts, committed separately, and then frozen before inference on eight new search-held-out scenes. The prospective runner starts from zero learned module contracts, never reads `repair_group` labels or an expected final closure, does not enumerate subsets, and grows one atomic bracket from each first typed counterexample.

```bash
python experiments/run_trace_bracket_cegis.py
python experiments/summarize_trace_bracket_cegis.py
```

Protocol and result:

```text
experiments/trace_bracket_cegis_protocol.json
results/trace_bracket_cegis_summary.json
```

All 8/8 searches close within the frozen budget with exact native identity and all typed/RGB/depth/means/covariance checks passing. DepthSplat closes in two bracket steps on 4/4 scenes and MVSplat in one step on 4/4. This automates repair grouping/partition synthesis from **already typed** execution traces; semantic location/type discovery remains a separate obligation addressed by the runtime candidate and joint-synthesis experiments.

### A. 99 independent DL3DV scenes

Protocol:

```text
experiments/dl3dv_99scene_extension_prereg.json
experiments/dl3dv_99scene_manifest.json
```

Main orchestrator:

```bash
python experiments/run_dl3dv_99scene_extension.py
```

It schedules 33 chunks across DepthSplat raw/compiled, MVSplat raw/compiled, and F4Splat combined raw/compiled evaluation. The runner selects up to three free GPUs, validates existing outputs structurally before resuming, and finishes by running `experiments/summarize_dl3dv_99scene.py`.

Expected frozen summary:

```text
results/dl3dv_99scene_summary.json
```

Counting rule: 99 is the number of independent physical scenes. The 594 model×scene×scale evaluations in a condition are not 594 independent scenes.

### B. 94 independent ACID scenes

Protocol:

```text
experiments/acid_94scene_unit_prereg.json
experiments/acid_94scene_manifest.json
```

Main orchestrator:

```bash
python experiments/run_acid_94scene_extension.py
```

It validates every frozen ACID chunk first, then schedules DepthSplat, MVSplat, and F4Splat jobs across up to five GPUs and runs the summarizer.

Expected frozen summary:

```text
results/acid_94scene_summary.json
results/acid_visual_geometric_sensitivity.json
results/acid_author_release_crosscheck.json
```

Important preregistration outcome: the posed-model raw-RGB prevalence hypothesis fails its frozen 90% gate; do not retune the threshold after seeing the data.

### C. Five-checkpoint / four-scale robustness on the fixed 21-scene DL3DV cohort

The fixed 21-scene source manifest is:

```text
experiments/dl3dv_prevalence_manifest.json
```

The additional RE10K-checkpoint protocol is:

```text
experiments/re10k_checkpoint_dl3dv_21scene_prereg.json
```

For each of its seven chunks, run both released RE10K checkpoints in raw and compiled modes:

```bash
python experiments/re10k_checkpoint_dl3dv_21scene.py --model depthsplat --chunk 000XXX.torch --mode raw --device cuda:0
python experiments/re10k_checkpoint_dl3dv_21scene.py --model depthsplat --chunk 000XXX.torch --mode compiled --device cuda:0
python experiments/re10k_checkpoint_dl3dv_21scene.py --model mvsplat --chunk 000XXX.torch --mode raw --device cuda:0
python experiments/re10k_checkpoint_dl3dv_21scene.py --model mvsplat --chunk 000XXX.torch --mode compiled --device cuda:0
```

Then:

```bash
python experiments/summarize_re10k_checkpoint_dl3dv_21scene.py
python experiments/summarize_multicheckpoint_unit_evidence.py
```

The committed aggregate is five released checkpoint instances × 21 scenes × four scales = 420 model-checkpoint×scene×scale evaluations, all 420 raw failures and all 420 compiled passes. The same 21 physical scenes are reused, so this is robustness evidence rather than independent-scene breadth.

### D. Semantic port-location replication

Frozen protocol and runner:

```bash
cat experiments/port_location_multiscene_replication_prereg.json
python experiments/run_port_location_multiscene.py
python experiments/summarize_port_location_multiscene.py
```

Expected aggregate:

```text
results/port_location_multiscene_summary.json
```

The candidate sets are model/source-informed. Candidate evaluation and unique selection are executable; this is not arbitrary semantic inference from source code.

### E. Repair-closure replication

Frozen protocol and runner:

```bash
cat experiments/repair_group_multiscene_replication_prereg.json
python experiments/run_repair_group_multiscene.py
python experiments/summarize_repair_group_multiscene.py
```

Expected aggregate:

```text
results/repair_group_multiscene_summary.json
```

The finite atomic grouping space in this earlier study is model-informed. Enumeration, typed certificates, inclusion-minimal selection, and ambiguity failure are automated by `src/repair_validation.py`. The stronger prospective trace-bracket CEGIS study above removes the supplied grouping/subset-enumeration requirement for the tested already-typed DepthSplat/MVSplat traces.

### F. Native NVS quality preservation

Frozen protocol:

```text
experiments/native_quality_21scene_prereg.json
```

For each of the seven fixed DL3DV chunks, run both models:

```bash
python experiments/native_quality_21scene.py --model depthsplat --chunk 000XXX.torch --device cuda:0
python experiments/native_quality_21scene.py --model mvsplat --chunk 000XXX.torch --device cuda:0
```

Then summarize:

```bash
python experiments/summarize_native_quality_21scene.py
```

The protocol renders all 48 non-context GT views per scene: 1008 targets/model, 2016 targets per mode, 4032 paired raw-native/compiler-native renders. The acceptance claim is exact preservation at `a=1`, not quality improvement. LPIPS is not part of this frozen gate.

### G. Instant-NuRec explicit carrier positive control

Use the isolated upstream environment after installing Instant-NuRec exactly as pinned upstream:

```bash
third_party/instant_nurec/.venv/bin/python experiments/instant_nurec_unit_carrier.py --device cuda:0
third_party/instant_nurec/.venv/bin/python experiments/instant_nurec_compiler_equivalence.py --device cuda:0
```

Relevant frozen protocols:

```text
experiments/instant_nurec_unit_carrier_prereg.json
experiments/instant_nurec_explicit_carrier_prereg.json
experiments/instant_nurec_carrier_prereg_amendment.json
experiments/instant_nurec_compiler_equivalence_prereg.json
```

This is an explicit checkpoint-unit-carrier control, not a repaired learned leak.

### H. TokenGS native-identity boundary

Frozen protocol:

```text
experiments/tokengs_21scene_boundary_prereg.json
```

For each fixed 21-scene chunk:

```bash
python experiments/tokengs_21scene_boundary.py --chunk 000XXX.torch --device cuda:0
```

Then:

```bash
python experiments/summarize_tokengs_21scene_boundary.py
```

Distance canonicalization closes the tested scale orbit but changes the released checkpoint's native function; the result is deliberately kept as a negative identity control.

The stronger preregistered identifiability control adds the repository's distinct `bound` canonicalizer. Its protocol was committed before any bound-mode checkpoint inference:

```text
experiments/tokengs_dual_canonicalizer_protocol.json
```

Run the same seven frozen chunks with `experiments/tokengs_dual_canonicalizer.py`, then summarize with:

```bash
python experiments/summarize_tokengs_dual_canonicalizer.py
```

Both `distance` and `bound` pass RGB/means/scales scale-orbit gates on 84/84 cases each (168 canonicalizer scene-scale evaluations total), even though their normalization factors differ by at least `2.005x` on every scene. At the native scene, all three pairwise mappings—released constant vs distance, released constant vs bound, and distance vs bound—differ materially on 21/21 scenes. This is evidence that equivariance closure is non-identifying, not a UnitRepair success.


### I. Contract-free interface discovery and internal unit-ABI benchmark

The runtime candidate generators do not read the target semantic location while generating candidates. DepthSplat/MVSplat scan mixed-dimensional module inputs, while F4Splat recursively scans structured output attributes inside an already-declared complete postprocess interface:

```bash
python experiments/untyped_interface_scan.py --model depthsplat --device cuda:0
python experiments/untyped_interface_scan.py --model mvsplat --device cuda:0
python experiments/f4splat_untyped_output_candidate.py --device cuda:0
```

The frozen replications cover 12 search-held-out model/scene searches across three architectures (4 per architecture) and are summarized by:

```bash
python experiments/summarize_unit_abi_extension.py
```

The internal meter/centimeter ABI fault protocol is `experiments/internal_unit_abi_fault_protocol.json`. Its MVSplat `1e-5` local-link gate is intentionally preserved as a negative result. `experiments/internal_unit_abi_binary_control_protocol.json` is a separately labeled post-hoc power-of-two numerical diagnostic. See `method/PHYSICAL_UNIT_ABI.md` for the global-vs-internal problem boundary.

## 7. Rebuild summaries, tables, and figures

Once raw experiment outputs are present, use the corresponding `summarize_*.py` scripts. For the checked-in frozen artifacts, the final presentation path is:

```bash
bash scripts/regenerate_paper_assets.sh
bash scripts/verify_release.sh
```

The table generator reads result JSON and writes:

```text
results/paper_tables.md
results/paper_tables.tex
results/paper_table_numbers.json
```

The figure generator reads result JSON and writes PDF/PNG pairs under `paper_assets/figures/` plus `results/paper_figure_numbers.json`. `experiments/verify_paper_figures.py` checks source cardinalities, scientific invariants, file existence, and recorded hashes.

## 8. What counts as a successful reproduction

A repository-only reproduction establishes that the released implementation, declarative specs, committed results, and claim mapping are mutually consistent. A full reproduction additionally requires rerunning the frozen neural-network protocols with assets that pass `scripts/check_external_assets.py --all` and obtaining the same pass/fail classifications and numerical tolerances recorded in the protocol summaries.

Do not merge repeated unit scales, checkpoint instances, rendered target images, or architecture conditions into the count of independent physical scenes.
