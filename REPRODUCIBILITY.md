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

For the current canonical repository state, the expected results are 82/82 tests, 47/47 strict headline checks, and 7/7 figure checks. These checks operate on source/specs plus the committed machine-readable result artifacts; they do not pretend to rerun the neural networks.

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

The finite atomic grouping space is model-informed. Enumeration, typed certificates, inclusion-minimal selection, and ambiguity failure are automated by `src/repair_validation.py`.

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
