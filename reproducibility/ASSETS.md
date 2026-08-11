# External assets

UnitRepair3D deliberately keeps third-party code, checkpoints, and datasets out of Git. The authoritative machine-readable pins live in [`assets.json`](assets.json); this page explains how to use them.

## Third-party source revisions

| Project | Repository | Frozen commit | Role |
|---|---|---|---|
| DepthSplat | `https://github.com/cvg/depthsplat.git` | `2dad25a7b9ba7c5537aba08463ef88d8511a06be` | dynamic posed model |
| MVSplat | `https://github.com/donydchen/mvsplat.git` | `01f9a28edb5eb68416e7e63b01f8d90c3bdfbf01` | dynamic posed model |
| F4Splat | `https://github.com/mlvlab/F4Splat.git` | `127ed096c1ab7c4aa65431dc659bc08592adbb22` | pose-free internal-gauge model |
| TokenGS | `https://github.com/nv-tlabs/TokenGS.git` | `b16269c500a8894cda342bc9cf406e31169541e3` | native-identity boundary control |
| Instant-NuRec | `https://github.com/NVIDIA/instant-nurec.git` | `1ce2288e646548e61fea6100bc58de3acd4bc8d0` | explicit unit-carrier positive control |
| PF3Plat | `https://github.com/cvlab-kaist/PF3plat.git` | `ec4d1b294a3b9d54ed2123019214eed736858660` | static audit only |

Clone the dynamic sources automatically:

```bash
python scripts/clone_third_party.py
python scripts/check_external_assets.py --repos
```

The source trees must remain under `third_party/<project>` because the experiment runners import or inspect those pinned upstream layouts. They are ignored by the parent repository.

## Released checkpoints

The exact local paths, byte counts, and SHA256 hashes are listed below. Download the checkpoints through the relevant upstream project/model release instructions; this repository does not redistribute them.

| Checkpoint | Bytes | SHA256 |
|---|---:|---|
| DepthSplat DL3DV base | 483,879,091 | `02c7b19d8d038f71b512ef434d42b49698c3288d8ed65b748c04bd43d298f37a` |
| DepthSplat RE10K base | 483,358,081 | `ca7b679526afd99773d7842958bd09234191b7561d31c1ee395c5a258ab17e10` |
| MVSplat DL3DV | 48,054,594 | `089e6ce7b43bc52970aae9132ad4884efddf6cd0b3e2a1104f3d3afdace243bc` |
| MVSplat RE10K | 48,019,233 | `83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a` |
| F4Splat RE10K 2-view | 4,771,611,976 | `5cc72e14667b0a1723731a1edbf187702c87f7bce6d02882068b90ba37a63441` |
| TokenGS DL3DV latent 2-view SSIM | 1,450,856,472 | `57779787fdfe3edb758b9da01bd4911295044d2213e588bf9cf985b5ae9c3743` |
| Instant-NuRec PA-front 1.1.0 | 730,200,087 | `a3b707342cc12d910383f14c8bad4445dcaf42623ce2044394cf53693dfea94b` |

Exact expected paths are in `assets.json`. Verify after downloading:

```bash
python scripts/check_external_assets.py --checkpoints
```

A filename alone is not accepted as checkpoint identity; the experiment protocols also freeze byte count and SHA256.

## DL3DV data

The large independent-scene protocol uses 33 files from the `test` split of `haofeixu/dl3dv-480p-chunks`. The exact file list is `experiments/dl3dv_99scene_manifest.json` and totals 99 independent physical scenes.

Expected root:

```text
external_data/depthsplat/dl3dv_480p_test_large/test/
```

To print the exact selected filenames:

```bash
python - <<'PY'
import json
m = json.load(open('experiments/dl3dv_99scene_manifest.json'))
for row in m['chunks']:
    print(row['file'], row['bytes'], row['lfs_sha256'])
PY
```

The manifest freezes the remote tree snapshot, selection rule, local index hash, each chunk byte count/hash, expected total bytes, and the 99 scene keys. This makes the study cohort outcome-independent and checkable without committing the data.

## ACID data

The second-dataset protocol uses 20 preprocessed ACID chunks and 94 evaluable independent scenes frozen in `experiments/acid_94scene_manifest.json`.

Expected root:

```text
external_data/acid_mirror_discovery/test/
```

The original discovery cohort came from a third-party public mirror recorded in the manifest. A later provenance audit established that all 20 selected files are byte/SHA-identical to the public `lhmd/acid_torch` release in the upstream author ecosystem. The repository intentionally preserves the narrower provenance statement: this does **not** establish that the discovery mirror was the original official ACID host.

See:

```text
experiments/acid_mirror_discovery_manifest.json
results/acid_mirror_discovery_inventory.json
results/acid_mirror_format_provenance.json
results/acid_author_release_crosscheck.json
```

## Full integrity check

After source, checkpoints, and datasets are in place:

```bash
python scripts/check_external_assets.py --all
```

The checker is intentionally download-free. A missing, wrong-size, wrong-hash, or wrong-Git-revision asset is a hard failure rather than an implicit substitution.

## Licensing and redistribution

All external assets remain under their upstream licenses, terms, and distribution policies. The clean UnitRepair3D repository contains only its own code/specs/protocols/results and small generated figures; it does not vendor those external sources or released weights.
