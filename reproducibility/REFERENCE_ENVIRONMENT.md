# Reference environment

The frozen result artifacts in this repository were generated on Linux with NVIDIA A800-class GPUs. Exact hardware is not part of the scientific claim, but the software versions below record the tested environment.

## UnitRepair3D / DepthSplat / MVSplat / F4Splat / TokenGS runtime

Reference project virtual environment:

```text
Python        3.12.13
PyTorch       2.5.1+cu124
Torchvision   0.20.1+cu124
CUDA runtime  12.4
NumPy         2.4.3
SciPy         1.17.1
Matplotlib    3.10.9
pytest        9.1.1
Pillow        12.1.1
PyYAML        6.0.3
einops        0.8.2
safetensors   0.7.0
omegaconf     2.3.1
lpips         0.1.4
```

`pypdfium2==4.30.0` was installed only to visually QA generated PDFs; it is not required by the method, tests, figure generator, or release verifier.

The frozen native-NVS protocol intentionally excludes LPIPS because a complete locally frozen VGG16 feature weight was unavailable when that gate was locked. The presence of the `lpips` Python package is therefore **not** evidence for an LPIPS result.

## Instant-NuRec runtime

Instant-NuRec was kept in its own upstream-compatible environment rather than forcing its dependencies into the UnitRepair3D environment:

```text
Python        3.11.15
PyTorch       2.7.0+cu128
CUDA runtime  12.8
```

The corresponding preregistration explicitly requires this isolation. Use the upstream Instant-NuRec installation instructions at the pinned source commit and run the UnitRepair experiment scripts with `third_party/instant_nurec/.venv/bin/python`.

## Creating a practical verification environment

For repository-only verification, a current Python 3 environment with a compatible PyTorch 2.5 series installation is sufficient:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
bash scripts/verify_release.sh
```

The committed `requirements.txt` intentionally uses compatible version ranges rather than hard-coding a CUDA wheel URL. Choose the PyTorch wheel appropriate for the local CUDA/CPU platform, then run the repository verifier. For bit-for-bit environment archaeology, the versions above are the frozen reference.

## Interpreter hygiene

Always invoke tests as:

```bash
python -m pytest
```

instead of relying on a bare `pytest` console script. This avoids accidentally executing an entry point whose shebang belongs to another virtual environment on shared research servers.
