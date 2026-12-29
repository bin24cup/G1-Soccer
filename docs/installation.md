# Installation and checks

Run from an extracted source directory or a Git checkout. The editable installation resolves configuration and assets relative to this directory. Keep it in place after setup.

## Software

- Linux x86-64 with Git, Bash, [uv](https://docs.astral.sh/uv/getting-started/installation/) and CPython 3.12. uv can provision Python. Allow roughly 15 GiB for the environment and installer caches.
- The pinned Linux environment uses the CUDA 13.0 build of PyTorch for both CPU and GPU. GPU execution requires a compatible NVIDIA driver. Set the visible device before starting Python.
- A desktop OpenGL context is needed for the keyboard window, including hidden-window checks. On Ubuntu provide GLFW, GL and X11 libraries. Use headless evaluation for machines without a display. Video recording also requires an OpenGL backend.
- `bash scripts/setup.sh` creates a project-local virtual environment and checks dependency compatibility. Source `.venv/bin/activate` in each new shell. Online installation reads the pinned PyTorch index, PyPI and two Git revisions in the script. An offline mirror with all matching wheels and build requirements can be selected with `G1_WHEELHOUSE`.

## Install assets

Place authorized ZIP files in a shared directory. Do not unzip them manually.

```bash
python scripts/download_assets.py --directory ..
python scripts/download_assets.py --directory .. --training
```

The first command is sufficient for all five playback modes. The second also installs `g1-train-v1.zip`. With a trusted hosted release, replace `--directory ..` with `--base-url "$G1_ASSET_URL"`. Point it at the directory containing the ZIP files. This candidate has no public download endpoint. The installer checks both the ZIP and its members against SHA-256 values in the source tree. Back up changed files before using `--force`.

## Diagnose

```bash
python scripts/download_assets.py
python -m pytest -q
python scripts/evaluate.py --task walk --steps 100
python scripts/play.py --task soccer --smoke-steps 12
```

The first command rechecks existing assets. The tests require no external weights. The third command uses no viewer. The last opens a hidden GLFW context and exits after 12 control ticks. First use may take minutes while Warp compiles kernels. For the interactive viewer, unset any forced headless backend or launch with `MUJOCO_GL=glfw`. A CPU run can be slower than wall time.

The original ball contact pair has zero torsional friction and 0.04 m rolling friction in playback. MuJoCo Warp warns about the zero coefficient and limited capsule–cylinder contacts. These settings are retained for compatibility. Treat non-finite states and reported faults as failures. See [architecture](architecture.md).
