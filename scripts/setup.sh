#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "Install uv first. See docs/installation.md" >&2; exit 1; }
if [[ ! -x .venv/bin/python ]]; then uv venv --python 3.12 .venv; fi
export VIRTUAL_ENV=$PWD/.venv
PY=$VIRTUAL_ENV/bin/python
"$PY" -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12"'
if [[ -n "${G1_WHEELHOUSE:-}" ]]; then
    opts=(--offline --no-index --find-links "$G1_WHEELHOUSE" --python "$PY")
    uv pip install "${opts[@]}" hatchling editables setuptools
    uv pip install "${opts[@]}" --no-build-isolation --no-deps -r requirements.lock mjlab==1.6.0 supermimic==0.1.0 -e .
else
    uv pip install --python "$PY" --no-deps --index-url https://download.pytorch.org/whl/cu130 "$(grep "^torch==" requirements.lock)"
    grep -v "^torch==" requirements.lock | uv pip install --python "$PY" --no-deps -r -
    uv pip install --python "$PY" --no-deps -e . \
      'mjlab @ git+https://github.com/mujocolab/mjlab.git@8bb2bc9e187797689ec82c78c35019afd2fd0376' \
      'supermimic @ git+https://github.com/CuboiLeo/SuperMimic-Reproduced.git@d9be385b3eeb13a638fb33fb200d3bfd9be9839f'
fi
uv pip check --python "$PY"
echo "Activate with: source .venv/bin/activate"
