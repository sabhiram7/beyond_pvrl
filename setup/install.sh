#!/bin/bash
# Builds the environment on one GPU machine with /data mounted: elan + Lean 4.9.0-rc1, Mathlib (DeepSeek fork 2f65ba7),
# the Python env, the eval sets and the STP model. Mathlib builds from source (the lake cache has no hit for this fork),
# about 45 min on 12 CPUs, in the background (log in /data/logs/mathlib_build.log).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /data/logs /data/models /data/datasets
cp "$HERE/env.sh" /data/env.sh
curl -LsSf https://astral.sh/uv/install.sh | sh
. /data/env.sh
curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --no-modify-path --default-toolchain leanprover/lean4:v4.9.0-rc1
git clone -b deepseek https://github.com/xinhjBrant/mathlib4 /data/mathlib4
git -C /data/mathlib4 checkout 2f65ba7f1a9144b20c8e7358513548e317d26de1
(cd /data/mathlib4 && nohup bash -c 'lake build Mathlib && lake build REPL' > /data/logs/mathlib_build.log 2>&1 &)
uv venv /data/venv --python 3.11
uv pip install --python /data/venv/bin/python -r "$HERE/requirements.lock" pytest
"$HERE/../scripts/fetch_datasets.sh"
"$HERE/../scripts/download_models.sh"
