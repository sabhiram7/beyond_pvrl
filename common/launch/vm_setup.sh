#!/bin/bash
# Prepares a CPU-only Lean VM: lean python deps only (no torch), then waits for scripts/push_8x.sh from vivi to stream
# the toolchain, Mathlib fork and REPL cache into /data. Same layout as box_setup_8x.sh. Expects /data/arl.bundle.
#   ssh <vm> 'setsid nohup bash /data/vm_setup.sh > /data/logs/setup.log 2>&1 < /dev/null &'
set -u
mkdir -p /data/logs
fail() { echo "FAILED: $*"; echo "$*" > /data/logs/SETUP_FAILED; exit 1; }
command -v zstd > /dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q zstd > /dev/null 2>&1 || fail zstd
touch /data/logs/ZSTD_OK
rm -rf /data/ARL_Project
git clone -q /data/arl.bundle /data/ARL_Project || fail repo
cp /data/ARL_Project/setup/env.sh /data/env.sh
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1 || fail uv
export UV_CACHE_DIR=/data/uv_cache PATH=$HOME/.local/bin:$PATH
uv venv -q /data/venv --python 3.11 || fail venv
grep -E '^(lean-interact|numpy|psutil|pydantic|rich|filelock|requests|tqdm)==' /data/ARL_Project/setup/requirements.lock > /data/req_vm.txt
uv pip install -q --python /data/venv/bin/python -r /data/req_vm.txt psutil || fail deps
until [ -e /data/LEAN_PUSHED ]; do sleep 5; done
(cd /data && sha256sum -c --quiet lean_files.sha256) || fail "lean checksums"
. /data/env.sh
SP=$(python -c 'import lean_interact, os; print(os.path.dirname(lean_interact.__file__))')
mkdir -p "$SP/cache" && cp -a /data/lean_cache/. "$SP/cache/" || fail "lean_interact cache"
lean --version | grep -q 4.9.0-rc1 || fail "lean toolchain"
cd /data/ARL_Project && python scripts/verifier_checks.py > /data/logs/setup_checks.log 2>&1 || fail "verifier checks"
touch /data/logs/SETUP_OK
echo SETUP_OK
