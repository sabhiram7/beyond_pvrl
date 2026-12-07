#!/bin/bash
# Builds the run environment on a fresh 8x box in ~10 min. Runs on the box, detached:
#   ssh arl-8x 'setsid nohup bash /data/box_setup_8x.sh > /data/logs/setup.log 2>&1 < /dev/null &'
# Expects /data/arl.bundle (repo, sent from the laptop). Lean (elan, Mathlib fork, REPL cache) and the
# datasets are pushed from vivi by scripts/push_8x.sh into /data/{elan,mathlib4,lean_cache,datasets};
# this script waits for its marker. Python env and the model download run meanwhile.
# Ends with /data/logs/SETUP_OK (timings inside) or /data/logs/SETUP_FAILED.
set -u
COMMIT=${COMMIT:-HEAD}
MODEL=${MODEL:-kfdong/STP_model_Lean_0320}
mkdir -p /data/logs
T0=$(date +%s)
t() { echo "$(date '+%F %T') +$(( $(date +%s) - T0 ))s $*"; }
fail() { t "FAILED: $*"; echo "$*" > /data/logs/SETUP_FAILED; exit 1; }

t "start: $(nproc) cpus, $(free -g | awk '/Mem/ {print $2}') GB RAM, $(nvidia-smi -L | wc -l) gpus, $(df -h /data | awk 'NR==2 {print $4}') free on /data"
command -v zstd > /dev/null || sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q zstd > /dev/null 2>&1 || fail "zstd install"
touch /data/logs/ZSTD_OK

rm -rf /data/ARL_Project
git clone -q /data/arl.bundle /data/ARL_Project && git -C /data/ARL_Project checkout -q "$COMMIT" || fail "repo"
cp /data/ARL_Project/setup/env.sh /data/env.sh
t "repo at $(git -C /data/ARL_Project rev-parse --short HEAD)"

curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1 || fail "uv install"
export UV_CACHE_DIR=/data/uv_cache PATH=$HOME/.local/bin:$PATH
(
  uv venv -q /data/venv --python 3.11 && uv pip install -q --python /data/venv/bin/python -r /data/ARL_Project/setup/requirements.lock pytest
) > /data/logs/setup_venv.log 2>&1 &
VENV=$!
(
  HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=/data/hf uv tool run --from "huggingface_hub[hf_transfer]" hf download "$MODEL" --local-dir "/data/models/$(basename "$MODEL")"
) > /data/logs/setup_model.log 2>&1 &
DL=$!

wait $VENV || fail "venv (see setup_venv.log)"
t "venv done"
wait $DL || fail "model download (see setup_model.log)"
t "model done"
until [ -e /data/LEAN_PUSHED ]; do sleep 5; done
t "lean + datasets pushed"
(cd /data && sha256sum -c --quiet lean_files.sha256) || fail "lean checksums"
. /data/env.sh
SP=$(python -c 'import lean_interact, os; print(os.path.dirname(lean_interact.__file__))')
mkdir -p "$SP/cache" && cp -a /data/lean_cache/. "$SP/cache/" || fail "lean_interact cache"
lean --version | grep -q 4.9.0-rc1 || fail "lean toolchain"
t "lean ready"

cd /data/ARL_Project || exit 1
python scripts/verifier_checks.py > /data/logs/setup_checks.log 2>&1 || fail "verifier checks (see setup_checks.log)"
python -c "import torch; assert torch.cuda.device_count() == ${GPUS:-8}, torch.cuda.device_count()" || fail "torch sees != ${GPUS:-8} gpus"
t "verifier checks ok"
t "SETUP_OK" | tee /data/logs/SETUP_OK
