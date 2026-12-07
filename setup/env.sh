# Environment for every command in this repo (sourced): elan, HF cache, the venv and PYTHONPATH, all under /data.
export ELAN_HOME=/data/elan
export HF_HOME=/data/hf
export UV_CACHE_DIR=/data/uv_cache
export XDG_CACHE_HOME=/data/cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export PATH=/data/elan/bin:$HOME/.local/bin:$PATH
export PYTHONPATH=${ARL_ROOT:-/data/ARL_Project}
[ -f /data/venv/bin/activate ] && . /data/venv/bin/activate
