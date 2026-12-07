# Box env for the held-out unlikeliness run (arl-unl2): pull_verifier backends file and 12 local REPLs.
export ARL_LEAN_BACKENDS_FILE=/data/lean_backends.txt ARL_LEAN_LOCAL_WORKERS=12
export ARL_MAX_ENVS=2 ARL_RECYCLE_AFTER=100 ARL_ABORT_SKIP=${ARL_ABORT_SKIP:-banned}
