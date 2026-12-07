export ARL_LEAN_BACKENDS_FILE=/data/lean_backends.txt ARL_LEAN_LOCAL_WORKERS=12
# Box env for the unlikeliness run (arl-unl): pull_verifier backends file and 12 local REPLs.
export ARL_MAX_ENVS=2 ARL_RECYCLE_AFTER=100 ARL_ABORT_SKIP=banned,reward_at_100,logprob_gap,kl
