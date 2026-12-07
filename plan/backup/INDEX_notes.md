## What is in each archive

All paths inside are relative to `/data3/venkatavks/` on vivi (see `<name>.list.txt` for the full file list). Extract with `tar --zstd -xf NAME.tar.zst` (or `zstd -dc NAME.tar.zst | tar -x`), each into its own empty directory.

| archive | contents | run / experiment |
|---|---|---|
| code | `repo.bundle` (`git clone repo.bundle` restores every branch), `uncommitted_tracked.patch`, `untracked.tar` (uncommitted new files, e.g. hard/mine_dsp.py; excludes outputs/), `COMMIT` | whole project |
| results | all eval sample files (`*.jsonl.gz`), verify `*.jsonl`, score/summary json, `results_*.md` for the 8x eval (`arl_outputs/8x/outputs`), hard runs, strategy interim evals (`arl_outputs/strategy/step_*`, `score_step_*`); `arl_tmp` experiment outputs: ceiling_test, opener_test, model_scout, repair (repair pilot), repro_gap, closer_rescue, failure_audit, why_flat, gate, guided, averaging, eval_rehearsal; `arl_backup/stage/research/*.md` (copy of the repo's research notes) | 8x eval, hard, strategy, diagnostics |
| runlogs | per run: `train.log`, `metrics.jsonl`, `config.json`, rollouts, annotated, plus each box's `logs/` | grpo_s0/s1, grpotok_s0, ours_s0/s1, pvrl_s0/s1, randfork_s0, hard_s0 (arl-a100), rare_s1 and hard_s1_abandoned (arl-hard-s1), strategy_s0 and strategy_s0_v1_hinttrain |
| adapters_8x | LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`) of the final step (416) of every 8x run; 600 MB each, no optimizer states | the 8 runs above |
| adapters_hard | all saved `adapters/step_*` of hard_s0 (100..500) and rare_s1 (100..500) plus the newest `ckpt/step_*` of each. Snapshot of live runs; rerun to refresh | hard runs |
| adapters_strategy | strategy_s0 adapters steps 100,200,300,400 (vivi copy in `arl_outputs/strategy/runs/strategy_s0/adapters`; verified identical in size and config to arl-gen `/data/runs/strategy_s0/adapters`), plus the newest ckpt of each strategy run on vivi | strategy |
| datasets | `arl_stage/datasets` (train_10k, train_hard, train_rare, sign8, strategy menus, ds, rare_mined, stp_assets, teacher_dsp, SOURCE.txt), no Lean or Mathlib | training data |

Base model: `kfdong/STP_model_Lean_0320` (adapters are LoRA on top of it).

## Headline numbers (from research/*.md and results_8x.md, MiniF2F-test, n=64, pass@1 / pass@8 / pass@32)

- 8x eval: base 41.43 / 52.15 / 54.82; pvrl_s0 43.13 / 52.82 / 55.53; ours_s0 43.26 / 52.87 / 55.61 (+0.79 pass@32 vs base, CI [-0.39, 2.05]); grpo_s0 43.26 / 52.21 / 54.39; randfork_s0 43.01 / 52.63 / 55.45. ProofNet pass@1 about 8.4 base vs 9.3-9.7 trained. Gains are pass@1 only; pass@32 is flat within CI.
- strategy_s0 interim (research/strategy_interim.md): step 200 43.04 / 52.51 / 55.23 / 56.97 (pass@64); step 400 42.77 / 52.31 / 54.25 / 55.33. Nothing beats pvrl_s0.
- ceiling_test: 13 of the 106 zero-pass problems got at least one strict pass in 1,024 samples; 93 got none.
- opener_test: forcing the opener solves 9 of 106 zero-set problems vs 7.8 expected from free sampling; not worth a headline method.
- repair_pilot: repair fixes 21.4% on mid-band problems vs 36.9% for a fresh sample; -0.63 pp pass@32 at matched budget (-1.42 pp token-matched); repair unlocks nothing.
- headline_v2: 42.5% of base failures are certified-plan-failed-leaf; 28.3% are one claim away; 76% of all-fail groups contain one (basis of the fork-at-certified-leaf method).
- model_scout: DeepSeek-Prover-V2-7B compared with STP as a base (research/model_scout.md).
- The hard runs (hard_s0, rare_s1) were still training when snapshotted; see research/hard_training_plan.md.
