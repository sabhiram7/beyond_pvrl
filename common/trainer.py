"""The RL loop for one run on one GPU: sample G completions per prompt with vLLM through the current
LoRA adapter, verify them with Lean, turn verdicts into per-token advantages with the run's credit
function, take one optimizer step, log, checkpoint. Resumes from the latest checkpoint in run_dir.

    python -m common.trainer --config common/configs/pvrl.json --run_dir /data/runs/pvrl_s0 [--max_steps 20]
"""
from __future__ import annotations

import argparse
import gzip
import importlib
import json
import os
import shutil
import time

import numpy as np
import torch

from common.checkpoint import export_adapter, latest, restore, save
from common.data import load_jsonl
from common.group_filter import informative
from common.lr_schedule import lr_factor
from common.prompt_format import prompt_ids as encode_prompt
from common.rollouts import make_rollout, to_record
from common.step_metrics import check_abort, process_share, rollout_stats
from common.train_config import RUNTIME_KEYS, TrainConfig


def load_factory(spec: str):
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def sample_seed(seed: int, step: int, i: int) -> int:
    return int(np.random.SeedSequence([seed, step, i]).generate_state(1)[0] % (2 ** 31))


def prompt_order(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng([seed, epoch]).permutation(n)


def verify_rollouts(verifier, rollouts, cfg):
    codes, offs = [r.code for r in rollouts], [r.proof_offset for r in rollouts]
    if cfg.tactics_mode == "same_call":
        res = verifier.verify_many(codes, cfg.lean_timeout, all_tactics=True, proof_offsets=offs)
    else:
        res = verifier.verify_many(codes, cfg.lean_timeout, all_tactics=False, proof_offsets=offs)
        idx = [k for k, v in enumerate(res) if not v.timed_out and not v.crashed]
        extra = verifier.verify_many([codes[k] for k in idx], 60.0, all_tactics=True,
                                     proof_offsets=[offs[k] for k in idx])
        for k, e in zip(idx, extra):
            if not e.timed_out and not e.crashed:
                res[k].tactics = e.tactics
    for r, v in zip(rollouts, res):
        r.verify = v


def write_annotated(path: str, groups, advs):
    from pvrl.credit import annotate
    with open(path, "w") as f:
        for grp, ga in list(zip(groups, advs))[:3]:
            a_out = [float(np.median(a)) if len(a) else 0.0 for a in ga]
            for r, a, ao in zip(grp, ga, a_out):
                f.write(f"### {r.problem_id} passed={r.verify.passed} reason={r.verify.reason} a_out~{ao:+.3f}\n")
                f.write(annotate(r, a, ao) + "\n\n")


def run(cfg: TrainConfig):
    os.makedirs(f"{cfg.run_dir}/rollouts", exist_ok=True)
    os.makedirs(f"{cfg.run_dir}/annotated", exist_ok=True)
    cfg_path = f"{cfg.run_dir}/config.json"
    if os.path.exists(cfg_path) and json.load(open(cfg_path)) != json.loads(cfg.to_json()):
        old = json.load(open(cfg_path))
        new = json.loads(cfg.to_json())
        diff = {k for k in set(old) | set(new) if old.get(k) != new.get(k)}
        if diff - RUNTIME_KEYS:
            raise SystemExit(f"config differs from the run's saved config in {sorted(diff - RUNTIME_KEYS)}")
        print(f"[trainer] resuming with other runtime settings: {sorted(diff)}", flush=True)
    open(cfg_path, "w").write(cfg.to_json())
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(3)

    from transformers import AutoTokenizer
    from common.policy import load_policy
    from common.sampler import Sampler
    from common.tokens import TokenBytes
    from common.train_step import train_on
    from common.verifier import make_verifier

    tok = AutoTokenizer.from_pretrained(cfg.model)
    tb = TokenBytes(tok)
    problems = load_jsonl(cfg.train_data)
    per_epoch = len(problems) // cfg.prompts_per_step
    total = cfg.total_steps or cfg.epochs * per_epoch
    sampler = Sampler(cfg.model, cfg.vllm_memory, cfg.max_model_len, cfg.lora_rank, cfg.seed, cfg.swap_gpu)
    if cfg.swap_gpu:
        from common.gpu_swap import to_sampling, to_training
        sampler.sleep()
    resume = latest(cfg.run_dir)
    model = load_policy(cfg.model, cfg.lora_rank, cfg.lora_alpha, cfg.lora_targets, resume or cfg.init_adapter or None)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(cfg.lr_schedule, s, total, cfg.lr_tail))
    step = restore(resume, opt, sched) if resume else 0
    verifier = make_verifier(cfg.lean_workers)
    credit = load_factory(cfg.credit)(**cfg.credit_args)
    forker = None
    if cfg.fork:
        fork_args = {k: v for k, v in cfg.fork.items() if k != "spec"}
        forker = load_factory(cfg.fork.get("spec", "plan.fork:factory"))(**fork_args)
    adapter_root = f"{cfg.adapter_dir}/{os.path.basename(cfg.run_dir.rstrip('/'))}"
    history_path = f"{cfg.run_dir}/metrics.jsonl"
    history = [json.loads(x) for x in open(history_path)] if os.path.exists(history_path) else []
    history = [h for h in history if h["step"] <= step]
    with open(history_path + ".tmp", "w") as f:
        f.writelines(json.dumps(h) + "\n" for h in history)
    os.replace(history_path + ".tmp", history_path)
    stop_at = min(total, cfg.max_steps) if cfg.max_steps else total
    from common.train_step import probe_memory
    print(f"[trainer] memory probe peak {probe_memory(model, cfg, tok.pad_token_id):.1f} GiB", flush=True)
    print(f"[trainer] config {cfg.digest()} start step {step} / {stop_at} (total {total})", flush=True)

    while step < stop_at:
        t0 = time.time()
        epoch, k = divmod(step, per_epoch)
        idx = prompt_order(len(problems), cfg.seed, epoch)[k * cfg.prompts_per_step:(k + 1) * cfg.prompts_per_step]
        batch = [problems[i] for i in idx]
        adapter = f"{adapter_root}/step_{step:05d}"
        export_adapter(model, adapter)
        if cfg.swap_gpu:
            to_sampling(model, sampler)
            t0_swap = time.time() - t0
        prompt_ids = [encode_prompt(tok, p["prompt"]) for p in batch]
        seeds = [sample_seed(cfg.seed, step, i) for i in range(len(batch))]
        samples = sampler.generate(prompt_ids, cfg.group_size, cfg.temperature, cfg.top_p, cfg.max_tokens,
                                   seeds, adapter)
        t_gen = time.time()
        groups = [[make_rollout(p, ids, s, tb) for s in ss] for p, ids, ss in zip(batch, prompt_ids, samples)]
        flat = [r for g in groups for r in g]
        verify_rollouts(verifier, flat, cfg)
        t_ver = time.time()
        t_c0 = time.time()
        advs = raw_advs = [credit(g, verifier) for g in groups]
        t_c1 = time.time()
        forks, fork_advs, fork_m = [], [], {}
        if forker is not None:
            from common.fork_phase import fork_phase
            advs, forks, fork_advs, fork_m = fork_phase(forker, groups, advs, sampler, adapter, tb, verifier,
                                                        verify_rollouts, cfg, step, sample_seed, credit)
        mixed = [(r, a) for g, ga in zip(groups, raw_advs) if len({x.verify.passed for x in g}) > 1 for r, a in zip(g, ga)]
        credit_m = {"t_credit_fn": t_c1 - t_c0, "proc_share": process_share(mixed + list(zip(forks, fork_advs))),
                    "proc_share_all": process_share([p for g, ga in zip(groups, raw_advs) for p in zip(g, ga)])}
        if cfg.swap_gpu:
            t1_swap = time.time()
            to_training(model, sampler)
            credit_m["t_swap"] = t0_swap + time.time() - t1_swap
        t_cred = time.time()
        train_r, train_a = flat + forks, [a for ga in advs for a in ga] + fork_advs
        if cfg.drop_uniform or cfg.drop_zero:
            train_r, train_a = informative(groups, advs, forks, fork_advs, cfg.drop_zero)
        torch.cuda.reset_peak_memory_stats()
        stats = train_on(model, opt, sched, train_r, train_a, cfg, tok.pad_token_id)
        stats.update(gpu_alloc_peak=torch.cuda.max_memory_allocated() / 2 ** 30,
                     gpu_reserved_peak=torch.cuda.max_memory_reserved() / 2 ** 30)
        step += 1
        t_train = time.time()
        mism = sum(r.completion != tok.decode(r.token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                   for r in flat if not r.truncated)
        m = {"step": step, **rollout_stats(groups), **stats, "decode_mismatch": mism, "unknown_tokens": tb.unknown,
             **fork_m, **credit_m, "t_gen": t_gen - t0, "t_verify": t_ver - t_gen, "t_credit": t_cred - t_ver,
             "t_train": t_train - t_cred, "t_step": t_train - t0}
        if cfg.drop_uniform or cfg.drop_zero:
            m["train_rollouts"] = len(train_r)
            kept = {id(x) for x in train_r}
            m["groups_kept"] = sum(any(id(r) in kept for r in g) for g in groups) / max(1, len(groups))
        history.append(m)
        with open(history_path, "a") as f:
            f.write(json.dumps(m) + "\n")
        with gzip.open(f"{cfg.run_dir}/rollouts/step_{step:05d}.jsonl.gz", "wt") as f:
            for r, a in zip(flat, [a for ga in advs for a in ga]):
                f.write(json.dumps(to_record(r, a), ensure_ascii=False) + "\n")
        if forks:
            with gzip.open(f"{cfg.run_dir}/rollouts/forks_{step:05d}.jsonl.gz", "wt") as f:
                for r, a in zip(forks, fork_advs):
                    f.write(json.dumps({**to_record(r, a[r.given_tokens:] if len(a) > r.given_tokens else a),
                                        "given_tokens": r.given_tokens, "parent": r.parent}, ensure_ascii=False) + "\n")
        if step % 10 == 1:
            write_annotated(f"{cfg.run_dir}/annotated/step_{step:05d}.txt", groups, advs)
        shutil.rmtree(adapter, ignore_errors=True)
        if step % cfg.ckpt_every == 0 or step == stop_at:
            save(cfg.run_dir, step, model, opt, sched)
        if step % cfg.keep_adapter_every == 0 or step == total:
            export_adapter(model, f"{cfg.run_dir}/adapters/step_{step:05d}")
        print(f"[trainer] step {step} reward {m['reward']:.3f} kl {m['kl']:.4f} gap {m['logprob_gap']:.4f} "
              f"len {m['completion_len']:.0f} t {m['t_step']:.0f}s (gen {m['t_gen']:.0f} ver {m['t_verify']:.0f} "
              f"train {m['t_train']:.0f})", flush=True)
        aborts = check_abort(history, cfg.timeout_calib)
        if aborts:
            open(f"{cfg.run_dir}/ABORT", "w").write(json.dumps({"step": step, "rules": aborts}))
            save(cfg.run_dir, step, model, opt, sched)
            raise SystemExit(f"abort rules fired: {aborts}")
    if step >= total:
        open(f"{cfg.run_dir}/DONE", "w").write(str(step))
    else:
        open(f"{cfg.run_dir}/STOPPED", "w").write(str(step))
    verifier.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max_steps", type=int)
    ap.add_argument("--run_dir")
    ap.add_argument("--set", nargs="*", default=[], help="key=json_value overrides, e.g. lr=1e-4")
    a = ap.parse_args()
    extra = {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}
    run(TrainConfig.load(a.config, max_steps=a.max_steps, run_dir=a.run_dir, **extra))


if __name__ == "__main__":
    main()
