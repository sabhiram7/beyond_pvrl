"""What the training signal looked like, from the saved rollouts of the 8x runs: how many groups and
tokens carried a non-zero advantage, where fork positives landed, how hard the problems that got
positives were (pooled over the seed-0 arms, which see the same prompts at the same step), and
how often a fork rescued a group that no fresh sample of the same problem solved in any arm.

    python -m plan.diagnostics.why_flat.signal --runs outputs/8x/runs
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os

import numpy as np

SEED0 = ["grpo_s0", "pvrl_s0", "ours_s0", "randfork_s0", "grpotok_s0"]


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def groups_of(rows, G):
    return [rows[i:i + G] for i in range(0, len(rows), G)]


def load_run(run_dir, every):
    G = json.load(open(f"{run_dir}/config.json"))["group_size"]
    steps = sorted(glob.glob(f"{run_dir}/rollouts/step_*.jsonl.gz"))
    out = {}
    for p in steps[::every]:
        step = int(os.path.basename(p)[5:10])
        forks = f"{run_dir}/rollouts/forks_{step:05d}.jsonl.gz"
        out[step] = (groups_of(read(p), G), read(forks) if os.path.exists(forks) else [])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/8x/runs")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    runs = {n: load_run(f"{a.runs}/{n}", a.every) for n in SEED0 if os.path.exists(f"{a.runs}/{n}/metrics.jsonl")}
    # pooled difficulty of each (step, problem) across the seed-0 arms: fresh samples only
    pooled = collections.defaultdict(lambda: [0, 0])
    for n, d in runs.items():
        for step, (groups, _) in d.items():
            for g in groups:
                pid = g[0]["problem_id"]
                pooled[(step, pid)][0] += len(g)
                pooled[(step, pid)][1] += sum(r["verify"]["passed"] for r in g)
    rates = np.array([c / n for n, c in pooled.values()])
    print(f"training problems pooled over {len(runs)} seed-0 arms: {len(pooled)} (step, problem) pairs, "
          f"{np.mean([n for n, _ in pooled.values()]):.0f} samples each")
    edges = [0, 1e-9, 0.1, 0.25, 0.5, 0.75, 1 - 1e-9, 1.01]
    hist = np.histogram(rates, bins=edges)[0]
    print("  pooled pass-rate bins [0, (0,.1), [.1,.25), [.25,.5), [.5,.75), [.75,1), 1]:", hist.tolist(),
          [f"{100 * h / len(rates):.0f}%" for h in hist])
    for n, d in runs.items():
        npass = collections.Counter()
        tok_signal = tok_all = 0
        timeouts = total = 0
        pos_mass_by_bin = collections.Counter()
        fork_sets = collections.Counter()
        fork_tok_signal = fork_tok_all = 0
        bonus = []
        dead_rescued = dead_rescued_fresh_elsewhere = dead = 0
        dead_rescued_rate = []
        for step, (groups, forks) in d.items():
            by_parent = collections.defaultdict(list)
            for f in forks:
                by_parent[(f["problem_id"], f["parent"])].append(f)
            for g in groups:
                G = len(g)
                c = sum(r["verify"]["passed"] for r in g)
                npass[c] += 1
                total += G
                timeouts += sum(r["verify"]["timed_out"] for r in g)
                toks = sum(r["n_tokens"] for r in g)
                tok_all += toks
                if 0 < c < G:
                    tok_signal += toks
                pid = g[0]["problem_id"]
                pr = pooled[(step, pid)][1] / pooled[(step, pid)][0]
                b = np.searchsorted(edges, pr, side="right") - 1
                for r in g:
                    if r["adv_first"] > 0:
                        pos_mass_by_bin[b] += r["adv_first"] * r["n_tokens"]
                if c == 0:
                    dead += 1
                fs = [f for k in range(G) for f in by_parent.get((pid, k), [])]
                if fs:
                    fp = sum(f["verify"]["passed"] for f in fs)
                    fork_sets[fp] += 1
                    ft = sum(f["n_tokens"] - f["given_tokens"] for f in fs)
                    fork_tok_all += ft
                    if 0 < fp < len(fs):
                        fork_tok_signal += ft
                    k = fs[0]["parent"]
                    r = g[k]
                    rew = np.array([float(x["verify"]["passed"]) for x in g])
                    base_adv = 0.0 if rew.std(ddof=1) == 0 else (rew[k] - rew.mean()) / (rew.std(ddof=1) + 1e-4)
                    bonus.append(r["adv_first"] - base_adv)
                    if c == 0 and fp > 0:
                        dead_rescued += 1
                        dead_rescued_rate.append(fp / len(fs))
                        others = pooled[(step, pid)][1]
                        dead_rescued_fresh_elsewhere += int(others > 0)
        print(f"\n== {n}: {sum(npass.values())} groups; passes per group: {dict(sorted(npass.items()))}")
        print(f"  groups with signal (0<c<G): {100 * sum(v for c, v in npass.items() if 0 < c < max(npass)) / sum(npass.values()):.1f}%  "
              f"tokens with non-zero advantage: {100 * tok_signal / tok_all:.1f}%  timeouts (reward 0): {100 * timeouts / total:.1f}% of rollouts")
        tot_pos = sum(pos_mass_by_bin.values())
        print("  positive-advantage token mass by pooled pass-rate bin (0,.1),[.1,.25),[.25,.5),[.5,.75),[.75,1),1:",
              [f"{100 * pos_mass_by_bin[b] / tot_pos:.0f}%" for b in range(1, 7)])
        if fork_sets:
            nf = sum(fork_sets.values())
            print(f"  fork sets: {nf}; passes among the m forks: {dict(sorted(fork_sets.items()))} -> all-fail sets "
                  f"{100 * fork_sets[0] / nf:.0f}%, fork tokens with non-zero advantage {100 * fork_tok_signal / max(1, fork_tok_all):.0f}%, "
                  f"fork tokens / fresh tokens {fork_tok_all / tok_all:.2f}")
            bonus = np.array(bonus)
            print(f"  prefix bonus on parents: mean {bonus.mean():.3f}, >0 in {100 * (bonus > 1e-6).mean():.0f}% of fork sets, "
                  f"mean when >0 {bonus[bonus > 1e-6].mean() if (bonus > 1e-6).any() else 0:.3f}")
            print(f"  dead groups {dead}, rescued by a fork {dead_rescued} ({100 * dead_rescued / max(1, dead):.1f}%), of which the same "
                  f"problem was solved by a fresh sample of another seed-0 arm at the same step: {dead_rescued_fresh_elsewhere} "
                  f"({100 * dead_rescued_fresh_elsewhere / max(1, dead_rescued):.0f}%); mean fork pass rate in rescued dead sets "
                  f"{np.mean(dead_rescued_rate) if dead_rescued_rate else 0:.2f}")


if __name__ == "__main__":
    main()
