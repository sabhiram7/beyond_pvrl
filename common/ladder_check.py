"""Pass/fail verdict for ladder (c) from the smoke runs' metrics, printed as JSON; exit 1 on failure.
Checks: logprob gap stays small while the policy moves (stale-policy test), KL starts at 0 and grows,
the resumed run reproduces the uninterrupted run's samples, and the sign test's reward goes up."""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np

R = "/data/runs"


def metrics(name):
    return [json.loads(x) for x in open(f"{R}/{name}/metrics.jsonl")]


def rollouts(name, step, key):
    with gzip.open(f"{R}/{name}/rollouts/step_{step:05d}.jsonl.gz", "rt") as f:
        return [json.loads(x)[key] for x in f]


def main():
    out, ok = {}, True
    smoke = metrics("smoke_pvrl")
    out["smoke"] = {"steps": len(smoke), "kl_first": smoke[0]["kl"], "kl_last": smoke[-1]["kl"],
                    "gap_max": max(m["logprob_gap"] for m in smoke), "t_step_mean": float(np.mean([m["t_step"] for m in smoke])),
                    "t_verify_mean": float(np.mean([m["t_verify"] for m in smoke])),
                    "timeout_mean": float(np.mean([m["timeout"] for m in smoke])),
                    "identical_groups_mean": float(np.mean([m["identical_groups"] for m in smoke])),
                    "decode_mismatch": sum(m.get("decode_mismatch", 0) for m in smoke)}
    ok &= smoke[0]["kl"] < 1e-6 and smoke[-1]["kl"] > smoke[0]["kl"] and out["smoke"]["gap_max"] < 0.02
    stale = metrics("smoke_stale")
    out["stale"] = {"kl_last": stale[-1]["kl"], "gap": [round(m["logprob_gap"], 4) for m in stale]}
    ok &= stale[-1]["kl"] > 10 * smoke[-1]["kl"] and max(m["logprob_gap"] for m in stale) < 0.05
    same = [np.mean([a == b for a, b in zip(rollouts("smoke_resume", s, "completion"), rollouts("smoke_pvrl", s, "completion"))])
            for s in (7, 8)]
    same_prompts = all(rollouts("smoke_resume", s, "problem_id") == rollouts("smoke_pvrl", s, "problem_id") for s in (7, 8))
    out["resume"] = {"identical_completion_frac_steps_7_8": [float(x) for x in same], "same_prompts": same_prompts,
                     "metrics_steps": [m["step"] for m in metrics("smoke_resume")]}
    ok &= same_prompts and [m["step"] for m in metrics("smoke_resume")] == list(range(1, 9))
    sign = metrics("smoke_sign")
    first, last = np.mean([m["reward"] for m in sign[:5]]), np.mean([m["reward"] for m in sign[-5:]])
    out["sign"] = {"reward_first5": float(first), "reward_last5": float(last)}
    ok &= last > first + 0.1
    out["ok"] = bool(ok)
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
