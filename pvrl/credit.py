"""PVRL's credit function: phi in {1, d1, d2} per tactic with first-error propagation, process
advantage phi - mean(g) placed on each tactic's first token, added to the group-relative outcome advantage.

The defaults are the PVRL baseline as run (span containment, timeout -> no process term); the other
settings are kept as switches of the same rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.advantages import outcome_advantage, rewards
from common.code import build_code
from common.tokens import token_covering
from pvrl.segment import Tactic, error_starts, first_error_index, lean_tactics, lines_with_starts, text_tactics


@dataclass(frozen=True)
class PvrlConfig:
    d1: float = -0.05
    d2: float = -0.1
    attrib: str = "contain"
    first_error: bool = True
    placement: str = "first"
    use_outcome: bool = True
    use_process: bool = True
    tail: bool = True


@dataclass
class Analysis:
    tactics: list[Tactic] = field(default_factory=list)
    phis: list[float] = field(default_factory=list)
    first_error: int | None = None
    n_errors: int = 0
    unattributable: bool = False
    no_process: bool = False


def analyse(r, cfg: PvrlConfig) -> Analysis:
    vr = r.verify
    if vr is None or vr.timed_out or vr.crashed:
        return Analysis(no_process=True)
    proof = r.proof
    code, off = (r.code, r.proof_offset) if r.code else build_code(r, proof)
    tactics = lean_tactics(vr, off, len(proof))
    if vr.passed:
        return Analysis(tactics, [1.0] * len(tactics))
    errs = [e for e in error_starts(vr, code, off, proof)]
    in_proof = [min(e, max(len(proof) - 1, 0)) for e in errs if 0 <= e <= len(proof)]
    j = first_error_index(tactics, in_proof, cfg.attrib, len(proof))
    if j is None and in_proof and cfg.tail:
        tactics = _with_text(tactics, proof, min(in_proof))
        j = first_error_index(tactics, in_proof, cfg.attrib, len(proof))
    if not cfg.first_error:
        hit = [any(t.start <= e < t.end for e in in_proof) for t in tactics]
        return Analysis(tactics, [cfg.d2 if h else cfg.d1 for h in hit], j, len(errs), bool(in_proof) and j is None)
    if j is None:
        return Analysis(tactics, [cfg.d1] * len(tactics), None, len(errs), bool(in_proof))
    s_j = tactics[j].start
    if cfg.tail:
        tactics = _with_text(tactics, proof, min(e for e in in_proof if e >= s_j))
    phis = [cfg.d1 if t.start < s_j else cfg.d2 for t in tactics]
    return Analysis(tactics, phis, j, len(errs), False)


def _with_text(tactics: list[Tactic], proof: str, after: int) -> list[Tactic]:
    """Adds layout-based tactics from the line containing `after` on (parse errors, aborted tails)."""
    extra = text_tactics(proof, after, lines_with_starts(proof, tactics))
    known = {t.start for t in tactics}
    return sorted(tactics + [t for t in extra if t.start not in known], key=lambda t: t.start)


def _token_sets(r, tactics: list[Tactic], placement: str, proof_len: int) -> list[list[int]]:
    offs = r.token_offsets
    if placement == "first":
        return [[k] if (k := token_covering(offs, t.start)) is not None else [] for t in tactics]
    out = []
    for i, t in enumerate(tactics):
        end = tactics[i + 1].start if i + 1 < len(tactics) else proof_len
        ks = [k for k, (s, e) in enumerate(offs) if e > s and s < end and e > t.start]
        out.append(ks[-1:] if placement == "last" else ks)
    return out


def rollout_advantage(r, a_out: float, mean_g: float, an: Analysis, cfg: PvrlConfig) -> tuple[np.ndarray, int]:
    adv = np.full(len(r.token_ids), a_out if cfg.use_outcome else 0.0, dtype=float)
    if not cfg.use_process or an.no_process:
        return adv, 0
    used, collisions = set(), 0
    for ks, phi in zip(_token_sets(r, an.tactics, cfg.placement, len(r.proof)), an.phis):
        for k in ks:
            if k >= len(adv):
                continue
            if cfg.placement == "first" and k in used:
                collisions += 1
                continue
            used.add(k)
            adv[k] += phi - mean_g
    return adv, collisions


def compute_with_info(group, verifier=None, cfg: PvrlConfig = PvrlConfig(), analyse_fn=analyse):
    g = rewards(group)
    a_out = outcome_advantage(g)
    mean_g = float(g.mean()) if len(g) else 0.0
    advs, infos = [], []
    for r, a in zip(group, a_out):
        an = analyse_fn(r, cfg)
        adv, coll = rollout_advantage(r, float(a), mean_g, an, cfg)
        advs.append(adv)
        infos.append({"analysis": an, "collisions": coll})
    return advs, infos


def compute_token_advantages(group, verifier=None, cfg: PvrlConfig = PvrlConfig()) -> list[np.ndarray]:
    return compute_with_info(group, verifier, cfg)[0]


def factory(**kwargs):
    cfg = PvrlConfig(**kwargs)
    return lambda group, verifier=None, _cfg=None: compute_token_advantages(group, verifier, cfg)


def annotate(r, adv: np.ndarray, a_out: float) -> str:
    """The completion with ⟦+0.75⟧ before every token whose advantage differs from the outcome term."""
    text, out, last = r.completion, [], 0
    for k, (s, e) in enumerate(r.token_offsets):
        if k < len(adv) and abs(adv[k] - a_out) > 1e-9:
            out.append(text[last:s] + f"⟦{adv[k] - a_out:+.3f}⟧")
            last = s
    out.append(text[last:])
    return "".join(out)
