"""The extra Lean calls for one failed rollout (skeleton, refutation attempts, leave-one-out
removals) and how their messages turn into per-claim verdicts. Every unclear outcome (timeout,
parse error, unreached attempt) resolves to the verdict that carries no extra penalty."""
from __future__ import annotations

from dataclasses import dataclass, field

from plan.analysis import Analysis, build
from plan.attribution import attribute, block_status
from plan.code import is_error, is_parse_error, line_starts, message_pos
from plan.config import PlanCreditConfig
from plan.edits import Segment, apply_edits, map_back
from plan.necessity import _reads_context, scope_tokens
from plan.ptypes import message_field
from plan.refute import Attempt, attempt_edits, read_attempts
from plan.skeleton import removal_edits, skeleton_edits


RESOURCE_ERRORS = ("heartbeat", "deterministic timeout", "maximum recursion")


@dataclass
class Request:
    key: str  # skeleton | neg | sc | rm<item id>
    code: str
    timeout: float
    segs: list[Segment]
    attempts: list[Attempt] = field(default_factory=list)
    offset: int = 0


@dataclass
class Verdict:
    valid: bool = False
    sufficient: bool | None = None
    sk_status: dict[int, str] = field(default_factory=dict)
    stmt_error: set[int] = field(default_factory=set)
    refuted: dict[int, str] = field(default_factory=dict)  # item -> neg | sc | neg+sc
    tested: set[int] = field(default_factory=set)
    unreached: set[int] = field(default_factory=set)
    vacuous_context: set[int] = field(default_factory=set)
    removal_unneeded: set[int] = field(default_factory=set)
    necessary: dict[int, bool] = field(default_factory=dict)
    lean_calls: int = 0
    lean_seconds: float = 0.0
    timeouts: int = 0


def _request(an: Analysis, key: str, edits, timeout: float, cfg: PlanCreditConfig, attempts=()) -> Request:
    text, segs = apply_edits(an.proof, edits)
    code, offset = build(an.rollout, text, cfg)
    return Request(key, code, timeout, segs, list(attempts), offset)


def _removal_ok(an: Analysis, item_id: int) -> bool:
    """Leave-one-out is only meaningful if every context-reading tactic stays in the skeleton."""
    tree = an.tree
    sorried = [it.claim.value for it in tree.claims() if it.claim.value]
    sorried += [(tree.items[it.claim.bullet_item].start, tree.items[it.claim.bullet_item].end)
                for it in tree.claims() if it.claim.bullet_item is not None]
    toks = scope_tokens(tree, tree.items[item_id], through_rebinding=True)
    readers = [t for k, t in enumerate(toks) if _reads_context(toks, k)]
    return all(not (s <= t.start < e) for t in readers for s, e in sorried)


def plan_requests(an: Analysis, cfg: PlanCreditConfig) -> list[Request]:
    if an.passed or an.abstain or cfg.mode != "plan" or not an.tree.claims():
        return []
    tree, sk = an.tree, skeleton_edits(an.tree)
    reqs = [_request(an, "skeleton", sk, cfg.skeleton_timeout, cfg)]
    tested = [(tree.items[i], f) for i, f in an.facts.items() if f.test_truth]
    neg_plans = [(it, f.clears) for it, f in tested if f.neg_ok]
    sc_plans = [(it, ()) for it, _ in tested]
    if cfg.use_truth and cfg.use_neg and neg_plans:
        ed, at = attempt_edits(tree, neg_plans, ("neg", "false"), cfg.refute_heartbeats, cfg.sc_num_inst, cfg.sc_max_size)
        reqs.append(_request(an, "neg", sk + ed, cfg.refute_timeout, cfg, at))
    if cfg.use_truth and cfg.use_slim_check and sc_plans:
        ed, at = attempt_edits(tree, sc_plans, ("sc",), cfg.refute_heartbeats, cfg.sc_num_inst, cfg.sc_max_size)
        reqs.append(_request(an, "sc", sk + ed, cfg.refute_timeout, cfg, at))
    if cfg.use_necessity and cfg.necessity_removal:
        implicit = [i for i, f in an.facts.items() if f.usage == "implicit" and _removal_ok(an, i)]
        for i in implicit[:cfg.max_removal_checks]:
            ed = removal_edits(tree, i)
            if ed is not None:
                reqs.append(_request(an, f"rm{i}", ed, cfg.removal_timeout, cfg))
    return reqs


INFO = ("info", "information", "3", "trace")


def _mapped(req: Request, vr):
    """(errors as (orig pos, tag, text), info texts) of a result on an edited proof."""
    starts = line_starts(req.code)
    errors, infos = [], set()
    for m in vr.messages or []:
        pos = message_pos(m, starts, req.offset)
        pos = -1 if pos is None else pos
        orig, tag = map_back(req.segs, pos)
        text = str(message_field(m, "text", ""))
        if is_error(m):
            errors.append((orig, tag, text))
        elif str(message_field(m, "severity", "")).lower() in INFO:
            infos.add(text.strip())
    return errors, infos


def _broken(vr, errors) -> bool:
    return vr.timed_out or any(is_parse_error({"severity": "error", "text": t}) for _, _, t in errors)


def judge(an: Analysis, reqs: list[Request], results: list, cfg: PlanCreditConfig) -> Verdict:
    v = Verdict(lean_calls=len(reqs))
    by_key = dict(zip((r.key for r in reqs), zip(reqs, results)))
    v.lean_seconds = sum(getattr(r, "seconds", 0.0) or 0.0 for r in results)
    v.timeouts = sum(bool(getattr(r, "timed_out", False)) for r in results)
    if "skeleton" in by_key:
        req, vr = by_key["skeleton"]
        errors, _ = _mapped(req, vr)
        if not _broken(vr, errors):
            ev = attribute(an.tree, [(p, t) for p, _, t in errors])
            v.valid, v.sufficient = True, not errors
            v.sk_status = block_status(an.tree, ev)
            for i in an.facts:
                c = an.tree.items[i].claim
                if any(c.stmt[0] <= p < c.stmt[1] for p in ev.own.get(i, [])):
                    v.stmt_error.add(i)
    outcomes: dict[tuple[str, int], str] = {}
    for key in ("neg", "sc"):
        if key not in by_key or not v.valid:
            continue
        req, vr = by_key[key]
        errors, infos = _mapped(req, vr)
        by_tag: dict[str, list[str]] = {}
        for _, tag, text in errors:
            if tag:
                by_tag.setdefault(tag, []).append(text)
        out = read_attempts(req.attempts, by_tag, set() if vr.timed_out else infos)
        for a in req.attempts:
            if a.kind == "false" and any(h in t for t in by_tag.get(a.tag, []) for h in RESOURCE_ERRORS):
                out[(a.kind, a.claim_item)] = "unreached"
        outcomes.update(out)
    for i, f in an.facts.items():
        if not f.test_truth or not v.valid:
            continue
        neg, false, sc = (outcomes.get((k, i), "unreached") for k in ("neg", "false", "sc"))
        reached = [x for x, on in ((neg, cfg.use_neg), (sc, cfg.use_slim_check)) if on]
        if reached and all(x == "unreached" for x in reached):
            v.unreached.add(i)
            continue
        v.tested.add(i)
        hits = []
        if neg == "proved" and false == "failed":
            hits.append("neg")
        if neg == "proved" and false == "proved":
            v.vacuous_context.add(i)
        if sc == "proved":
            hits.append("sc")
        if hits:
            v.refuted[i] = "+".join(hits)
    for i, f in an.facts.items():
        key = f"rm{i}"
        if key in by_key and v.valid:
            req, vr = by_key[key]
            errors, _ = _mapped(req, vr)
            if v.sufficient and not errors and not _broken(vr, errors):
                v.removal_unneeded.add(i)
        v.necessary[i] = f.usage != "unused" and i not in v.removal_unneeded
    return v
