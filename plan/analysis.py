"""First pass over one rollout, no extra Lean calls: parse the proof, attribute the full compile's
errors, and work out per claim whether its proof went through, whether it is used, and which
earlier unproved claims must be cleared before trying to refute it."""
from __future__ import annotations

from dataclasses import dataclass, field

from plan.attribution import Events, attribute, block_status
from plan.code import column_at, default_build_code, is_error, is_parse_error, line_starts, message_pos, proof_text
from plan.config import PlanCreditConfig
from plan.layout import parse_proof
from plan.lexer import code_tokens, tokenize
from plan.necessity import _reads_context, _refers, usage
from plan.ptypes import message_field
from plan.tree import Item, PlanTree

CONTRA_HEADS = {"by_contra", "by_contra!", "by_contra'", "exfalso", "contrapose", "contrapose!",
                "by_contradiction", "push_neg"}
BANNED = {"sorry", "admit", "exact?", "apply?", "native_decide", "decide!"}


@dataclass
class ClaimFacts:
    item: int
    stmt_error: bool
    proved: bool
    usage: str
    clears: tuple[str, ...]
    test_truth: bool
    neg_ok: bool = True  # False after by_contra/exfalso/contrapose: the context is meant to be inconsistent


@dataclass
class Analysis:
    passed: bool
    proof: str
    prefix: str
    tree: PlanTree
    abstain: str
    full_timed_out: bool
    full_events: Events
    full_status: dict[int, str]
    facts: dict[int, ClaimFacts] = field(default_factory=dict)
    rollout: object = None
    negated_goal: bool = False


def build(rollout, proof: str, cfg: PlanCreditConfig) -> tuple[str, int]:
    if cfg.build_code is not None:
        return cfg.build_code(rollout, proof)
    if getattr(rollout, "header", "") or getattr(rollout, "prompt", ""):
        try:
            from common.code import build_code
            return build_code(rollout, proof)
        except ImportError:
            pass
    return default_build_code(cfg.header, rollout.theorem, proof)


def full_code(rollout, proof: str, cfg: PlanCreditConfig) -> tuple[str, int]:
    """The code the full compile ran on: the rollout's own record when it matches the proof."""
    code, off = getattr(rollout, "code", ""), getattr(rollout, "proof_offset", 0)
    if code and code[off:] == proof:
        return code, off
    return build(rollout, proof, cfg)


def error_positions(messages, code: str, offset: int) -> list[tuple[int, str]]:
    starts = line_starts(code)
    out = []
    for m in messages or []:
        if is_error(m):
            pos = message_pos(m, starts, offset)
            out.append((-1 if pos is None else pos, str(message_field(m, "text", ""))))
    return out


def body_items(tree: PlanTree, it: Item) -> list[Item]:
    c = it.claim
    if c.kind == "suffices":
        blk = tree.blocks[it.block]
        later = [x for x in blk.items if x.start > it.start]
        return later + [d for x in later for d in tree.descendants(x.id)]
    out = tree.descendants(it.id)
    if c.bullet_item is not None:
        out += [tree.items[c.bullet_item]] + tree.descendants(c.bullet_item)
    return out


def _tokens_in(tree: PlanTree, items: list[Item], span: tuple[int, int] | None) -> list:
    toks = [t for x in items for t in tree.toks[x.tok_lo:x.tok_hi]]
    if span is not None:
        toks += [t for t in tree.toks if span[0] <= t.start < span[1]]
    return toks


def earlier_in_scope(tree: PlanTree, it: Item) -> list[Item]:
    chain = {b.id for b in tree.ancestors(it.id)}
    return [c for c in tree.claims() if c.start < it.start and c.block in chain and c.claim.names]


INTRO_HEADS = {"intro", "intros", "rintro"}


def negated_goal(theorem: str) -> bool:
    """The theorem's conclusion mentions ≠, ¬ or False, so an `intro` may assume the negated goal."""
    toks = code_tokens(tokenize(theorem)[0])
    colon = next((k for k, t in enumerate(toks) if t.depth == 0 and t.text == ":"), None)
    return colon is not None and any(t.text in ("≠", "¬", "False") for t in toks[colon + 1:])


def after_contradiction(tree: PlanTree, it: Item, negated: bool = False) -> bool:
    heads = CONTRA_HEADS | (INTRO_HEADS if negated else set())
    chain = {b.id for b in tree.ancestors(it.id)}
    return any(x.head in heads and x.start < it.start and x.block in chain for x in tree.items.values())


def failed_ungraded_names(tree: PlanTree, it: Item, status: dict[int, str]) -> set[str]:
    """Names bound by earlier ungraded have/obtain items whose proof failed: Lean admitted them."""
    chain = {b.id for b in tree.ancestors(it.id)}
    out = set()
    for x in tree.items.values():
        if x.start >= it.start or x.block not in chain or x.head not in ("have", "obtain", "replace"):
            continue
        if x.claim is not None and x.claim.graded:
            continue
        bad = status.get(x.id) != "ok" or any(status.get(d.id) != "ok" for d in tree.descendants(x.id))
        if bad and x.tok_lo + 1 < x.tok_hi and tree.toks[x.tok_lo + 1].kind == "ident":
            out.add(tree.toks[x.tok_lo + 1].text)
        elif bad and x.claim is None:
            out.add("this")
    return out


def _claim_facts(tree: PlanTree, it: Item, an: Analysis, prior: dict[int, ClaimFacts],
                 cfg: PlanCreditConfig) -> ClaimFacts:
    c = it.claim
    own = an.full_events.own.get(it.id, [])
    stmt_error = any(c.stmt[0] <= p < c.stmt[1] for p in own)
    value_error = any(not (c.stmt[0] <= p < c.stmt[1]) for p in own)
    body = body_items(tree, it)
    value_span = c.value if c.value_kind == "term" else None
    toks = _tokens_in(tree, body, value_span)
    earlier = earlier_in_scope(tree, it)
    unproved = [e for e in earlier if not prior[e.id].proved]
    ungraded_bad = failed_ungraded_names(tree, it, an.full_status)
    bad_names = tuple({n for e in unproved for n in e.claim.names} | ungraded_bad)
    relative = any(t.kind == "ident" and _refers(t.text, bad_names) for t in toks) or \
        (bool(bad_names) and any(_reads_context(toks, k) for k in range(len(toks))))
    ran = an.full_status.get(it.id) not in ("after", None)
    proved = (ran and not an.full_timed_out and not value_error and not stmt_error and not relative
              and (bool(body) or value_span is not None)
              and all(an.full_status.get(b.id) == "ok" for b in body)
              and not any(t.text in BANNED for t in toks))
    this_count = sum("this" in e.claim.names for e in earlier)
    in_stmt = {t.text.split(".")[0] for t in tree.toks if c.stmt[0] <= t.start < c.stmt[1]}
    clears = tuple(n for e in unproved for n in e.claim.names
                   if n not in in_stmt and (n != "this" or this_count == 1))
    clears += tuple(sorted(n for n in ungraded_bad if n not in in_stmt and n != "this" and n not in clears))
    test = cfg.use_truth and c.truth_testable and not proved and not stmt_error
    return ClaimFacts(it.id, stmt_error, proved, usage(tree, it), clears, test,
                      neg_ok=not after_contradiction(tree, it, an.negated_goal))


def analyse(rollout, cfg: PlanCreditConfig) -> Analysis:
    proof = proof_text(rollout.completion)
    code, offset = full_code(rollout, proof, cfg)
    tree = parse_proof(proof, column_at(code, offset))
    vr = rollout.verify
    std_axioms = {"propext", "Classical.choice", "Quot.sound"}
    passed = bool(vr and vr.passed) and not any(t.text in BANNED for t in tree.toks) and \
        set(getattr(vr, "axioms", None) or []) <= std_axioms
    messages = (vr.messages if vr else []) or []
    errors = error_positions(messages, code, offset)
    events = attribute(tree, errors)
    an = Analysis(passed, proof, code[:offset], tree, "", bool(vr and vr.timed_out), events,
                  block_status(tree, events), rollout=rollout,
                  negated_goal=negated_goal(getattr(rollout, "theorem", "") or ""))
    if vr is None:
        an.abstain = "no verify result"
    elif tree.anomalies:
        an.abstain = "layout: " + "; ".join(tree.anomalies[:3])
    elif any(is_parse_error(m) for m in messages):
        an.abstain = "parse error in full compile"
    elif not proof.strip():
        an.abstain = "empty proof"
    if passed:
        return an
    for it in tree.claims():
        an.facts[it.id] = _claim_facts(tree, it, an, an.facts, cfg)
    tested = [i for i, f in an.facts.items() if f.test_truth]
    for i in tested[cfg.max_refute_claims:]:
        an.facts[i].test_truth = False
    return an
