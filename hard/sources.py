"""Reads every candidate source into one row format {id, source, statement, class, ...}, with prompts in the
training format (STP header, statement ending in `:= by`, no trailing newline)."""
from __future__ import annotations

import glob
import json
import re

from common.code import PREFIX, theorem_name
from common.data import STP_HEADER, load_jsonl

TRAIN_HEADER = STP_HEADER + "\n"
INEQ = re.compile(r"≤|≥|<|>")
NT = re.compile(r"[ℕℤ]|%|∣|Prime|Nat\.|gcd|lcm|≡|ZMod|digits|factorial|!")
SEQ = re.compile(r"∑|∏|Finset|∀ n|→ ℝ\)|→ ℕ\)|→ ℤ\)|→ ℚ\)")
TRANS = re.compile(r"sin|cos|tan|log|exp|Real\.pi|π|rpow|\^ \(\d*/|Complex|ℂ")


def stmt_class(statement: str) -> str:
    """Rough topic of a statement, used only to keep the mix close to the benchmarks."""
    head = statement.split(":= by")[0]
    goal = head.rsplit(":", 1)[-1]
    if TRANS.search(head):
        return "trig_log_complex"
    if SEQ.search(head):
        return "sum_seq_func"
    if NT.search(head):
        return "number_theory"
    if INEQ.search(goal):
        return "inequality"
    return "algebra_eq"


def to_statement(formal: str) -> str:
    """Theorem text cut at the last `:= by`, with `sorry` and the trailing newline removed."""
    s = re.sub(r"\bsorry\s*$", "", formal.strip()).rstrip()
    k = s.rfind(":=")
    return s[:k].rstrip() + " := by" if k > 0 else ""


def make_prompt(statement: str, header: str = TRAIN_HEADER) -> str:
    return PREFIX + header + statement


def row(id_: str, source: str, statement: str, **extra) -> dict:
    return {"id": id_, "source": source, "statement": statement, "class": stmt_class(statement),
            "prompt": make_prompt(statement), "header": TRAIN_HEADER, **extra}


def workbook(path: str, solved_parquet: str, short_tactic: int = 60) -> tuple[list[dict], dict]:
    """Lean Workbook rows that the published solved list does not mark disproved or as a short one-tactic proof."""
    import pyarrow.parquet as pq
    solved = {r["id"]: r for r in pq.read_table(solved_parquet).to_pylist()}
    rows, stats = [], {"total": 0, "disproved": 0, "short_tactic": 0, "no_statement": 0}
    for r in json.load(open(path)):
        stats["total"] += 1
        st = to_statement(r["formal_statement"])
        name = theorem_name(st)
        if not st or not name:
            stats["no_statement"] += 1
            continue
        s = solved.get(name)
        if s and s["status"] == "disproved":
            stats["disproved"] += 1
            continue
        if s and len(s["tactic"]) < short_tactic:
            stats["short_tactic"] += 1
            continue
        rows.append(row(name, r["split"], st, known_true=bool(s), informal=r["natural_language_statement"][:400]))
    return rows, stats


def eval_split(path: str, split: str, source: str) -> list[dict]:
    return [row(f"{source}_{r['name']}", source, to_statement(r["formal_statement"]), orig_header=r["header"])
            for r in load_jsonl(path) if r["split"] == split]


PROBLEM = re.compile(r"^problem\s+(\S+)(.*?)(?::=\s*by|:=\s*$)", re.M | re.S)


def compfiles(root: str) -> list[dict]:
    """`problem` statements from Compfiles sources, skipping files that need `determine` data or local defs."""
    rows = []
    for f in sorted(glob.glob(f"{root}/Compfiles/*.lean")):
        text = open(f, encoding="utf8").read()
        if "determine " in text or "abbrev " in text:
            continue
        m = PROBLEM.search(text)
        if not m:
            continue
        name = re.sub(r"\W", "_", m.group(1))
        base = f.rsplit("/", 1)[-1][:-5]
        rows.append(row(f"compfiles_{base}", "compfiles", f"theorem {name}{m.group(2).rstrip()} := by", file=base))
    return rows
