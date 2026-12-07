"""Starts one Lean REPL on the Mathlib project with the header loaded, and runs one proof in it."""
import time

from lean_interact import Command, LeanREPLConfig, LeanServer, LocalProject
from lean_interact.interface import LeanError

from .config import ALLOWED_AXIOMS, HEADER, MATHLIB_DIR, TIMEOUT_S
from .judge import judge
from .statement import starts_with_statement, theorem_name


def make_config():
    return LeanREPLConfig(project=LocalProject(directory=MATHLIB_DIR, auto_build=False), verbose=False)


def start(config):
    server = LeanServer(config)
    env = server.run(Command(cmd=HEADER), timeout=300).env
    return server, env


def to_messages(response):
    return [
        {"severity": m.severity, "line": m.start_pos.line, "data": m.data}
        for m in response.messages
    ]


def verdict_from_response(response, print_line):
    if isinstance(response, LeanError):
        return {"ok": False, "reason": "lean_error", "detail": response.message[:300], "axioms": None}
    return judge(to_messages(response), response.sorries, print_line, ALLOWED_AXIOMS)


def run_proof(server, env, statement, code, timeout=TIMEOUT_S):
    name = theorem_name(statement)
    if name is None:
        return {"ok": False, "reason": "no_theorem_name", "detail": "", "axioms": None}
    if not starts_with_statement(code, statement):
        return {"ok": False, "reason": "statement_changed", "detail": "", "axioms": None}
    full = code.rstrip() + f"\n\n#print axioms {name}"
    print_line = full.count("\n") + 1
    start_t = time.time()
    try:
        response = server.run(Command(cmd=full, env=env), timeout=timeout)
    except TimeoutError:
        return {"ok": False, "reason": "timeout", "detail": "", "axioms": None, "restart": True}
    out = verdict_from_response(response, print_line)
    out["seconds"] = round(time.time() - start_t, 3)
    return out
