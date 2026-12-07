"""Verifies many proofs in parallel: one Lean REPL per worker process, recycled to bound memory."""
from concurrent.futures import ProcessPoolExecutor

from .config import RECYCLE_AFTER, TIMEOUT_S
from .session import make_config, run_proof, start

_state = {}


def _init():
    _state["config"] = make_config()
    _state["server"], _state["env"] = start(_state["config"])
    _state["count"] = 0


def _restart():
    try:
        _state["server"].kill()
    except Exception:
        pass
    _state["server"], _state["env"] = start(_state["config"])
    _state["count"] = 0


def _work(item):
    statement, code, timeout = item
    result = run_proof(_state["server"], _state["env"], statement, code, timeout)
    _state["count"] += 1
    if result.pop("restart", False) or _state["count"] >= RECYCLE_AFTER:
        _restart()
    return result


def verify_many(items, workers, timeout=TIMEOUT_S):
    jobs = [(s, c, timeout) for s, c in items]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as pool:
        return list(pool.map(_work, jobs, chunksize=1))
