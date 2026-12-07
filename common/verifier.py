"""Parallel Lean verifier: a persistent pool of worker processes, one REPL each.

`verify_many(codes, timeout)` takes full Lean code (header + statement + proof) and returns one
VerifyResult per code, with message and tactic positions relative to that code. Identical requests
in one call are verified once. Factory for other modules: `common.verifier:make_verifier`.
"""
from __future__ import annotations

import copy
import multiprocessing as mp
import os
import signal
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

from common.code import banned_hits, line_starts, offset_of, split_header, theorem_name
from common.judge import failure, judge
from common.types import VerifyResult

DEFAULT_TIMEOUT = 15.0
AXIOM_TIMEOUT = 30.0
STALL_S = float(os.environ.get("ARL_VERIFY_STALL_S", "0"))
_state: dict = {}


def _init(config, recycle_after: int, max_uss_gb: float, owner_pid: int, tag: str):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from common.lean_session import TAG_VAR, Session
    os.environ[TAG_VAR] = tag
    _state["session"] = Session(config, recycle_after=recycle_after, max_uss_gb=max_uss_gb)
    threading.Thread(target=_die_with_owner, args=(owner_pid,), daemon=True).start()


def _die_with_owner(owner_pid: int):
    """Forkserver workers and their REPLs (own sessions) outlive a killed parent; stop them here."""
    while True:
        time.sleep(5)
        try:
            os.kill(owner_pid, 0)
        except OSError:
            try:
                _state["session"].kill()
            finally:
                os._exit(0)


def _messages(resp, line_shift: int) -> list[dict]:
    out = []
    for m in resp.messages:
        end = m.end_pos
        out.append({"severity": m.severity, "line": m.start_pos.line + line_shift, "col": m.start_pos.column,
                    "end_line": (end.line + line_shift) if end else None, "end_col": end.column if end else None,
                    "text": m.data})
    return out


def _tactics(resp, line_shift: int, starts: list[int]) -> list[dict]:
    return [{"start": offset_of(starts, t.start_pos.line + line_shift, t.start_pos.column),
             "end": offset_of(starts, t.end_pos.line + line_shift, t.end_pos.column),
             "text": t.tactic} for t in resp.tactics]


def _proof_part(body: str, proof_offset: int | None, header_len: int) -> str:
    if proof_offset is not None:
        return body[max(0, proof_offset - header_len):]
    k = body.find(":=")
    return body[k + 2:] if k >= 0 else body


def verify_one(code: str, timeout: float, all_tactics: bool, proof_offset: int | None) -> VerifyResult:
    from common.lean_session import Crash
    sess = _state["session"]
    header, body = split_header(code)
    shift = header.count("\n")
    banned = [name for name, _ in banned_hits(_proof_part(body, proof_offset, len(header)))]
    try:
        env = sess.env_for(header)
    except (Crash, TimeoutError) as e:
        return failure(f"header: {str(e)[:200]}", 0.0, crashed=True)
    t0 = time.time()
    try:
        resp = sess.run_raw(body, env, timeout, all_tactics)
    except TimeoutError:
        return failure("timeout", time.time() - t0, timed_out=True)
    except Crash as e:
        return failure(f"crash: {e}", time.time() - t0, crashed=True)
    seconds = time.time() - t0
    msgs = _messages(resp, shift)
    tactics = _tactics(resp, shift, line_starts(code)) if all_tactics else []
    axiom_texts = None
    name = theorem_name(body)
    if name and not any(m["severity"] == "error" for m in msgs):
        try:
            ax = sess.run_raw(f"#print axioms _root_.{name}", resp.env, AXIOM_TIMEOUT, False)
            axiom_texts = [m.data for m in ax.messages if m.severity == "info"]
            if any(m.severity == "error" for m in ax.messages):
                axiom_texts = []
        except (TimeoutError, Crash):
            axiom_texts = []
    sess.maybe_recycle()
    return judge(msgs, len(resp.sorries), tactics, axiom_texts, banned, seconds)


def _work(job):
    try:
        return verify_one(*job)
    except Exception as e:
        try:
            _state["session"].kill()
        except Exception:
            pass
        return failure(f"internal: {e!r}"[:300], 0.0, crashed=True)


class Verifier:
    """A call that sees none of its jobs finish for `_stall(timeout)` seconds treats the pool as hung: it kills the
    workers and every REPL they started, builds a new pool and reruns its unfinished jobs once; jobs still unfinished
    after that come back as crashed failures. A broken pool (a worker died) is handled the same way."""

    def __init__(self, workers: int | None = None, recycle_after: int = int(os.environ.get("ARL_RECYCLE_AFTER", "200")),
                 max_uss_gb: float = float(os.environ.get("ARL_MAX_USS_GB", "6"))):
        from common.lean_session import make_config
        self.workers = workers or max(1, (os.cpu_count() or 4) - 2)
        self.initargs = (make_config(), recycle_after, max_uss_gb, os.getpid())
        self.lock = threading.Lock()
        self.pool, self.tag = self._new_pool()

    def _new_pool(self):
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["common.verifier", "common.lean_session"])
        tag = f"{os.getpid()}-{uuid.uuid4().hex[:12]}"
        return ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx, initializer=_init,
                                   initargs=self.initargs + (tag,)), tag

    def _replace(self, pool, why: str):
        """Kills `pool` (workers and REPLs) and starts a new one, unless another call already replaced it."""
        from common.lean_session import kill_tagged
        with self.lock:
            if self.pool is not pool:
                return
            for pid in list(getattr(pool, "_processes", None) or {}):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            pool.shutdown(wait=False, cancel_futures=True)
            n = kill_tagged(self.tag)
            print(f"[verifier] pool {why}: killed {self.workers} workers and {n} REPL processes, restarting",
                  file=sys.stderr, flush=True)
            self.pool, self.tag = self._new_pool()

    @staticmethod
    def _stall(jobs) -> float:
        from common.lean_session import HEADER_TIMEOUT
        return STALL_S or HEADER_TIMEOUT + max(j[1] for j in jobs) + AXIOM_TIMEOUT + 60.0

    def _collect(self, futs: dict, out: list, stall: float) -> bool:
        """Fills `out` from finished futures; False when none finished for `stall` seconds (the pool is hung)."""
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=stall, return_when=FIRST_COMPLETED)
            if not done:
                return False
            for f in done:
                if f.cancelled():
                    continue
                e = f.exception()
                if e is None:
                    out[futs[f]] = f.result()
                elif not isinstance(e, BrokenProcessPool):
                    out[futs[f]] = failure(f"internal: {e!r}"[:300], 0.0, crashed=True)
        return True

    def _map(self, jobs):
        out, todo, stall = [None] * len(jobs), list(range(len(jobs))), self._stall(jobs)
        for _ in range(2):
            pool, futs = self.pool, {}
            try:
                for i in todo:
                    futs[pool.submit(_work, jobs[i])] = i
            except (BrokenProcessPool, RuntimeError):
                pass
            alive = self._collect(futs, out, stall)
            todo = [i for i in todo if out[i] is None]
            if not todo:
                return out
            self._replace(pool, "broken" if alive else f"hung (no result for {stall:.0f}s)")
        for i in todo:
            out[i] = failure("verifier pool hung or broken", 0.0, crashed=True)
        return out

    def verify_many(self, codes: list[str], timeout: float = DEFAULT_TIMEOUT, all_tactics: bool = False,
                    proof_offsets: list[int] | None = None) -> list[VerifyResult]:
        offs = proof_offsets or [None] * len(codes)
        jobs = list(dict.fromkeys((c, float(timeout), bool(all_tactics), o) for c, o in zip(codes, offs)))
        if not jobs:
            return []
        results = dict(zip(jobs, self._map(jobs)))
        return [copy.deepcopy(results[(c, float(timeout), bool(all_tactics), o)]) for c, o in zip(codes, offs)]

    def close(self):
        from common.lean_session import kill_tagged
        self.pool.shutdown(cancel_futures=True)
        kill_tagged(self.tag)


def make_verifier(workers: int | None = None):
    """The shared pool when ARL_LEAN_SERVER=host:port is set, else a local pool (ARL_LEAN_WORKERS). With
    ARL_LEAN_LOCAL_WORKERS as well, each call is split between both (ARL_LEAN_LOCAL_FRAC goes local). A comma list
    of servers is tried in order, falling over to the next when one is unreachable. ARL_LEAN_BACKENDS_FILE instead
    spreads calls over the local pool and the remote pools listed there by work stealing (common.pull_verifier)."""
    if os.environ.get("ARL_LEAN_BACKENDS_FILE"):
        from common.pull_verifier import PullVerifier
        local_workers = int(os.environ.get("ARL_LEAN_LOCAL_WORKERS", "0"))
        local = Verifier(local_workers) if local_workers > 0 else None
        return PullVerifier(os.environ["ARL_LEAN_BACKENDS_FILE"], local, max(1, local_workers // 4))
    if os.environ.get("ARL_LEAN_SERVER"):
        addresses = os.environ["ARL_LEAN_SERVER"].split(",")
        if len(addresses) > 1:
            from common.failover_verifier import FailoverVerifier
            remote = FailoverVerifier(addresses, float(os.environ.get("ARL_LEAN_FAILOVER_WAIT", "60")))
        else:
            from common.verifier_server import RemoteVerifier
            remote = RemoteVerifier(addresses[0])
        local_workers = int(os.environ.get("ARL_LEAN_LOCAL_WORKERS", "0"))
        if local_workers > 0:
            from common.split_verifier import SplitVerifier
            return SplitVerifier(Verifier(local_workers), remote, float(os.environ.get("ARL_LEAN_LOCAL_FRAC", "0.5")))
        return remote
    env_workers = os.environ.get("ARL_LEAN_WORKERS")
    return Verifier(workers or (int(env_workers) if env_workers else None))
