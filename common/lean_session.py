"""One Lean REPL process (via LeanInteract) holding one environment per distinct header.

The header (imports, opens, options) is elaborated once per worker and reused; the body (statement +
proof) runs in that environment, and message/tactic positions are shifted back so they are relative
to the full code. Timeouts and crashes kill the REPL; it is rebuilt lazily on the next request.
"""
from __future__ import annotations

import os
import signal
import threading
import time
from collections import OrderedDict

import psutil
from lean_interact import Command, LeanREPLConfig, LeanServer, LocalProject
from lean_interact.interface import LeanError

MATHLIB_DIR = os.environ.get("ARL_MATHLIB_DIR", "/data/mathlib4")
HEADER_TIMEOUT = 300.0
TAG_VAR = "ARL_REPL_TAG"


class Crash(Exception):
    pass


def make_config() -> LeanREPLConfig:
    return LeanREPLConfig(project=LocalProject(directory=MATHLIB_DIR, auto_build=False),
                          enable_incremental_optimization=False, enable_parallel_elaboration=False, verbose=False)


class Session:
    def __init__(self, config=None, max_envs: int = int(os.environ.get("ARL_MAX_ENVS", "4")), recycle_after: int = 200,
                 max_uss_gb: float = 6.0, max_rss_gb: float = float(os.environ.get("ARL_MAX_RSS_GB", "14"))):
        self.config = config or make_config()
        self.max_envs, self.recycle_after, self.max_uss = max_envs, recycle_after, max_uss_gb * 1024 ** 3
        self.max_rss = max_rss_gb * 1024 ** 3
        self.server, self.envs, self.count, self.pgid = None, OrderedDict(), 0, None

    def _start(self):
        try:
            self.server, self.envs, self.count = LeanServer(self.config), OrderedDict(), 0
        except Exception as e:
            self.server = None
            raise Crash(f"could not start REPL: {e!r}"[:300])
        self.pgid = self.server._proc.pid
        threading.Thread(target=_drain, args=(self.server._proc.stderr,), daemon=True).start()

    def kill(self):
        _killpg(self.pgid)
        if self.server is not None:
            try:
                self.server.kill()
            except Exception:
                pass
        self.server, self.envs, self.pgid = None, OrderedDict(), None

    def _uss(self) -> float:
        try:
            proc = psutil.Process(self.server._proc.pid)
            return sum(p.memory_full_info().uss for p in [proc] + proc.children(recursive=True))
        except Exception:
            return 0.0

    def _watch_rss(self, done: threading.Event, blown: list, pgid: int):
        """Kills the REPL mid-command if it grows past the RSS cap (a runaway tactic can eat the host).
        Only signals the process group: LeanServer.kill() from this thread races the reader thread of run()."""
        try:
            procs = [psutil.Process(pgid)]
        except Exception:
            return
        while not done.wait(0.5):
            try:
                rss = sum(p.memory_info().rss for p in procs + procs[0].children(recursive=True))
            except Exception:
                return
            if rss > self.max_rss:
                blown.append(rss)
                _killpg(pgid)
                return

    def maybe_recycle(self):
        if self.server is not None and (self.count >= self.recycle_after or self._uss() > self.max_uss):
            self.kill()

    def env_for(self, header: str) -> int | None:
        if self.server is not None and not self.server.is_alive():
            # LeanServer.run on a dead lake reads stdout to EOF, which never comes while an orphaned repl holds it
            self.kill()
        if self.server is None:
            self._start()
        if not header.strip():
            return None
        if header in self.envs:
            self.envs.move_to_end(header)
            return self.envs[header]
        resp = self.run_raw(header, None, HEADER_TIMEOUT, False)
        errs = [m.data for m in resp.messages if m.severity == "error"]
        if errs:
            raise Crash(f"header failed: {errs[0][:200]}")
        self.envs[header] = resp.env
        if len(self.envs) > self.max_envs:
            self.kill()
            return self.env_for(header)
        return resp.env

    def run_raw(self, cmd: str, env: int | None, timeout: float, all_tactics: bool):
        """Raises TimeoutError (REPL killed) or Crash; returns a CommandResponse."""
        if self.server is None:
            self._start()
        self.count += 1
        done, blown = threading.Event(), []
        threading.Thread(target=self._watch_rss, args=(done, blown, self.pgid), daemon=True).start()
        try:
            resp = self.server.run(Command(cmd=cmd, env=env, all_tactics=all_tactics or None), timeout=timeout)
        except TimeoutError:
            self.kill()
            if blown:
                raise Crash("memory cap")
            raise
        except Exception as e:
            self.kill()
            raise Crash(("memory cap; " if blown else "") + repr(e)[:300])
        finally:
            done.set()
        if isinstance(resp, LeanError):
            self.kill()
            raise Crash(resp.message[:300])
        return resp


def _killpg(pgid: int | None):
    """lake and its repl child share a process group (start_new_session); killing the group also gets a repl whose
    lake already exited, which psutil's child walk in LeanServer.kill() misses, leaving the stdout pipe open."""
    if pgid:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass


def kill_tagged(tag: str) -> int:
    """SIGKILLs every lake/repl process started with ARL_REPL_TAG=tag (also orphans whose worker is gone)."""
    n = 0
    for p in psutil.process_iter(["name"]):
        if p.info["name"] not in ("lake", "repl"):
            continue
        try:
            if p.environ().get(TAG_VAR) == tag:
                p.kill()
                n += 1
        except (psutil.Error, OSError):
            pass
    return n


def _drain(stream):
    """LeanInteract pipes stderr but never reads it; a full pipe would block the REPL."""
    try:
        for _ in iter(stream.readline, ""):
            pass
    except Exception:
        pass


def timed(fn, *args):
    t0 = time.time()
    out = fn(*args)
    return out, time.time() - t0
