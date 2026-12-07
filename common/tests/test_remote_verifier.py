"""RemoteVerifier survives a verifier-server crash: the server is killed mid-batch, restarted, and the
same batch comes back complete."""
import os
import socket
import subprocess
import sys
import threading
import time

from common.verifier_server import RemoteVerifier


class SlowFake:
    def __init__(self, workers):
        pass

    def verify_many(self, codes, timeout, all_tactics=False, proof_offsets=None):
        time.sleep(float(os.environ.get("FAKE_DELAY", "0")))
        return [len(c) for c in codes]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(port, delay):
    env = {**os.environ, "FAKE_DELAY": str(delay), "PYTHONPATH": os.getcwd()}
    p = subprocess.Popen([sys.executable, "-m", "common.verifier_server", "--port", str(port), "--workers", "1",
                          "--factory", "common.tests.test_remote_verifier:SlowFake"], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            return p
        except OSError:
            time.sleep(0.1)
    raise RuntimeError("server did not start")


def test_batch_recovers_after_server_killed_mid_batch():
    port = free_port()
    srv = serve(port, delay=3.0)
    rv = RemoteVerifier(f"127.0.0.1:{port}", max_wait=60, first_delay=0.2)
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("r", rv.verify_many(["ab", "abc"], 1.0)))
    th.start()
    time.sleep(1.0)
    srv.kill()
    srv.wait()
    time.sleep(1.0)
    srv = serve(port, delay=0.0)
    try:
        th.join(30)
        assert out.get("r") == [2, 3]
    finally:
        srv.kill()


def test_gives_up_after_max_wait():
    import pytest
    with pytest.raises(RETRY_ERRORS):
        RemoteVerifier(f"127.0.0.1:{free_port()}", max_wait=0.5, first_delay=0.1)


RETRY_ERRORS = (ConnectionError, EOFError, OSError)
