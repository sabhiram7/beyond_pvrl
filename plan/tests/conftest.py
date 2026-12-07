"""Lean-dependent tests run only on the box: set PLAN_VERIFIER=module:factory (a callable that
returns an object with verify_many(codes, timeout)) and optionally PLAN_LEAN_HEADER_FILE."""
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "lean: needs a Lean 4.9.0-rc1 + Mathlib verifier (run on the box)")


def pytest_collection_modifyitems(config, items):
    if os.environ.get("PLAN_VERIFIER"):
        return
    skip = pytest.mark.skip(reason="set PLAN_VERIFIER=module:factory to run Lean tests")
    for item in items:
        if "lean" in item.keywords:
            item.add_marker(skip)
