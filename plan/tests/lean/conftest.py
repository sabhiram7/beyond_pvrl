"""Session-wide Lean verifier for the box tests, built from PLAN_VERIFIER=module:factory."""
import importlib
import os

import pytest


@pytest.fixture(scope="session")
def verifier():
    mod, _, fn = os.environ["PLAN_VERIFIER"].partition(":")
    return getattr(importlib.import_module(mod), fn)()
