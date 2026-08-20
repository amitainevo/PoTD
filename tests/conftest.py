"""Shared fixtures. Kept deliberately small: tests should read like the paper's claims."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The one place outside potd/paths.py allowed to derive the repo root: it runs before potd is
# importable, and exists precisely to make it importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from potd import paths  # noqa: E402  (needs the sys.path insert above)

TEST_CONFIG = paths.tier_config("test")


def pytest_addoption(parser):
    parser.addoption("--tier", default="test",
                     help="tier whose artifacts the claim tests should read")


def pytest_configure(config):
    config.addinivalue_line("markers", "full: paper-claim test, needs a full-scale transcript")
    config.addinivalue_line("markers", "slow: takes more than a few seconds")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def test_spec():
    from potd import spec as spec_mod

    return spec_mod.load(TEST_CONFIG)


@pytest.fixture(scope="session")
def corpus_available(test_spec) -> bool:
    return test_spec.data.tokens_path().exists()


@pytest.fixture(scope="session")
def require_corpus(test_spec, corpus_available):
    if not corpus_available:
        pytest.skip(f"{test_spec.data.tokens_path()} missing -- run data/shakespeare/prepare.py")
    return test_spec
