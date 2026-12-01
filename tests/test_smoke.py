"""Minimal smoke tests for the Phase 1 package scaffold."""

import subscale
from subscale import bench, data, models, training


def test_package_version() -> None:
    assert subscale.__version__ == "0.1.0"


def test_subpackages_importable() -> None:
    for module in (data, models, training, bench):
        assert module.__doc__
