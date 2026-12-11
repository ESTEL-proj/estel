"""Throwaway: proof 2 for #370, on a pull request that is never merged."""

import pytest


@pytest.mark.slow
def test_fails_in_the_full_tier_only() -> None:
    """Slow: fails on purpose, in the full tier only, so that the full tier is red and make check
    green (proof 2 for #370)."""
    assert sum([1]) == 2, "fails on purpose: proof 2 for #370"
