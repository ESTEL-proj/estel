"""Throwaway: proof for #370, on a pull request that is never merged."""

import pytest


def test_fails_on_purpose() -> None:
    """Fails on purpose, so that `make check` is red before and after each label."""
    assert sum([1]) == 2, "fails on purpose: proof for #370"


@pytest.mark.skip(reason="a new skip on purpose: proof for #370")
def test_skipped_on_purpose() -> None:
    """A new skip, so that `Test changes` is red until the label test-change."""
