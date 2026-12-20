"""Test T9: Split leakage check — no scenario or event ID may appear in more than one split."""

from __future__ import annotations

import pandas as pd


def check_no_split_leakage(df: pd.DataFrame, id_col: str = "scenario_id", split_col: str = "split") -> None:
    """Assert that every unique scenario/event ID belongs to exactly one split."""
    splits_per_id = df.groupby(id_col)[split_col].nunique()
    leaked = splits_per_id[splits_per_id > 1]
    assert len(leaked) == 0, f"Split leakage detected for {len(leaked)} IDs: {list(leaked.index[:5])}"


def test_t09_split_leakage_passes_disjoint_and_catches_overlap():
    good = pd.DataFrame({
        "scenario_id": ["e1", "e1", "e2", "e3", "e4"],
        "split": ["cal_A", "cal_A", "cal_B", "val", "test"],
    })
    check_no_split_leakage(good)

    bad = pd.DataFrame({
        "scenario_id": ["e1", "e1", "e2"],
        "split": ["cal_A", "test", "val"],
    })
    caught = False
    try:
        check_no_split_leakage(bad)
    except AssertionError:
        caught = True
    assert caught, "Leakage check failed to detect an ID shared between cal_A and test"
