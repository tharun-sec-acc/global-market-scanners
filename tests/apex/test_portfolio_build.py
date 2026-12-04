"""Tests for portfolio_build — universe selection + exposure helpers."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

from apex.analysis import portfolio_build as pb  # noqa: E402


def _rows():
    return [
        {"symbol": "AAA", "direction": "UP", "p_up": 0.9},
        {"symbol": "BBB", "direction": "UP", "p_up": 0.8},
        {"symbol": "CCC", "direction": "UP", "p_up": 0.7},
        {"symbol": "DDD", "direction": "UP", "p_up": 0.6},
        {"symbol": "EEE", "direction": "UP", "p_up": 0.5},
        {"symbol": "FFF", "direction": "DOWN", "p_up": 0.4},
        {"symbol": "GGG", "direction": "ABSTAIN", "p_up": None},
    ]


def test_select_universe_top_n_up_only():
    out = pb.select_universe(_rows(), 3)
    assert [r["symbol"] for r in out] == ["AAA", "BBB", "CCC"]


def test_select_universe_sector_cap():
    sector_of = {"AAA": "Tech", "BBB": "Tech", "CCC": "Tech",
                 "DDD": "Util", "EEE": "Util"}
    # top_n=4, cap=0.5 -> max 2 per sector
    out = pb.select_universe(_rows(), 4, sector_cap=0.5,
                             sector_of=sector_of)
    syms = [r["symbol"] for r in out]
    assert len(syms) == 4
    assert syms.count("AAA") + syms.count("BBB") + syms.count("CCC") <= 2
    assert "DDD" in syms and "EEE" in syms


def test_select_universe_no_cap_takes_best_scores():
    out = pb.select_universe(_rows(), 5)
    assert out[-1]["symbol"] == "EEE"  # FFF is DOWN, excluded


def test_sector_exposure_sums_to_one():
    w = {"AAA": 0.4, "BBB": 0.3, "CCC": 0.3}
    sec = {"AAA": "Tech", "BBB": "Tech", "CCC": "Util"}
    exp = pb._sector_exposure(w, sec)
    assert exp["Tech"] == 0.7 and exp["Util"] == 0.3
    assert sum(exp.values()) == 1.0
