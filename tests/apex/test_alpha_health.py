"""Tests for research.alpha_health — redundancy + decay analytics."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

from apex.research import alpha_health as ah  # noqa: E402


def _cand(cid, name, defn, status="DISCOVERED"):
    return {"candidate_id": cid, "name": name, "status": status,
            "definition": defn}


def test_redundancy_flags_shared_features():
    cands = [
        _cand("a", "mom+vol", {"features": ["ret_63d", "rv_21d"]}),
        _cand("b", "mom+vol2", {"features": ["ret_63d", "rv_21d",
                                             "rsi_14"]}),
        _cand("c", "fund", {"features": ["pe_ratio", "roe"]}),
    ]
    out = ah.redundancy_report(cands, threshold=0.5)
    assert out["n_redundant_pairs"] == 1
    pair = out["redundant_pairs"][0]
    assert {pair["a"], pair["b"]} == {"a", "b"}


def test_redundancy_identical_combos():
    d = {"model": "hgb_clf", "task": "C_outperform", "horizon": "20d",
         "feature_block": "price"}
    cands = [_cand("a", "x", d), _cand("b", "y", dict(d))]
    out = ah.redundancy_report(cands)
    assert len(out["identical_combos"]) == 1


def test_decay_flags_metric_decline():
    cands = [_cand("a", "x", {"features": ["f1"]}, "ACTIVE")]
    exps = {"a": [
        {"created_at": "2025-01-01", "metrics": {"ic": 0.08}},
        {"created_at": "2025-06-01", "metrics": {"ic": 0.02}},
        {"created_at": "2025-12-01", "metrics": {"ic": 0.01}},
    ]}
    out = ah.decay_report(cands, exps)
    assert out["n_flagged"] == 1
    assert out["decaying"][0]["candidate_id"] == "a"


def test_decay_insufficient_history_honest():
    cands = [_cand("a", "x", {"features": ["f1"]})]
    exps = {"a": [{"created_at": "2025-01-01",
                   "metrics": {"ic": 0.08}}]}
    out = ah.decay_report(cands, exps)
    assert out["n_flagged"] == 0
    assert "a" in out["insufficient_history"]


def test_decay_stable_metric_not_flagged():
    cands = [_cand("a", "x", {"features": ["f1"]}, "ACTIVE")]
    exps = {"a": [
        {"created_at": "2025-01-01", "metrics": {"ic": 0.05}},
        {"created_at": "2025-06-01", "metrics": {"ic": 0.06}},
    ]}
    out = ah.decay_report(cands, exps)
    assert out["n_flagged"] == 0
