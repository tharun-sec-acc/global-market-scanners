"""Tests: canonical ML contracts â€” feature registry, model_runs,
alpha lifecycle, ranking/recommendation snapshots, ensemble preds."""
from __future__ import annotations

import os
import sys
import uuid
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
_TMP.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("APEX_OLLAMA", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.db import SessionLocal, init_db  # noqa: E402
from apex.ml import contracts as C  # noqa: E402
from apex.ml import features as F  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _schema():
    init_db()
    yield


# ------------------------------------------------------- feature registry

def test_register_features_covers_all():
    out = C.register_features()
    assert out["registered"] == len(F.ALL_FEATURES) == 54
    assert out["version"] == C.FEATURE_SET_VERSION


def test_feature_set_version_stable():
    v1 = C.feature_set_version()
    assert v1 == C.feature_set_version()
    assert len(v1) == 12


def test_feature_specs_cover_every_feature():
    for name in F.ALL_FEATURES:
        assert name in C.FEATURE_SPECS, f"{name} missing spec"
        assert C.FEATURE_SPECS[name]["block"] in {
            "price", "volatility", "volume", "technical", "fundamental"}


# ------------------------------------------------------------ model runs

def test_record_run_roundtrip():
    out = C.record_run(model_name="test_clf", task="C_outperform",
                       kind="classification", horizon="20d",
                       features=["ret_21d"], seed=42,
                       metrics={"test": {"auc": 0.55}},
                       train_window={"n": 100})
    assert "run_id" in out
    with SessionLocal() as s:
        from apex.models import ModelRun
        row = s.get(ModelRun, out["run_id"])
        assert row.model_name == "test_clf"
        assert row.feature_set_version == C.feature_set_version()
        assert row.metrics["test"]["auc"] == 0.55


# --------------------------------------------------------- alpha lifecycle

def test_alpha_fsm_happy_path():
    up = C.upsert_alpha(name=f"test_alpha_m1_{uuid.uuid4().hex[:8]}",
                        definition={"kind": "x"},
                        source="manual", market="US")
    cid = up["candidate_id"]
    assert up["status"] == "DISCOVERED"
    # DISCOVERED -> VALIDATING ok
    a1 = C.advance_alpha(cid, "VALIDATING", method="walk_forward",
                         metrics={"ic": 0.03})
    assert a1["status"] == "VALIDATING"
    # VALIDATING -> APPROVED ok
    a2 = C.advance_alpha(cid, "APPROVED", method="gate_suite",
                         passed=True)
    assert a2["status"] == "APPROVED"
    # APPROVED -> ACTIVE ok
    a3 = C.advance_alpha(cid, "ACTIVE")
    assert a3["status"] == "ACTIVE"
    # ACTIVE -> RETIRED ok; RETIRED terminal
    a4 = C.advance_alpha(cid, "RETIRED")
    assert a4["status"] == "RETIRED"
    bad = C.advance_alpha(cid, "ACTIVE")
    assert "error" in bad


def test_alpha_fsm_rejects_illegal():
    up = C.upsert_alpha(name=f"test_alpha_m1b_{uuid.uuid4().hex[:8]}",
                        definition={}, source="x")
    cid = up["candidate_id"]
    bad = C.advance_alpha(cid, "ACTIVE")  # skip states
    assert "error" in bad and "illegal" in bad["error"]


def test_alpha_experiments_audited():
    up = C.upsert_alpha(name=f"test_alpha_m1c_{uuid.uuid4().hex[:8]}",
                        definition={}, source="x")
    C.advance_alpha(up["candidate_id"], "VALIDATING", method="wf",
                    metrics={"auc": 0.6}, passed=True)
    with SessionLocal() as s:
        from apex.models import AlphaExperiment
        rows = s.query(AlphaExperiment).filter_by(
            candidate_id=up["candidate_id"]).all()
        assert len(rows) == 1
        assert rows[0].method == "wf"
        assert rows[0].passed is True


# ------------------------------------------------ rankings & snapshots

def _rec_payload():
    return {
        "market": "US", "task": "C_outperform", "horizon": "20d",
        "ensemble": {"members": ["hgb_clf"], "n_scored": 3,
                     "latest_date": "2026-12-01"},
        "recommendations": [
            {"rank": 1, "symbol": "AAA", "score": 0.9},
            {"rank": 2, "symbol": "BBB", "score": 0.8},
        ],
    }


def test_snapshot_rankings_idempotent():
    p = _rec_payload()
    d1 = C.snapshot_rankings(p, as_of=date(2026, 12, 1))
    d2 = C.snapshot_rankings(p, as_of=date(2026, 12, 1))
    assert d1["snapshotted"] == 2 and d2["snapshotted"] == 2
    with SessionLocal() as s:
        from apex.models import StockRanking
        rows = s.query(StockRanking).filter_by(
            market="US", as_of_date=date(2026, 12, 1)).all()
        assert len(rows) == 2  # upsert, not duplicate
        assert {r.symbol for r in rows} == {"AAA", "BBB"}


def test_snapshot_recommendation_append_only():
    p = _rec_payload()
    s1 = C.snapshot_recommendation(p, as_of=date(2026, 12, 1))
    s2 = C.snapshot_recommendation(p, as_of=date(2026, 12, 2))
    assert s1["snapshot_id"] != s2["snapshot_id"]
    with SessionLocal() as s:
        from apex.models import RecommendationSnapshot
        n = s.query(RecommendationSnapshot).filter_by(market="US").count()
        assert n >= 2


def test_ensemble_predictions_upsert():
    rows = [
        {"market": "US", "symbol": "AAA", "task": "C_outperform",
         "horizon": "20d", "model_name": "hgb_clf", "proba": 0.7},
        {"market": "US", "symbol": "AAA", "task": "C_outperform",
         "horizon": "20d", "model_name": "__ensemble__", "score": 0.8},
    ]
    d = date(2026, 12, 1)
    C.record_ensemble_predictions(rows, as_of=d)
    rows[0]["proba"] = 0.9  # update
    C.record_ensemble_predictions(rows, as_of=d)
    with SessionLocal() as s:
        from apex.models import EnsemblePrediction
        n = s.query(EnsemblePrediction).filter_by(
            symbol="AAA", as_of_date=d).count()
        assert n == 2
        proba = s.query(EnsemblePrediction).filter_by(
            symbol="AAA", model_name="hgb_clf").one().proba
        assert proba == 0.9


def test_contracts_never_raise_on_empty():
    assert "error" in C.snapshot_rankings({"recommendations": []})
    assert "error" in C.snapshot_recommendation({"foo": 1})
    assert "error" in C.record_ensemble_predictions([])
    assert "error" in C.advance_alpha("nonexistent", "ACTIVE")

