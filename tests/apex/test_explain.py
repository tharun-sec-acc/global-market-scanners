"""Tests for the §8 explanation engine — template + optional LLM."""
from __future__ import annotations

import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

from apex.research import explain as ex  # noqa: E402


def _row(direction="UP", **kw):
    base = {
        "symbol": "TESTX", "market": "US", "horizon": "20d",
        "direction": direction,
        "direction_reason": "P(out)=0.70≥0.62, E[r]=+0.041",
        "p_up": 0.70, "p_down": 0.30, "p_neutral": 0.12,
        "p_positive_return": 0.66, "p_outperform": 0.70,
        "expected_return": 0.041, "expected_excess_return": 0.041,
        "predictive_distribution": {"q05": -0.08, "q25": -0.02,
                                    "median": 0.041, "q75": 0.10,
                                    "q95": 0.16},
        "uncertainty": 0.12, "member_spread": 0.10, "n_members": 4,
        "supporting_families": ["hgb_clf", "rf_clf"],
        "contradicting_families": [], "regime": "bull",
        "abstain_reasons": [],
        "data_freshness": {"stale": False, "age_days": 1},
    }
    base.update(kw)
    return base


def test_template_up_has_verified_fields_only():
    t = ex.template_explanation(_row())
    assert t["source"] == "template"
    assert "UP" in t["summary"]
    assert any("0.70" in s for s in t["supporting_evidence"])
    assert t["main_catalysts"] == ["regime=bull"]
    # no invented catalysts beyond evidence
    assert all("regime" in c for c in t["main_catalysts"])


def test_template_abstain_surfaces_reasons():
    t = ex.template_explanation(_row(
        direction="ABSTAIN", p_up=None, expected_return=None,
        abstain_reasons=["stale data (12d)"]))
    assert "stale data" in t["summary"] or \
        any("stale" in r for r in t["main_risks"])


def test_template_never_crashes_on_sparse_row():
    t = ex.template_explanation({"symbol": "X", "direction": "NEUTRAL",
                                 "horizon": "5d"})
    assert t["source"] == "template"
    assert isinstance(t["supporting_evidence"], list)


def test_explain_decisions_template_only():
    payload = {"market": "US", "horizon": "20d",
               "config": {"up_p": 0.62, "down_p": 0.38,
                          "neutral_band": 0.003},
               "decisions": [_row(), _row("DOWN", symbol="TESTY",
                                          p_up=0.2, expected_return=-0.05)]}
    out = ex.explain_decisions(payload, top_n=5, use_llm=False)
    assert out["explanation_engine"]["coverage"]["template"] == 2
    assert out["explanation_engine"]["llm"]["attempted"] == 0
    for r in out["decisions"]:
        assert "explanation" in r
        assert r["explanation"]["source"] == "template"


def test_llm_explanation_with_fake_client():
    class FakeClient:
        def available(self):
            return True

        def generate(self, model, prompt, schema=None, system=None,
                     temperature=0.1, num_predict=800):
            from apex.ai.schemas import DecisionNarrative
            return DecisionNarrative(
                summary="TESTX looks up on verified numbers.",
                supporting_evidence=["P(out)=0.70"],
                main_catalysts=[], main_risks=["wide band"],
                invalidation_conditions=["P(out)<0.62"],
            ), {"ok": True, "elapsed_s": 1.0}

    narr, meta = ex.llm_explanation(_row(), client=FakeClient())
    assert meta["ok"] is True
    assert narr["summary"].startswith("TESTX")
    # evidence block must contain only row fields — no invented data
    assert "0.70" in str(narr) or "0.7" in str(narr)


def test_llm_explanation_unavailable_client():
    class DeadClient:
        def available(self):
            return False

        def generate(self, *a, **k):
            return None, {"ok": False}

    narr, meta = ex.llm_explanation(_row(), client=DeadClient())
    assert narr is None
    assert "unavailable" in meta.get("error", "")


def test_llm_prompt_contains_no_extra_figures():
    """The evidence JSON must only carry the row's own fields."""
    row = _row()
    block = ex._evidence_block(row)
    assert block["p_up"] == 0.70
    assert block["symbol"] == "TESTX"
    assert "news_headlines" not in block  # no fabricated inputs
