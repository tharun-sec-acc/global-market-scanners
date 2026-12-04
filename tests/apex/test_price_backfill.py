"""Tests for price-store backfill helpers (mocked yfinance)."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from apex.analysis import prices as ps  # noqa: E402


@pytest.fixture()
def price_dir(tmp_path, monkeypatch):
    """Point prices.path_for at a tmp dir via module SETTINGS swap."""
    fake = SimpleNamespace(price_dir=tmp_path / "prices")
    monkeypatch.setattr(ps, "SETTINGS", fake)
    return tmp_path / "prices"


def _fake_yf_download(symbols, period="1y", **kw):
    """Return a (ticker, field) MultiIndex frame like group_by='ticker'."""
    dates = pd.date_range("2024-01-01", periods=30, freq="B",
                          name="Date")
    frames = {}
    syms = symbols if isinstance(symbols, (list, tuple)) else [symbols]
    for sym in syms:
        frames[sym] = pd.DataFrame({
            "Open": 100.0, "High": 101.0, "Low": 99.0,
            "Close": 100.5, "Volume": 1e6,
        }, index=dates)
    if len(frames) == 1:
        return next(iter(frames.values()))
    return pd.concat(frames, axis=1, keys=list(frames))


def _deep_frame(n=1500):
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="B"),
        "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0,
        "volume": 1.0})


def test_backfill_batch_saves_each_symbol(price_dir, monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", _fake_yf_download)

    out = ps.backfill_batch("ZZ", ["AAA", "BBB"], period="1y",
                            batch_size=10, min_bars=10**9, sleep=0)
    assert out["fetched"] == 2
    assert out["n_errors"] == 0
    for sym in ("AAA", "BBB"):
        df = ps.load("ZZ", sym)
        assert len(df) == 30
        assert list(df.columns) == ps.COLS


def test_backfill_batch_skips_deep_files(price_dir, monkeypatch):
    import yfinance as yf
    monkeypatch.setattr(yf, "download", _fake_yf_download)
    ps.save("ZZ", "DEEP", _deep_frame())
    out = ps.backfill_batch("ZZ", ["DEEP", "NEW"], period="1y",
                            batch_size=10, min_bars=1000, sleep=0)
    assert out["skipped_deep"] == 1
    assert out["fetched"] == 1


def test_backfill_symbol_skips_when_deep(price_dir):
    ps.save("ZZ", "OLD", _deep_frame(1200))
    out = ps.backfill_symbol("ZZ", "OLD", min_bars=1000)
    assert out.get("skipped") == "already deep"


def test_stored_symbols_lists_parquet(price_dir):
    ps.save("ZZ", "ONE", pd.DataFrame({
        "date": [pd.Timestamp("2024-01-02")], "open": [1], "high": [1],
        "low": [1], "close": [1], "volume": [1]}))
    assert ps.stored_symbols("ZZ") == ["ONE"]
    assert ps.stored_symbols("QQ") == []
