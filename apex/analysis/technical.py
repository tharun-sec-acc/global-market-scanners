"""Technical indicators + signal generation (pure pandas/numpy).

Self-contained implementations (documented, testable) rather than pulling
the vendored screener indicator registry — the screener engine remains the
backtest authority; this layer produces the *signals* the opportunity scorer
consumes. All functions are causal (no lookahead): value at bar t uses data
<= t only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    # Degenerate cases: no losses -> RSI 100, no gains -> RSI 0.
    out = out.mask((loss == 0) & (gain > 0), 100.0)
    out = out.mask((gain == 0) & (loss > 0), 0.0)
    return out


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(s, fast) - ema(s, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Average Directional Index (Wilder smoothing).

    +DI/−DI from directional movement, TR for normalization, DX then
    Wilder-smoothed. Returns ADX in [0, 100]; NaN during warmup.
    """
    high, low, close = df["high"], df["low"], df["close"]
    up, dn = high.diff(), -low.diff()
    plus_dm = pd.Series(
        np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(
        np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(),
         (low - prev_close).abs()], axis=1).max(axis=1)
    alpha = 1.0 / n
    tr_s = tr.ewm(alpha=alpha, adjust=False, min_periods=n).mean()
    pdm_s = plus_dm.ewm(alpha=alpha, adjust=False,
                        min_periods=n).mean()
    mdm_s = minus_dm.ewm(alpha=alpha, adjust=False,
                         min_periods=n).mean()
    pdi = 100 * pdm_s / tr_s.replace(0, np.nan)
    mdi = 100 * mdm_s / tr_s.replace(0, np.nan)
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=alpha, adjust=False, min_periods=n).mean()


def stochastic(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """%K of the stochastic oscillator (0-100)."""
    low_n = df["low"].rolling(n, min_periods=n).min()
    high_n = df["high"].rolling(n, min_periods=n).max()
    rng = (high_n - low_n).replace(0, np.nan)
    return 100 * (df["close"] - low_n) / rng


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0):
    mid = sma(s, n)
    sd = s.rolling(n, min_periods=n).std()
    return mid, mid + k * sd, mid - k * sd


def donchian(df: pd.DataFrame, n: int = 20):
    return (
        df["high"].rolling(n, min_periods=n).max(),
        df["low"].rolling(n, min_periods=n).min(),
    )


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0)
    return (direction * df["volume"]).cumsum()


def rvol(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Relative volume: today / mean(volume, prior n days). Prior-bar baseline."""
    avg = df["volume"].shift(1).rolling(n, min_periods=n).mean()
    return df["volume"] / avg.replace(0, np.nan)


def dist_from_high(df: pd.DataFrame, n: int = 252) -> pd.Series:
    return df["close"] / df["high"].rolling(n, min_periods=20).max() - 1


def momentum(df: pd.DataFrame, n: int = 126, skip: int = 21) -> pd.Series:
    """12-1 style momentum: return over n days ending `skip` days ago."""
    return df["close"].shift(skip) / df["close"].shift(n + skip) - 1


def trend_quality(df: pd.DataFrame, n: int = 50) -> pd.Series:
    """Efficiency ratio (Kaufman): |net move| / sum(|moves|) over n bars."""
    net = (df["close"] - df["close"].shift(n)).abs()
    path = df["close"].diff().abs().rolling(n, min_periods=n).sum()
    return net / path.replace(0, np.nan)


def vol_contraction(df: pd.DataFrame, n: int = 20, lookback: int = 120) -> pd.Series:
    """Current n-day realized vol vs its own longer-run median (low = coil)."""
    ret = df["close"].pct_change()
    cur = ret.rolling(n, min_periods=n).std() * np.sqrt(252)
    base = cur.rolling(lookback, min_periods=60).median()
    return cur / base.replace(0, np.nan)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the standard indicator set as columns (causal)."""
    out = df.copy()
    c = out["close"]
    out["sma20"] = sma(c, 20)
    out["sma50"] = sma(c, 50)
    out["sma200"] = sma(c, 200)
    out["ema21"] = ema(c, 21)
    out["rsi14"] = rsi(c, 14)
    m, sig, hist = macd(c)
    out["macd"], out["macd_sig"], out["macd_hist"] = m, sig, hist
    out["atr14"] = atr(out, 14)
    mid, up, lo = bollinger(c)
    out["bb_mid"], out["bb_up"], out["bb_lo"] = mid, up, lo
    dh, dl = donchian(out, 20)
    out["donchian_high"], out["donchian_low"] = dh, dl
    out["obv"] = obv(out)
    out["rvol20"] = rvol(out, 20)
    out["mom_12_1"] = momentum(out)
    out["efficiency_50"] = trend_quality(out, 50)
    out["vol_contract"] = vol_contraction(out)
    out["dist_52w_high"] = dist_from_high(out)
    out["ret_5d"] = c.pct_change(5)
    out["ret_21d"] = c.pct_change(21)
    out["ret_63d"] = c.pct_change(63)
    return out


def _f(v) -> float | None:
    try:
        if v is None or pd.isna(v):
            return None
        return round(float(v), 6)
    except (TypeError, ValueError):
        return None


def latest_signal(df: pd.DataFrame, benchmark_ret_63d: float | None = None) -> dict:
    """Compact signal dict from the last bar (what the scorer consumes)."""
    if df.empty or "close" not in df.columns:
        return {}
    ind = add_indicators(df).iloc[-1]
    close = float(ind["close"])
    ema21 = _f(ind.get("ema21"))
    sma50 = _f(ind.get("sma50"))
    sma200 = _f(ind.get("sma200"))
    stack = 0
    if None not in (close, ema21, sma50, sma200):
        stack = int(close > ema21) + int(ema21 > sma50) + int(sma50 > sma200)
    sig = {
        "close": close,
        "date": str(df["date"].iloc[-1].date()),
        "above_sma50": bool(sma50 is not None and close > sma50),
        "above_sma200": bool(sma200 is not None and close > sma200),
        "ema_stack": stack,
        "rsi14": _f(ind.get("rsi14")),
        "macd_hist": _f(ind.get("macd_hist")),
        "atr14": _f(ind.get("atr14")),
        "atr_pct": _f(ind.get("atr14") / close * 100 if close else None),
        "bb_pos": _f(
            (close - ind.get("bb_lo", np.nan))
            / (ind.get("bb_up", np.nan) - ind.get("bb_lo", np.nan))
            if not pd.isna(ind.get("bb_up"))
            and ind.get("bb_up") != ind.get("bb_lo")
            else None
        ),
        "donchian_breakout": bool(
            close >= ind.get("donchian_high", np.nan)
        ) if not pd.isna(ind.get("donchian_high")) else False,
        "rvol20": _f(ind.get("rvol20")),
        "mom_12_1": _f(ind.get("mom_12_1")),
        "efficiency_50": _f(ind.get("efficiency_50")),
        "vol_contract": _f(ind.get("vol_contract")),
        "dist_52w_high": _f(ind.get("dist_52w_high")),
        "ret_5d": _f(ind.get("ret_5d")),
        "ret_21d": _f(ind.get("ret_21d")),
        "ret_63d": _f(ind.get("ret_63d")),
    }
    if benchmark_ret_63d is not None:
        sig["rs_63d"] = _f((sig["ret_63d"] or 0) - benchmark_ret_63d)
    return sig
