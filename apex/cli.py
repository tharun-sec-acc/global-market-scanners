"""APEX CLI.

    python -m apex init-db
    python -m apex run                      # scheduler, all workers
    python -m apex worker <name> [--once]  # single worker
    python -m apex api                      # FastAPI dashboard/API
    python -m apex status                   # worker heartbeats + health
    python -m apex score AAPL -m us         # ad-hoc opportunity score
    python -m apex predict                  # emit today's predictions
    python -m apex eval                     # resolve due predictions
    python -m apex regime                   # current regime IN/US
    python -m apex llm-bench                # Ollama model benchmark
    python -m apex universe sync            # force universe sync now
"""

from __future__ import annotations

import sys
from typing import Optional

import click

from apex.logging import configure_logging


@click.group()
@click.option("--log-level", default="INFO", show_default=True)
@click.option("--log-json", is_flag=True)
@click.pass_context
def cli(ctx, log_level: str, log_json: bool) -> None:
    """APEX — dual-market market intelligence engine."""
    configure_logging(log_level, log_json)
    ctx.ensure_object(dict)


@cli.command("init-db")
def init_db_cmd() -> None:
    """Create database schema (bootstrap; Alembic for evolution)."""
    from apex.db import init_db

    init_db()
    click.echo("schema created")


@cli.command("run")
@click.option("--workers", default="", help="Comma-separated subset; empty=all")
@click.option("--tick", type=int, default=None, help="Scheduler tick seconds")
def run_cmd(workers: str, tick: int | None) -> None:
    """Start the scheduler with all (or selected) workers."""
    from apex.config import SETTINGS
    from apex.scheduler import Scheduler, build_default_workers

    all_workers = build_default_workers()
    if workers:
        wanted = {w.strip() for w in workers.split(",") if w.strip()}
        all_workers = [w for w in all_workers if w.name in wanted]
    sched = Scheduler(all_workers, tick_seconds=tick or SETTINGS.worker_tick_seconds)
    click.echo(f"scheduler running: {[w.name for w in all_workers]}")
    try:
        sched.run_forever()
    except KeyboardInterrupt:
        sched.stop()


@cli.command("worker")
@click.argument("name")
@click.option("--once", is_flag=True, help="Run once and exit (default: loop)")
def worker_cmd(name: str, once: bool) -> None:
    """Run a single worker."""
    from apex.workers.registry import get

    w = get(name)
    if once:
        w.run_once()
        click.echo(f"{name}: done")
        return
    w.start()
    try:
        while True:
            import time

            time.sleep(3600)
    except KeyboardInterrupt:
        w.stop()


@cli.command("workers")
def workers_cmd() -> None:
    """List registered workers and schedules."""
    from apex.workers.registry import WORKERS

    for name, cls in sorted(WORKERS.items()):
        inst = cls()
        click.echo(f"{name:24s} {inst.schedule.kind:10s} {inst.description}")


@cli.command("status")
def status_cmd() -> None:
    """Show worker heartbeats + health report."""
    import json

    from apex.workers.health import health_report

    click.echo(json.dumps(health_report(), indent=2, default=str))


@cli.command("score")
@click.argument("symbol")
@click.option("-m", "--market", type=click.Choice(["us", "india", "IN", "US"]),
              default="us")
def score_cmd(symbol: str, market: str) -> None:
    """Ad-hoc opportunity score for one ticker."""
    from sqlalchemy import select

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import prices as price_store
    from apex.analysis import regime as regime_mod
    from apex.analysis import scoring as scoring_mod
    from apex.analysis import technical as tech
    from apex.db import SessionLocal
    from apex.models import Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(
            select(Security).where(Security.symbol == sym)
            .where(Security.country == country)
        ).scalar_one_or_none()
        if sec is None:
            # try yfinance ref
            sec = s.execute(
                select(Security).where(
                    Security.provider_refs["yfinance"].as_string()
                    == (f"{sym}.NS" if country == "IN" else sym)
                )
            ).scalar_one_or_none()
    if sec is None:
        click.echo(f"security not found: {sym} ({country}) — run universe sync")
        sys.exit(2)

    yf_sym = sec.yf_symbol
    df = price_store.load(country, yf_sym)
    if len(df) < 60:
        df = price_store.fetch_yf(yf_sym, period="1y")
    sig = tech.latest_signal(df) if len(df) >= 60 else None
    fund = fund_mod.latest_snapshot(sec.security_id)
    try:
        regime = regime_mod.current_regime(country)["regime"].value
    except Exception:  # noqa: BLE001
        regime = None
    res = scoring_mod.score_security(fund=fund, sig=sig, regime=regime)
    click.echo(f"{sec.symbol} ({country}) score={res['opportunity_score']} "
               f"state={res['state']}")
    for k, v in res["components"].items():
        click.echo(f"  {k:22s} {v:6.2f}")
    if res["missing_info"]:
        click.echo(f"  missing: {', '.join(res['missing_info'])}")


@cli.command("predict")
def predict_cmd() -> None:
    """Emit today's predictions from latest scores."""
    from apex.workers.predictions import PredictionWorker

    PredictionWorker().run_once()
    click.echo("predictions emitted")


@cli.command("eval")
def eval_cmd() -> None:
    """Resolve due predictions + show ledger metrics."""
    import json

    from apex.predictions.ledger import ledger_metrics, resolve_due

    res = resolve_due()
    click.echo(f"resolved: {res}")
    click.echo(json.dumps(ledger_metrics(), indent=2, default=str))


@cli.command("regime")
def regime_cmd() -> None:
    """Show current market regime for IN and US."""
    from apex.analysis import regime as regime_mod

    for mkt in ("IN", "US"):
        try:
            r = regime_mod.current_regime(mkt)
            click.echo(f"{mkt}: {r['regime'].value} "
                       f"(conf {r['confidence']:.2f}) {r['metrics']}")
        except Exception as exc:  # noqa: BLE001
            click.echo(f"{mkt}: error {exc}")


@cli.command("llm-bench")
@click.option("--models", default="", help="Comma-separated model names")
def llm_bench_cmd(models: str) -> None:
    """Benchmark local Ollama models (RAM/CPU/tokens-per-sec)."""
    import json

    from apex.ai.ollama import benchmark

    ms = [m.strip() for m in models.split(",") if m.strip()] or None
    click.echo(json.dumps(benchmark(ms), indent=2))


@cli.command("universe")
@click.argument("action", type=click.Choice(["sync"]))
def universe_cmd(action: str) -> None:
    """Force-run the universe worker now."""
    from apex.workers.universe import UniverseWorker

    UniverseWorker().run_once()
    click.echo("universe sync done")


@cli.command("eval-models")
@click.option("--models", default="", help="Comma-separated Ollama models")
@click.option("--limit", type=int, default=0, help="Max dataset examples")
def eval_models_cmd(models: str, limit: int) -> None:
    """Benchmark Ollama models on the frozen labeled eval dataset."""
    import json

    from apex.ai.evaluate import run as eval_run

    ms = [m.strip() for m in models.split(",") if m.strip()] or None
    click.echo(json.dumps(eval_run(models=ms, limit=limit or None),
                          indent=2, default=str))


@cli.command("backtest")
@click.option("--rule", default="mom_12_1",
              type=click.Choice(["mom_12_1", "sma200", "buy_hold"]))
@click.option("-m", "--market", default="US")
@click.option("--limit", type=int, default=50)
@click.option("--horizon", type=int, default=21)
@click.option("--cost-bps", type=float, default=20.0)
def backtest_cmd(rule: str, market: str, limit: int, horizon: int,
                 cost_bps: float) -> None:
    """Point-in-time backtest of a built-in rule over stored prices."""
    import json

    from apex.analysis import backtest as bt

    fns = {
        "mom_12_1": bt.mom_12_1_signal(),
        "sma200": bt.sma200_trend,
        "buy_hold": bt.buy_and_hold_baseline(),
    }
    res = bt.evaluate_universe(market.upper(), fns[rule], limit=limit,
                               horizon=horizon, cost_bps=cost_bps,
                               bench_symbol="SPY" if market.upper() == "US"
                               else "^NSEI")
    from apex.research.experiments import record_experiment

    record_experiment(
        hypothesis=f"{rule} produces positive net excess returns vs benchmark",
        subject=f"backtest:{rule} {market.upper()}",
        params={"limit": limit, "horizon": horizon, "cost_bps": cost_bps,
                "min_history": 252},
        variants_tried=1,
        method="pit_walkforward_next_open",
        benchmark="SPY" if market.upper() == "US" else "^NSEI",
        cost_assumptions={"cost_bps_per_side": cost_bps},
        results=res.metrics,
        conclusion=("recorded — see metrics; n may be too small for any gate"),
        gate="RESEARCH_ONLY",
    )
    res.trades = res.trades[:10]  # keep CLI output bounded; full list in memory
    click.echo(json.dumps(
        {"rule": res.rule_name, "market": res.market,
         "params": res.params, "metrics": res.metrics,
         "sample_trades": [t.__dict__ for t in res.trades]},
        indent=2, default=str))


@cli.command("factors")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
def factors_cmd(symbol: str, market: str) -> None:
    """Piotroski F-score + Greenblatt ROC/EY for one ticker (yfinance)."""
    import json

    import yfinance as yf

    from apex.analysis import factors

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    out = factors.fetch_factors_yf(yf_sym)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("valuation")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--model", default="all",
              type=click.Choice(["all", "dcf", "graham", "altman", "beneish", "ddm"]))
@click.option("--wacc", type=float, default=0.09)
@click.option("--growth", type=float, default=0.08)
@click.option("--terminal-growth", type=float, default=0.025)
def valuation_cmd(symbol: str, market: str, model: str, wacc: float,
                  growth: float, terminal_growth: float) -> None:
    """Run valuation/forensic models for one ticker (yfinance data)."""
    import json

    import yfinance as yf

    from apex.analysis import factors as fac  # noqa: F401
    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import valuation as val

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    out: dict = {"symbol": yf_sym}

    def shift(df):
        """Drop the most-recent column -> prior-year frame."""
        return df.iloc[:, 1:] if df is not None and df.shape[1] > 1 else df

    inc, bal, cf = t.financials, t.balance_sheet, t.cashflow
    snap = fund_mod.extract_metrics(info) if info else {}

    if model in {"all", "graham"}:
        out["graham_defensive"] = val.graham_defensive(snap)
    if model in {"all", "altman"}:
        def cell(df, *names):
            if df is None or df.empty:
                return None
            idx = df.index.astype(str).str.lower()
            for n in names:
                hits = df.index[idx.str.contains(n.lower(), regex=False)]
                if len(hits):
                    try:
                        v = float(df.loc[hits[0]].iloc[0])
                        return v if v == v else None
                    except Exception:
                        return None
            return None
        mve = (info.get("marketCap") or 0)
        shares = info.get("sharesOutstanding") or snap.get("shares_outstanding")
        out["altman_z"] = val.altman_z(
            working_capital=(
                (cell(bal, "Total Current Assets") or 0)
                - (cell(bal, "Total Current Liabilities") or 0)
                if cell(bal, "Total Current Assets") is not None else None),
            total_assets=cell(bal, "Total Assets"),
            retained_earnings=cell(bal, "Retained Earnings"),
            ebit=cell(inc, "Operating Income", "EBIT"),
            market_cap_equity=mve or None,
            total_liabilities=cell(bal, "Total Liabilities Net Minority Interest",
                                   "Total Liabilities"),
            revenue=cell(inc, "Total Revenue", "Revenue"),
        )
    if model in {"all", "beneish"}:
        out["beneish_m"] = val.beneish_m(inc, shift(inc), bal, shift(bal),
                                         cf, shift(cf))
    if model in {"all", "dcf"}:
        fcf = snap.get("fcf")
        shares = snap.get("shares_outstanding")
        net_debt = ((snap.get("total_debt") or 0) - (snap.get("total_cash") or 0))
        out["dcf_fcff"] = val.dcf_fcff(
            fcf_ttm=fcf, growth_5y=growth, wacc=wacc,
            terminal_growth=terminal_growth, net_debt=net_debt,
            shares_out=shares,
        )
    if model in {"all", "ddm"}:
        div = info.get("dividendYield") or snap.get("dividend_yield")
        # dividendYield is a yield, not DPS — use trailing annual dividend if
        # present, else skip with note
        dps = info.get("trailingAnnualDividendRate")
        out["gordon_ddm"] = (val.gordon_ddm(dps, growth=0.05,
                                            required_return=wacc)
                             if dps else {"skipped": "no dividend data"})
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("screens")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--live", is_flag=True, help="Fetch fresh yfinance info")
def screens_cmd(symbol: str, market: str, live: bool) -> None:
    """Lynch classification + GARP screen + quality score for one ticker."""
    import json

    from sqlalchemy import select

    from apex.analysis import fundamentals as fund_mod
    from apex.analysis import screens as scr
    from apex.db import SessionLocal
    from apex.models import Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    metrics = None
    if live:
        import yfinance as yf
        yf_sym = f"{sym}.NS" if country == "IN" else sym
        metrics = fund_mod.extract_metrics(yf.Ticker(yf_sym).info or {})
    else:
        with SessionLocal() as s:
            sec = s.execute(
                select(Security).where(Security.symbol == sym)
                .where(Security.country == country)
            ).scalar_one_or_none()
        if sec is not None:
            snap = fund_mod.latest_snapshot(sec.security_id)
            metrics = {k: v for k, v in (snap or {}).items()
                       if k != "flags"}
    if metrics is None:
        click.echo(json.dumps({"error": "no fundamentals — pass --live or "
                               "run a fundamentals snapshot worker"}))
        sys.exit(2)
    click.echo(json.dumps({
        "symbol": sym, "market": country,
        "lynch": scr.lynch_classify(metrics),
        "garp": scr.garp_screen(metrics),
        "quality": scr.quality_score(metrics),
    }, indent=2, default=str))


@cli.command("risk")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--bench", default="", help="Benchmark symbol (default SPY/^NSEI)")
@click.option("--period", default="1y")
def risk_cmd(symbol: str, market: str, bench: str, period: str) -> None:
    """Beta/alpha, VaR/CVaR, performance metrics from stored prices."""
    import json

    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "US" if market.lower() in {"us", "usa"} else "IN"
    sym = symbol.strip().upper()
    df = price_store.load(country, sym)
    if df.empty or len(df) < 60:
        df = price_store.fetch_yf(f"{sym}.NS" if country == "IN" else sym,
                                  period=period)
    if df.empty:
        click.echo(json.dumps({"error": f"no price data for {sym}"}))
        sys.exit(2)
    rets = risk_mod.daily_returns(df["close"].values)
    bench_sym = bench or ("SPY" if country == "US" else "^NSEI")
    bdf = price_store.load(country, bench_sym)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench_sym, period=period)
    out = {"symbol": sym, "market": country, "n_bars": len(df),
           "benchmark": bench_sym}
    out["performance"] = risk_mod.performance(rets)
    out["var_cvar_95"] = risk_mod.var_cvar(rets, 0.95)
    if not bdf.empty:
        brets = risk_mod.daily_returns(bdf["close"].values)
        n = min(len(rets), len(brets))
        out["beta_alpha"] = risk_mod.beta_alpha(rets[-n:], brets[-n:])
        out["performance"]["benchmark"] = risk_mod.performance(
            brets[-n:])
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("portfolio")
@click.option("-m", "--market", default="US")
@click.option("--symbols", default="", help="Comma-separated; default: top scored")
@click.option("--limit", type=int, default=20)
def portfolio_cmd(market: str, symbols: str, limit: int) -> None:
    """Compare weightings (equal/cap/inv-vol/min-var) on stored prices."""
    import json

    import pandas as pd

    from apex.analysis import portfolio as pf
    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    if symbols:
        syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    else:
        from pathlib import Path
        root = price_store.SETTINGS.price_dir / country
        syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit] \
            if root.exists() else []
    if len(syms) < 2:
        click.echo(json.dumps({"error": "need >=2 symbols with price data"}))
        sys.exit(2)
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if not df.empty:
            frames[sym] = df.set_index("date")["close"]
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change().dropna(how="all")
    caps = {}
    try:
        from sqlalchemy import select
        from apex.db import SessionLocal
        from apex.models import Security
        with SessionLocal() as s:
            for sym in syms:
                sec = s.execute(select(Security).where(
                    Security.symbol == sym,
                    Security.country == country)).scalar_one_or_none()
                if sec is not None:
                    from apex.analysis import fundamentals as fm
                    snap = fm.latest_snapshot(sec.security_id) or {}
                    if snap.get("market_cap"):
                        caps[sym] = snap["market_cap"]
    except Exception:  # noqa: BLE001
        pass
    out = pf.compare_weightings(syms, rets, caps=caps or None)
    out["market"] = country
    out["symbols"] = syms
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("event-study")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--pre", type=int, default=5)
@click.option("--post", type=int, default=10)
def event_study_cmd(symbol: str, market: str, pre: int, post: int) -> None:
    """Market-adjusted event study over stored events for one ticker."""
    import json

    from sqlalchemy import select

    from apex.analysis import event_study as es
    from apex.analysis import prices as price_store
    from apex.db import SessionLocal
    from apex.models import Event, EventSecurity, Security

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(Security.symbol == sym)
                        .where(Security.country == country)
                        ).scalar_one_or_none()
        if sec is None:
            click.echo(json.dumps({"error": f"security not found: {sym}"}))
            sys.exit(2)
        rows = s.execute(
            select(Event)
            .join(EventSecurity, Event.event_id == EventSecurity.event_id)
            .where(EventSecurity.security_id == sec.security_id)
            .where(Event.published_at.isnot(None))
            .order_by(Event.published_at.desc()).limit(50)
        ).scalars().all()
    if not rows:
        click.echo(json.dumps({"error": "no events with published_at"}))
        sys.exit(2)
    df = price_store.load(country, sec.yf_symbol or sym)
    if df.empty:
        df = price_store.fetch_yf(sec.yf_symbol or sym, period="2y")
    bench_sym = "SPY" if country == "US" else "^NSEI"
    bdf = price_store.load(country, bench_sym)
    if bdf.empty:
        bdf = price_store.fetch_yf(bench_sym, period="2y")
    events = [{"published_at": ev.published_at, "headline": ev.headline,
               "direction": ev.direction} for ev in rows]
    out = es.event_study(df, bdf, events, pre=pre, post=post)
    out["symbol"] = sym
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("factor-xsec")
@click.option("-m", "--market", default="US")
@click.option("--limit", type=int, default=30)
@click.option("--horizon", type=int, default=21)
def factor_xsec_cmd(market: str, limit: int, horizon: int) -> None:
    """Cross-sectional factor IC over the stored price universe."""
    import json

    import pandas as pd

    from apex.analysis import factor_research as fr
    from apex.analysis import prices as price_store
    from apex.analysis import risk as risk_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    root = price_store.SETTINGS.price_dir / country
    if not root.exists():
        click.echo(json.dumps({"error": "no price store for market"}))
        sys.exit(2)
    syms = sorted(p.stem for p in root.glob("*.parquet"))[:limit]
    frames = {}
    for sym in syms:
        df = price_store.load(country, sym)
        if len(df) > 300:
            frames[sym] = df.set_index("date")["close"]
    if len(frames) < 10:
        click.echo(json.dumps({"error": "need >=10 symbols with >300 bars",
                               "have": len(frames)}))
        sys.exit(2)
    px = pd.DataFrame(frames).sort_index()
    rets = px.pct_change()
    formation = [rets.index[-63], rets.index[-42], rets.index[-21]]
    # price-based factors only (fundamentals PIT panel is future work)
    panels = {}
    for i, fd in enumerate(formation):
        pos = rets.index.get_loc(fd)
        win = rets.iloc[pos - 63:pos + 1]
        mom = (1 + win.iloc[:-21]).prod() - 1
        vol = win.std()
        panels.setdefault("momentum", []).append(mom)
        panels.setdefault("low_vol", []).append(-vol)
        panels.setdefault("reversal", []).append(
            -((1 + win.iloc[-21:]).prod() - 1))
    factor_by_date = {
        k: pd.DataFrame(v, index=formation) for k, v in panels.items()}
    out = fr.ic_series(rets, factor_by_date, horizon=horizon, step=21)
    out["market"] = country
    out["n_symbols"] = len(frames)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("report")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--live", is_flag=True, help="Include live valuation models")
def report_cmd(symbol: str, market: str, live: bool) -> None:
    """17-section evidence-based company research report."""
    import json

    from sqlalchemy import select

    from apex.db import SessionLocal
    from apex.models import Security
    from apex.research import company_report

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    with SessionLocal() as s:
        sec = s.execute(select(Security).where(Security.symbol == sym)
                        .where(Security.country == country)
                        ).scalar_one_or_none()
    if sec is None:
        click.echo(json.dumps({"error": f"security not found: {sym} ({country})"}))
        sys.exit(2)
    out = company_report.build_report(sec.security_id, include_live=live)
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("ml-models")
def ml_models_cmd() -> None:
    """ML capability map + evaluation registry contents."""
    import json

    from apex.ml import evaluate as ml

    click.echo(json.dumps({
        "capabilities": ml.available_estimators(),
        "registry": ml.list_registry(limit=20),
    }, indent=2, default=str))


@cli.command("forensics")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
def forensics_cmd(symbol: str, market: str) -> None:
    """Forensic accounting ratios (Sloan accruals, FCF conversion,
    receivables/inventory vs revenue, leverage) for one ticker."""
    import json

    import yfinance as yf

    from apex.analysis import forensics as fore
    from apex.analysis import fundamentals as fund_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    t = yf.Ticker(yf_sym)
    info = t.info or {}
    snap = fund_mod.extract_metrics(info) if info else {}
    out = fore.forensic_report(t.income_stmt, t.balance_sheet,
                               t.cashflow,
                               ebitda=snap.get("ebitda"))
    out["symbol"] = yf_sym
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("pairs")
@click.argument("symbol_a")
@click.argument("symbol_b")
@click.option("-m", "--market", default="us")
@click.option("--period", default="2y")
@click.option("--window", type=int, default=60)
def pairs_cmd(symbol_a: str, symbol_b: str, market: str,
              period: str, window: int) -> None:
    """Pairs-trading diagnostics: hedge ratio, spread z-score,
    mean-reversion half-life. Diagnostics only — not a trade signal."""
    import json

    import yfinance as yf

    from apex.analysis import pairs as pair_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    suffix = ".NS" if country == "IN" else ""
    a = yf.Ticker(symbol_a.strip().upper() + suffix)
    b = yf.Ticker(symbol_b.strip().upper() + suffix)
    ca = a.history(period=period)["Close"]
    cb = b.history(period=period)["Close"]
    out = pair_mod.pairs_diagnostics(ca, cb, window=window)
    out["symbols"] = [symbol_a.upper(), symbol_b.upper()]
    out["market"] = country
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("stress")
@click.argument("symbols")
@click.option("-m", "--market", default="us")
@click.option("--period", default="2y")
@click.option("--horizon", type=int, default=126)
@click.option("--sims", type=int, default=2000)
@click.option("--shock", default="",
              help="Comma-separated SYMBOL:PCT shocks, e.g. AAPL:-0.2,MSFT:-0.1")
def stress_cmd(symbols: str, market: str, period: str, horizon: int,
               sims: int, shock: str) -> None:
    """Portfolio stress: historical worst windows + block-bootstrap
    Monte Carlo + optional instantaneous shock scenario."""
    import json

    import numpy as np
    import pandas as pd
    import yfinance as yf

    from apex.analysis import stress as stress_mod

    country = "IN" if market.lower() in {"india", "in"} else "US"
    suffix = ".NS" if country == "IN" else ""
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    closes = {}
    for sym in syms:
        df = yf.Ticker(sym + suffix).history(period=period)
        if not df.empty:
            closes[sym] = df["Close"]
    if len(closes) < 1:
        click.echo(json.dumps({"error": "no price data"}))
        sys.exit(2)
    px = pd.DataFrame(closes).sort_index()
    rets = px.pct_change()
    weights = {s: 1.0 / len(closes) for s in closes.columns}
    port_rets = rets[list(closes.columns)].mul(
        pd.Series(weights)).sum(axis=1).dropna().values
    out = {
        "historical_stress": stress_mod.historical_stress(
            rets, weights, window=20, n_scenarios=5),
        "monte_carlo": stress_mod.monte_carlo(
            port_rets, horizon_days=horizon, n_sims=sims),
    }
    if shock:
        shocks = {}
        for part in shock.split(","):
            if ":" in part:
                k, v = part.split(":", 1)
                shocks[k.strip().upper()] = float(v)
        out["scenario_shock"] = stress_mod.scenario_shock(weights, shocks)
    out["symbols"] = syms
    out["weights"] = weights
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("validate")
@click.argument("symbol")
@click.option("-m", "--market", default="us")
@click.option("--period", default="5y")
@click.option("--trials", type=int, default=1,
              help="Number of strategy variants tried (for DSR)")
def validate_cmd(symbol: str, market: str, period: str,
                 trials: int) -> None:
    """Statistical validation of a return stream: deflated Sharpe,
    bootstrap CI, multiple-testing context."""
    import json

    import numpy as np
    import yfinance as yf

    from apex.analysis import validation as val

    country = "IN" if market.lower() in {"india", "in"} else "US"
    sym = symbol.strip().upper()
    yf_sym = f"{sym}.NS" if country == "IN" else sym
    df = yf.Ticker(yf_sym).history(period=period)
    if df.empty or len(df) < 60:
        click.echo(json.dumps({"error": "insufficient price history"}))
        sys.exit(2)
    rets = df["Close"].pct_change().dropna().values
    out = {
        "symbol": yf_sym,
        "deflated_sharpe": val.deflated_sharpe(rets, n_trials=trials),
        "bootstrap_mean": val.bootstrap_ci(rets, stat="mean", n_boot=1000),
        "bootstrap_sharpe": val.bootstrap_ci(rets, stat="sharpe",
                                             n_boot=1000),
    }
    click.echo(json.dumps(out, indent=2, default=str))


@cli.command("api")
@click.option("--host", default="127.0.0.1")
@click.option("--port", type=int, default=8700)
def api_cmd(host: str, port: int) -> None:
    """Serve the APEX API + dashboard."""
    import uvicorn

    uvicorn.run("apex.api.main:app", host=host, port=port, reload=False)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
