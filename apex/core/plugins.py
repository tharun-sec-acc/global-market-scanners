"""Plugin manifests for everything currently in the platform.

Importing this module populates ``contracts.REGISTRY``. Manifests are
declarative — verified status must be backed by ``evidence`` notes
(live-run dates/artifacts), never by the file existing.
"""
from __future__ import annotations

from apex.core.contracts import (PluginManifest, PluginType, register)

_IN = ("IN",)
_US = ("US",)
_BOTH = ("IN", "US")


def _seed() -> None:
    R = register

    # ---- source connectors -------------------------------------------
    R(PluginManifest(
        plugin_id="src.yfinance_prices", plugin_type=PluginType.SOURCE,
        name="Yahoo Finance OHLCV", version="1.0",
        description="Daily OHLCV bars — the ONLY current price source "
                    "for both markets (reliability risk)",
        market_coverage=_BOTH, access_method="library",
        license_notes="unofficial API; no redistribution license",
        rate_limit_notes="undocumented; observed 429s under load",
        refresh_schedule="daily per market worker",
        output_schema="parquet per symbol under data/prices/<MKT>/",
        status="validated",
        evidence="backfilled ~3k IN + US symbols 2026-12"))
    R(PluginManifest(
        plugin_id="src.nsepython_filings", plugin_type=PluginType.SOURCE,
        name="NSE disclosures via nsepython", version="1.0",
        description="shareholding pattern, bulk/block deals, FII/DII "
                    "flows, company info, circulars, results",
        market_coverage=_IN, access_method="api",
        license_notes="public exchange disclosures via cookie "
                      "handshake; respect NSE terms",
        rate_limit_notes="polite serial polling only",
        refresh_schedule="daily 18:30 IST (OwnershipWorker)",
        output_schema="OwnershipSnapshot + Event(BULK/BLOCK_DEAL)",
        dependencies=("nsepython",),
        status="validated",
        evidence="live 2026-12-04: 179 deal events + RELIANCE "
                 "shareholding snapshots persisted"))
    R(PluginManifest(
        plugin_id="src.bse_pages", plugin_type=PluginType.SOURCE,
        name="BSE corporate actions", version="1.0",
        market_coverage=_IN, access_method="scrape",
        license_notes="public pages; brittle to markup changes",
        refresh_schedule="daily filings worker",
        output_schema="Document/NewsItem",
        status="validated",
        evidence="bse_equity_universe + corporate actions live"))
    R(PluginManifest(
        plugin_id="src.sec_edgar", plugin_type=PluginType.SOURCE,
        name="SEC EDGAR filings + XBRL", version="1.0",
        market_coverage=_US, access_method="api",
        license_notes="SEC fair-access; User-Agent required",
        rate_limit_notes="10 req/s fair access",
        refresh_schedule="daily filings worker",
        output_schema="Document + FundamentalSnapshot",
        status="validated",
        evidence="US fundamentals populated with real filing dates"))
    R(PluginManifest(
        plugin_id="src.rss_news", plugin_type=PluginType.SOURCE,
        name="RSS/Atom news feeds", version="1.0",
        description="permitted financial RSS + per-symbol Google News",
        market_coverage=_BOTH, access_method="feed",
        license_notes="feed terms per publisher",
        refresh_schedule="hourly",
        output_schema="NewsItem",
        status="validated",
        evidence="workers/news.py RSSWorker live"))
    R(PluginManifest(
        plugin_id="src.gdelt", plugin_type=PluginType.SOURCE,
        name="GDELT DOC 2.0", version="1.0",
        description="global news discovery/events API",
        market_coverage=("GLOBAL",), access_method="api",
        license_notes="GDELT open",
        refresh_schedule="daily",
        output_schema="NewsItem/Document",
        status="validated",
        evidence="connectors/altdata.py + GDELTWorker"))
    R(PluginManifest(
        plugin_id="src.ollama_nlp", plugin_type=PluginType.SOURCE,
        name="Ollama LLM extraction", version="1.0",
        description="local LLM event/entity extraction — optional",
        market_coverage=_BOTH, access_method="library",
        resource_requirements="cpu-heavy; optional dep",
        refresh_schedule="on ingestion",
        output_schema="Event via create_event_from_classification",
        dependencies=("ollama",),
        status="experimental",
        evidence="workers/ollama_worker.py"))

    # ---- workers ------------------------------------------------------
    for wid, desc, sched in (
        ("market_data_in", "IN daily prices", "market_open IN"),
        ("market_data_us", "US daily prices", "market_open US"),
        ("rss_collection", "RSS ingestion", "hourly"),
        ("filings_in", "NSE filings/docs", "daily"),
        ("filings_us", "SEC filings", "daily"),
        ("gdelt_news", "GDELT collection", "daily"),
        ("ownership_in", "shareholding+deals+FII/DII", "daily 18:30 IST"),
        ("entity_resolution", "entity matching", "daily"),
        ("ollama_extraction", "LLM event extraction", "daily"),
        ("morning_briefing_in", "IN briefing", "market_open 09:20 IST"),
        ("morning_briefing_us", "US briefing", "market_open 09:35 ET"),
    ):
        R(PluginManifest(
            plugin_id=f"worker.{wid}", plugin_type=PluginType.WORKER,
            name=wid, description=desc, refresh_schedule=sched,
            market_coverage=_BOTH, status="validated",
            evidence="registry.py"))

    # ---- models --------------------------------------------------------
    for mid in ("logistic_reg", "hgb_clf", "lgbm_clf", "xgb_clf",
                "rf_clf", "catboost_clf"):
        R(PluginManifest(
            plugin_id=f"model.{mid}", plugin_type=PluginType.MODEL,
            name=mid, market_coverage=_BOTH,
            output_schema="P(positive) per (date,symbol)",
            status="validated",
            evidence="meta.diversity OOF audit"))
    R(PluginManifest(
        plugin_id="model.meta_logistic_oof", plugin_type=PluginType.MODEL,
        name="logistic meta-learner on chrono OOF",
        description="combines member probas; honest tail-holdout eval",
        market_coverage=_BOTH, status="validated",
        evidence="fit_meta honest_eval; live AUC 0.522 holdout"))
    R(PluginManifest(
        plugin_id="model.quantile_bands", plugin_type=PluginType.MODEL,
        name="return-band quantile models", market_coverage=_BOTH,
        output_schema="q05/q25/median/q75/q95 fwd return",
        status="validated", evidence="quantile.predict_bands"))

    # ---- market adapters ----------------------------------------------
    for code in ("IN", "US"):
        R(PluginManifest(
            plugin_id=f"market.{code}", plugin_type=PluginType.MARKET_ADAPTER,
            name=f"{code} market adapter", market_coverage=(code,),
            access_method="library",
            description="calendar/tz/currency/session rules",
            status="validated", evidence="core/markets.py"))

    # ---- strategies ----------------------------------------------------
    R(PluginManifest(
        plugin_id="strategy.morning_briefing", plugin_type=PluginType.STRATEGY,
        name="morning briefing qualification",
        description="10 fail-closed gates -> ONE pick or "
                    "NO_RECOMMENDATION",
        market_coverage=_BOTH, status="validated",
        evidence="briefing.py; live NO_RECOMMENDATION both markets"))
    R(PluginManifest(
        plugin_id="strategy.screener_bridge", plugin_type=PluginType.STRATEGY,
        name="screener strategies (external repo)",
        description="read-only bridge to sibling screener CLI",
        market_coverage=_BOTH, access_method="library",
        status="experimental", evidence="integrations/screener_bridge.py"))

    # ---- feature families ----------------------------------------------
    for fid in ("price_volume_technical", "fundamentals_us_xbrl",
                "external_macro_gdelt", "event_intelligence",
                "ownership_features"):
        R(PluginManifest(
            plugin_id=f"features.{fid}",
            plugin_type=PluginType.FEATURE_FAMILY, name=fid,
            market_coverage=_BOTH,
            status=("validated" if fid in (
                "price_volume_technical", "fundamentals_us_xbrl")
                else "experimental"),
            evidence="ml/features.py + datasets.py"))


_seed()
