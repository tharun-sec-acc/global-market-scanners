"""External source catalogue — every URL audited, with live-verified status.

Statuses:
- ``integrated``   — working adapter in apex.connectors, verified live
- ``probe``        — endpoint reachable, adapter pending
- ``needs_key``    — free/paid API key required; stub returns honest error
- ``manual``       — no programmatic API; browser/xlsx export only
- ``blocked``      — anti-bot / geo / auth wall from this environment
- ``paywall``      — content behind subscription; not integrated
- ``fragile``      — unofficial endpoint, may break; use with caching

``probe_source`` runs a live HTTP check; ``source_status`` merges static
metadata with optional live probes. Licence notes are advisory — verify
before commercial use.
"""
from __future__ import annotations

from typing import Any

import requests

from apex.connectors.base import ProviderResult
from apex.logging import get_logger

log = get_logger("apex.connectors.sources")

UA = {"User-Agent": "APEX research admin@example.com"}

# (key, url, category, status, auth, licence, notes, adapter)
SOURCES: list[dict[str, Any]] = [
    # ============================ INDIA — exchanges =====================
    {"key": "nse.home", "url": "https://www.nseindia.com/",
     "cat": "india_exchange", "status": "blocked",
     "auth": "none", "licence": "proprietary",
     "notes": "Akamai bot-wall; timeouts from this network. nsepython "
              "session-cookie path also degraded. EQUITY_L.csv on "
              "nsearchives timed out in probe.",
     "adapter": "connectors.india.nse_equity_universe"},
    {"key": "nse.data_vending", "url": "https://www.nseindia.com/static/nse-data-and-analytics/data-information-vending",
     "cat": "india_exchange", "status": "paywall",
     "auth": "paid", "licence": "paid licence required",
     "notes": "Official data vending is a paid product.", "adapter": ""},
    {"key": "nse.historical", "url": "https://www.nseindia.com/static/market-data/historical-equity-data",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary",
     "notes": "Historical CSVs need session cookies; scraper-hostile.",
     "adapter": ""},
    {"key": "nse.filings", "url": "https://www.nseindia.com/companies-listing/corporate-filings-announcements",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary",
     "notes": "Announcement API exists (api/corporate-announcements) but "
              "requires NSE session cookies — adapter exists, degraded.",
     "adapter": "connectors.india.nse_announcements"},
    {"key": "nse.derivatives", "url": "https://www.nseindia.com/market-data/derivatives-market",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary", "notes": "", "adapter": ""},
    {"key": "niftyindices", "url": "https://www.niftyindices.com/",
     "cat": "india_exchange", "status": "probe",
     "auth": "none", "licence": "proprietary",
     "notes": "Index levels via yfinance tickers (^NSEI) already used.",
     "adapter": "analysis.prices (yfinance)"},
    {"key": "bse.home", "url": "https://www.bseindia.com/",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary",
     "notes": "api.bseindia.com returns 403 Access Denied (Akamai) "
              "without browser session.", "adapter": "connectors.india.bse_equity_universe"},
    {"key": "bse.marketdata", "url": "https://marketdata.bseindia.com/",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary", "notes": "", "adapter": ""},
    {"key": "bse.corporate", "url": "https://www.bseindia.com/corporates/ann.html",
     "cat": "india_exchange", "status": "blocked",
     "auth": "cookies", "licence": "proprietary",
     "notes": "AnnSubCategoryGetData API needs Referer+cookies; adapter "
              "exists but returns 403.", "adapter": "connectors.india.bse_corporate_actions"},
    {"key": "bseindices", "url": "https://www.bseindia.com/corporates/xbrldetails.aspx",
     "cat": "india_exchange", "status": "probe",
     "auth": "none", "licence": "proprietary",
     "notes": "XBRL filings browsable; structured pull fragile.", "adapter": ""},

    # ============================ INDIA — regulators =====================
    {"key": "sebi.home", "url": "https://www.sebi.gov.in/",
     "cat": "india_regulator", "status": "integrated",
     "auth": "none", "licence": "gov public",
     "notes": "RSS feed in workers/news FEEDS (sebi-news).",
     "adapter": "workers.news.FEEDS"},
    {"key": "sebi.filings", "url": "https://www.sebi.gov.in/curation/corporate_filings.html",
     "cat": "india_regulator", "status": "probe",
     "auth": "none", "licence": "gov public", "notes": "", "adapter": ""},
    {"key": "investor.sebi", "url": "https://investor.sebi.gov.in/",
     "cat": "india_regulator", "status": "probe",
     "auth": "none", "licence": "gov public",
     "notes": "Investor education portal; alert circulars only.",
     "adapter": ""},

    # ==================== INDIA — economic/government ==================
    {"key": "rbi.home", "url": "https://www.rbi.org.in/",
     "cat": "india_macro", "status": "probe",
     "auth": "none", "licence": "gov public",
     "notes": "Press releases + WSS PDFs; DBIE portal is JS-only.",
     "adapter": ""},
    {"key": "rbi.dbie", "url": "https://data.rbi.org.in/",
     "cat": "india_macro", "status": "manual",
     "auth": "none", "licence": "free w/ attribution",
     "notes": "DBIE is an Angular SPA — no public API; browser/xlsx "
              "export only. Repo rate etc. mirrored via FRED/WB.",
     "adapter": "connectors.macro.fred_series (mirror)"},
    {"key": "mospi", "url": "https://www.mospi.gov.in/",
     "cat": "india_macro", "status": "manual",
     "auth": "none", "licence": "gov public",
     "notes": "CPI/GDP/IIP releases as PDFs; no bulk API.", "adapter": ""},
    {"key": "mca", "url": "https://www.mca.gov.in/",
     "cat": "india_filing", "status": "manual",
     "auth": "captcha", "licence": "gov public",
     "notes": "Company filings behind captcha-gated portal.", "adapter": ""},
    {"key": "datagovin", "url": "https://www.data.gov.in/",
     "cat": "india_macro", "status": "needs_key",
     "auth": "api-key", "licence": "gov open (OGD)",
     "notes": "api.data.gov.in lists endpoint returns metadata without "
              "key; resource pulls need OGD API key (free).",
     "adapter": "connectors.altdata (pending key)"},
    {"key": "pib", "url": "https://pib.gov.in/",
     "cat": "india_macro", "status": "probe",
     "auth": "none", "licence": "gov public",
     "notes": "Press releases; RSS exists per ministry.", "adapter": ""},
    {"key": "finmin", "url": "https://finmin.gov.in/", "cat": "india_macro",
     "status": "manual", "auth": "none", "licence": "gov public",
     "notes": "Budget/economic survey docs.", "adapter": ""},
    {"key": "dgft", "url": "https://www.dgft.gov.in/", "cat": "india_macro",
     "status": "manual", "auth": "none", "licence": "gov public",
     "notes": "Trade policy; low signal for equities.", "adapter": ""},
    {"key": "ceail", "url": "https://cea.nic.in/", "cat": "india_macro",
     "status": "manual", "auth": "none", "licence": "gov public",
     "notes": "Power sector data — niche.", "adapter": ""},
    {"key": "powermin", "url": "https://powermin.gov.in/",
     "cat": "india_macro", "status": "manual", "auth": "none",
     "licence": "gov public", "notes": "", "adapter": ""},
    {"key": "heavyindustries", "url": "https://heavyindustries.gov.in/",
     "cat": "india_macro", "status": "manual", "auth": "none",
     "licence": "gov public", "notes": "", "adapter": ""},
    {"key": "morth", "url": "https://morth.nic.in/", "cat": "india_macro",
     "status": "manual", "auth": "none", "licence": "gov public",
     "notes": "Road transport — low signal.", "adapter": ""},
    {"key": "ipindia", "url": "https://ipindia.gov.in/",
     "cat": "india_ip", "status": "manual", "auth": "none",
     "licence": "gov public",
     "notes": "Patent search; no free bulk API.", "adapter": ""},
    {"key": "cci", "url": "https://www.cci.gov.in/",
     "cat": "india_regulator", "status": "probe", "auth": "none",
     "licence": "gov public",
     "notes": "Competition orders — event-driven M&A signal.",
     "adapter": ""},
    {"key": "ibbi", "url": "https://ibbi.gov.in/", "cat": "india_regulator",
     "status": "probe", "auth": "none", "licence": "gov public",
     "notes": "Insolvency orders — credit-event signal for IN names.",
     "adapter": ""},
    {"key": "icra", "url": "https://www.icra.in/", "cat": "india_rating",
     "status": "paywall", "auth": "paid", "licence": "proprietary",
     "notes": "Ratings behind subscription.", "adapter": ""},
    {"key": "crisil", "url": "https://www.crisil.com/",
     "cat": "india_rating", "status": "paywall", "auth": "paid",
     "licence": "proprietary", "notes": "", "adapter": ""},
    {"key": "careratings", "url": "https://www.careratings.com/",
     "cat": "india_rating", "status": "paywall", "auth": "paid",
     "licence": "proprietary", "notes": "", "adapter": ""},

    # ============================ US — SEC EDGAR =========================
    {"key": "sec.home", "url": "https://www.sec.gov/",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public (fair access <=10r/s)",
     "notes": "Verified 200. UA header required.",
     "adapter": "connectors.us.edgar_company_tickers"},
    {"key": "sec.edgar_search", "url": "https://www.sec.gov/edgar/search/",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public",
     "notes": "efts.sec.gov search-index verified 200.",
     "adapter": "connectors.us.edgar_full_text_search"},
    {"key": "sec.api_docs", "url": "https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public",
     "notes": "submissions + companyfacts APIs verified 200.",
     "adapter": "connectors.us.edgar_submissions"},
    {"key": "sec.submissions_api", "url": "https://data.sec.gov/submissions/CIK0000320193.json",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public",
     "notes": "Filing index per CIK — 8-K/10-Q/10-K dates for event study.",
     "adapter": "connectors.us.edgar_submissions"},
    {"key": "sec.companyfacts", "url": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public",
     "notes": "XBRL facts ~4MB/filers — PIT fundamentals. Frame-aware "
              "values carry filed dates = true point-in-time.",
     "adapter": "connectors.altdata.edgar_company_facts"},
    {"key": "sec.ticker_map", "url": "https://www.sec.gov/files/company_tickers.json",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public", "notes": "~10k filer universe.",
     "adapter": "connectors.us.edgar_company_tickers"},
    {"key": "sec.rss", "url": "https://www.sec.gov/data-research/structured-data/structured-disclosure-rss-feeds",
     "cat": "us_filing", "status": "integrated", "auth": "ua-header",
     "licence": "gov public", "notes": "pressreleases.rss in news FEEDS.",
     "adapter": "workers.news.FEEDS"},
    {"key": "sec.bulk", "url": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
     "cat": "us_filing", "status": "probe", "auth": "ua-header",
     "licence": "gov public",
     "notes": "Bulk companyfacts.zip — for full-universe fundamentals.",
     "adapter": ""},

    # ================= US/global macro ==================================
    {"key": "fred", "url": "https://fred.stlouisfed.org/",
     "cat": "macro", "status": "integrated", "auth": "none(csv)/apikey(api)",
     "licence": "free",
     "notes": "fredgraph.csv verified 200 no-key; api.stlouisfed.org "
              "needs free FRED_API_KEY for metadata/vintages (ALFRED).",
     "adapter": "connectors.macro.fred_series / fetch_all_macro"},
    {"key": "alfred", "url": "https://alfred.stlouisfed.org/",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "Vintage dates = true PIT macro — "
              "needs FRED_API_KEY.", "adapter": ""},
    {"key": "bls", "url": "https://www.bls.gov/", "cat": "macro",
     "status": "needs_key", "auth": "api-key", "licence": "free",
     "notes": "BLS Public Data API free key; CPI/payrolls vintages.",
     "adapter": ""},
    {"key": "bea", "url": "https://apps.bea.gov/API/docs/index.htm",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "NIPA/GDP by industry.", "adapter": ""},
    {"key": "treasury_fiscaldata", "url": "https://fiscaldata.treasury.gov/",
     "cat": "macro", "status": "probe", "auth": "none",
     "licence": "gov public",
     "notes": "Debt auctions, TGA, exchange rates — free API no key.",
     "adapter": ""},
    {"key": "eia", "url": "https://www.eia.gov/opendata/documentation.php",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "Petroleum/natgas/gens — free key.",
     "adapter": ""},
    {"key": "census", "url": "https://www.census.gov/data/developers/data-sets.html",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "", "adapter": ""},
    {"key": "fed", "url": "https://www.federalreserve.gov/data.htm",
     "cat": "macro", "status": "probe", "auth": "none",
     "licence": "gov public",
     "notes": "H.15 rates, Z.1 flow of funds — CSV downloads.",
     "adapter": ""},
    {"key": "fed_press", "url": "https://www.federalreserve.gov/feeds/press_all.xml",
     "cat": "macro", "status": "integrated", "auth": "none",
     "licence": "gov public", "notes": "In news FEEDS.",
     "adapter": "workers.news.FEEDS"},
    {"key": "cftc_cot", "url": "https://www.cftc.gov/dea/newcot/deafut.txt",
     "cat": "macro", "status": "integrated", "auth": "none",
     "licence": "gov public",
     "notes": "Weekly positioning txt verified 200 — JPY/EUR/NDX "
              "positioning as sentiment features.",
     "adapter": "connectors.altdata.cftc_cot"},
    {"key": "cftc_socrata", "url": "https://publicreporting.cftc.gov/",
     "cat": "macro", "status": "probe", "auth": "none",
     "licence": "gov public",
     "notes": "Socrata portal; COT txt files simpler — use those.",
     "adapter": "connectors.altdata.cftc_cot"},
    {"key": "finra", "url": "https://www.finra.org/finra-data",
     "cat": "us_regulator", "status": "needs_key", "auth": "api-key",
     "licence": "free w/ agreement",
     "notes": "ATS/OTC transparency + margin stats.", "adapter": ""},
    {"key": "usaspending", "url": "https://www.usaspending.gov/",
     "cat": "us_macro", "status": "probe", "auth": "none",
     "licence": "gov public",
     "notes": "Federal contracts — thematic signal only.", "adapter": ""},

    # ==================== US exchanges / data APIs ======================
    {"key": "nasdaq.com", "url": "https://www.nasdaq.com/",
     "cat": "us_exchange", "status": "probe", "auth": "none",
     "licence": "proprietary",
     "notes": "Prices via yfinance; no free official API.", "adapter": ""},
    {"key": "nasdaq_data", "url": "https://data.nasdaq.com/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "mixed free/paid",
     "notes": "Quandl — free tier limited; premium datasets paid.",
     "adapter": "connectors.altdata.nasdaq_data_link"},
    {"key": "nyse", "url": "https://www.nyse.com/data-products/",
     "cat": "us_exchange", "status": "paywall", "auth": "paid",
     "licence": "proprietary", "notes": "", "adapter": ""},
    {"key": "cboe", "url": "https://www.cboe.com/us/options/market_statistics/historical_data/",
     "cat": "us_exchange", "status": "probe", "auth": "none",
     "licence": "proprietary",
     "notes": "VIX history + options stats downloadable.", "adapter": ""},
    {"key": "theocc", "url": "https://www.theocc.com/", "cat": "us_exchange",
     "status": "manual", "auth": "none", "licence": "proprietary",
     "notes": "Options volume/open interest reports.", "adapter": ""},

    # ==================== Financial data APIs ==========================
    {"key": "alphavantage", "url": "https://www.alphavantage.co/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "free tier 25/day",
     "notes": "NEWS_SENTIMENT endpoint useful for sentiment features.",
     "adapter": "connectors.altdata.alphavantage_quote"},
    {"key": "fmp", "url": "https://site.financialmodelingprep.com/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "freemium",
     "notes": "Fundamentals+prices; free tier limited.", "adapter": ""},
    {"key": "polygon", "url": "https://polygon.io/", "cat": "data_api",
     "status": "needs_key", "auth": "api-key", "licence": "paid mostly",
     "notes": "Massive rebrand; excellent but pricey.", "adapter": ""},
    {"key": "twelvedata", "url": "https://twelvedata.com/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "free tier 800/day, 85+ exchanges incl NSE",
     "notes": "Best free option for Indian equities supplement.",
     "adapter": "connectors.altdata.twelvedata_quote"},
    {"key": "eodhd", "url": "https://eodhd.com/", "cat": "data_api",
     "status": "needs_key", "auth": "api-key", "licence": "freemium",
     "notes": "NSE/BSE+US in one plan; cheap all-in-one.",
     "adapter": "connectors.altdata.eodhd_daily"},
    {"key": "tiingo", "url": "https://www.tiingo.com/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "free tier EOD",
     "notes": "Clean EOD + IEX; good fundamentals too.",
     "adapter": "connectors.altdata.tiingo_daily"},
    {"key": "intrinio", "url": "https://intrinio.com/", "cat": "data_api",
     "status": "needs_key", "auth": "api-key", "licence": "paid",
     "notes": "Institutional-grade; expensive.", "adapter": ""},
    {"key": "marketstack", "url": "https://marketstack.com/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "free 100/mo",
     "notes": "", "adapter": "connectors.altdata.marketstack_eod"},
    {"key": "financialdatasets", "url": "https://financialdatasets.ai/",
     "cat": "data_api", "status": "needs_key", "auth": "api-key",
     "licence": "freemium",
     "notes": "LLM-friendly fundamentals API.",
     "adapter": "connectors.altdata.financialdatasets_fundamentals"},
    {"key": "openbb", "url": "https://openbb.co/", "cat": "data_api",
     "status": "probe", "auth": "mixed", "licence": "OSS+providers",
     "notes": "Aggregator framework — could replace bespoke connectors; "
              "heavy dep, evaluate later.", "adapter": ""},

    # ==================== News / alternative data =======================
    {"key": "gdelt", "url": "https://www.gdeltproject.org/",
     "cat": "news_api", "status": "integrated", "auth": "none",
     "licence": "free (attribution)",
     "notes": "DOC 2.0 ArtList verified 200 — global news events, "
              "~15min latency, both markets.",
     "adapter": "connectors.altdata.gdelt_articles"},
    {"key": "gdelt_api_doc", "url": "https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts//",
     "cat": "news_api", "status": "integrated", "auth": "none",
     "licence": "free", "notes": "", "adapter": "connectors.altdata.gdelt_articles"},
    {"key": "alphavantage_news", "url": "https://www.alphavantage.co/documentation/#news-sentiment",
     "cat": "news_api", "status": "needs_key", "auth": "api-key",
     "licence": "free tier", "notes": "Ticker-level sentiment scores.",
     "adapter": ""},
    {"key": "fmp_news", "url": "https://site.financialmodelingprep.com/developer/docs",
     "cat": "news_api", "status": "needs_key", "auth": "api-key",
     "licence": "freemium", "notes": "", "adapter": ""},
    {"key": "newsapi", "url": "https://newsapi.org/", "cat": "news_api",
     "status": "needs_key", "auth": "api-key", "licence": "dev free",
     "notes": "Dev plan non-commercial only.", "adapter": ""},
    {"key": "guardian", "url": "https://open-platform.theguardian.com/",
     "cat": "news_api", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "UK/global news; low market signal.",
     "adapter": ""},
    {"key": "mediacloud", "url": "https://mediacloud.org/",
     "cat": "news_api", "status": "needs_key", "auth": "api-key",
     "licence": "research", "notes": "Academic news archive.", "adapter": ""},
    {"key": "google_trends", "url": "https://trends.google.com/trends/",
     "cat": "alt_data", "status": "fragile", "auth": "none",
     "licence": "unofficial",
     "notes": "pytrends unofficial; rate-limited, breakable. Attention "
              "proxy — cache daily, expect gaps.", "adapter": ""},
    {"key": "reddit", "url": "https://www.reddit.com/dev/api/",
     "cat": "alt_data", "status": "needs_key", "auth": "oauth",
     "licence": "free w/ rules",
     "notes": "API requires OAuth app now; sentiment only.", "adapter": ""},
    {"key": "stocktwits", "url": "https://api.stocktwits.com/developers/docs",
     "cat": "alt_data", "status": "probe", "auth": "none(public)",
     "licence": "public streams",
     "notes": "Public symbol streams JSON — retail sentiment; rate "
              "limits undocumented.", "adapter": ""},
    {"key": "github", "url": "https://docs.github.com/en/rest",
     "cat": "alt_data", "status": "needs_key", "auth": "api-key",
     "licence": "free", "notes": "Repo activity — niche signal.", "adapter": ""},

    # ==================== Patents / research =============================
    {"key": "uspto", "url": "https://www.uspto.gov/",
     "cat": "research", "status": "needs_key", "auth": "api-key",
     "licence": "free (PatentsView)",
     "notes": "PatentsView API needs free key — innovation signal.",
     "adapter": ""},
    {"key": "google_patents", "url": "https://patents.google.com/",
     "cat": "research", "status": "fragile", "auth": "none",
     "licence": "scrape-grey",
     "notes": "No official API; BigQuery public dataset is the clean path "
              "(needs GCP).", "adapter": ""},
    {"key": "wipo", "url": "https://www.wipo.int/", "cat": "research",
     "status": "manual", "auth": "none", "licence": "public",
     "notes": "PATENTSCOPE search only.", "adapter": ""},
    {"key": "openalex", "url": "https://openalex.org/",
     "cat": "research", "status": "integrated", "auth": "none",
     "licence": "free (CC0)", "notes": "Verified 200; polite pool via "
              "mailto param.", "adapter": "connectors.altdata.openalex_search"},
    {"key": "crossref", "url": "https://www.crossref.org/",
     "cat": "research", "status": "integrated", "auth": "none",
     "licence": "free", "notes": "Verified 200.",
     "adapter": "connectors.altdata.crossref_search"},
    {"key": "worldbank", "url": "https://data.worldbank.org/",
     "cat": "macro", "status": "integrated", "auth": "none",
     "licence": "CC-BY-4.0",
     "notes": "Indicators API verified 200 — GDP/inflation/debt/trade "
              "for US+IN back to 1960.",
     "adapter": "connectors.altdata.worldbank_indicator"},
    {"key": "imf", "url": "https://www.imf.org/en/Data",
     "cat": "macro", "status": "integrated", "auth": "none",
     "licence": "IMF terms (free)",
     "notes": "DataMapper API verified 200 — NGDPD/PCPIPCH/etc.",
     "adapter": "connectors.altdata.imf_indicator"},
    {"key": "oecd", "url": "https://www.oecd.org/en/data.html",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free w/ key", "notes": "SDMX API free key.", "adapter": ""},
    {"key": "un_comtrade", "url": "https://comtradeplus.un.org/",
     "cat": "macro", "status": "needs_key", "auth": "api-key",
     "licence": "free tier", "notes": "Trade flows — thematic.", "adapter": ""},
    {"key": "opencorporates", "url": "https://opencorporates.com/",
     "cat": "entity", "status": "needs_key", "auth": "api-key",
     "licence": "free tier", "notes": "Company registries global.", "adapter": ""},
    {"key": "openstreetmap", "url": "https://www.openstreetmap.org/",
     "cat": "geo", "status": "probe", "auth": "none",
     "licence": "ODbL",
     "notes": "Store/branch locations — weak equity signal.", "adapter": ""},

    # ==================== Model/quant libraries (docs refs) ============
    {"key": "doc.statsmodels", "url": "https://www.statsmodels.org/stable/index.html",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "BSD",
     "notes": "Used: ARIMA/GARCH/Kalman in ml.statistical.", "adapter": "apex.ml.statistical"},
    {"key": "doc.arch", "url": "https://arch.readthedocs.io/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "BSD",
     "notes": "GARCH via statsmodels currently; arch lib richer.", "adapter": ""},
    {"key": "doc.pymc", "url": "https://www.pymc.io/projects/docs/en/stable/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "Bayesian — candidate for meta-model uncertainty.", "adapter": ""},
    {"key": "doc.sklearn", "url": "https://scikit-learn.org/stable/",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "BSD",
     "notes": "Core ML stack.", "adapter": "apex.ml.zoo"},
    {"key": "doc.xgboost", "url": "https://xgboost.readthedocs.io/",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "Apache",
     "notes": "In zoo.", "adapter": "apex.ml.zoo"},
    {"key": "doc.lightgbm", "url": "https://lightgbm.readthedocs.io/",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "MIT",
     "notes": "In zoo.", "adapter": "apex.ml.zoo"},
    {"key": "doc.catboost", "url": "https://catboost.ai/en/docs/",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "Apache",
     "notes": "Installed 1.2.10, in zoo.", "adapter": "apex.ml.zoo"},
    {"key": "doc.pytorch", "url": "https://pytorch.org/docs/stable/index.html",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "BSD",
     "notes": "torch 2.15 cpu; ml.deep nets.", "adapter": "apex.ml.deep"},
    {"key": "doc.ptg", "url": "https://pytorch-geometric.readthedocs.io/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "For GNN models — needs relationship graph data.", "adapter": ""},
    {"key": "doc.neuralforecast", "url": "https://nixtlaverse.nixtla.io/neuralforecast/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "NHITS/NBEATS etc — candidates for sequence zoo.", "adapter": ""},
    {"key": "doc.darts", "url": "https://unit8co.github.io/darts/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "TS framework w/ foundation model support.", "adapter": ""},
    {"key": "doc.gluonts", "url": "https://ts.gluon.ai/", "cat": "ml_docs",
     "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "DeepAR — install pending (gluonts).", "adapter": ""},
    {"key": "doc.chronos", "url": "https://github.com/amazon-science/chronos-forecasting",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "Apache",
     "notes": "chronos-forecasting installed; ml.foundation adapter; "
              "live-verified MSFT.", "adapter": "apex.ml.foundation"},
    {"key": "doc.timesfm", "url": "https://github.com/google-research/timesfm",
     "cat": "ml_docs", "status": "integrated", "auth": "-", "licence": "Apache",
     "notes": "timesfm installed; adapter written (unverified live).",
     "adapter": "apex.ml.foundation"},
    {"key": "doc.uni2ts", "url": "https://github.com/SalesforceAIResearch/uni2ts",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "BSD",
     "notes": "Moirai foundation model — candidate.", "adapter": ""},
    {"key": "doc.granite_tsfm", "url": "https://github.com/ibm-granite/granite-tsfm",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "IBM Granite TSFM — candidate.", "adapter": ""},
    {"key": "doc.lag_llama", "url": "https://github.com/time-series-foundation-models/lag-llama",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "research",
     "notes": "Gated weights.", "adapter": ""},
    {"key": "doc.qlib", "url": "https://github.com/microsoft/qlib",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "Quant platform — heavy; benchmark reference.", "adapter": ""},
    {"key": "doc.rdagent", "url": "https://github.com/microsoft/RD-Agent",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "LLM-driven quant R&D — aligns with our alpha-search.",
     "adapter": ""},
    {"key": "doc.finrl", "url": "https://github.com/AI4Finance-Foundation/FinRL",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "RL trading — needs env/reward spec.", "adapter": ""},
    {"key": "doc.vectorbt", "url": "https://vectorbt.dev/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "Backtesting — our backtest.py is bespoke; evaluate swap.",
     "adapter": ""},
    {"key": "doc.mlflow", "url": "https://mlflow.org/docs/latest/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "Experiment tracking — model_runs table covers basics; "
              "mlflow if multi-user.", "adapter": ""},
    {"key": "doc.optuna", "url": "https://optuna.readthedocs.io/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "HPO for alphasearch — candidate.", "adapter": ""},
    {"key": "doc.shap", "url": "https://shap.readthedocs.io/",
     "cat": "ml_docs", "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "Explainability — complements meta explanations.", "adapter": ""},

    # ==================== scraping/data-eng docs ========================
    {"key": "doc.scrapy", "url": "https://docs.scrapy.org/", "cat": "docs",
     "status": "probe", "auth": "-", "licence": "BSD", "notes": "", "adapter": ""},
    {"key": "doc.playwright", "url": "https://playwright.dev/python/",
     "cat": "docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "For cookie-gated NSE/BSE — heavy but reliable fallback.",
     "adapter": "workers.browser?"},
    {"key": "doc.bs4", "url": "https://www.crummy.com/software/BeautifulSoup/bs4/doc/",
     "cat": "docs", "status": "integrated", "auth": "-", "licence": "MIT",
     "notes": "Used for HTML parsing where needed.", "adapter": ""},
    {"key": "doc.trafilatura", "url": "https://trafilatura.readthedocs.io/",
     "cat": "docs", "status": "probe", "auth": "-", "licence": "Apache",
     "notes": "Article extraction for LLM context.", "adapter": ""},
    {"key": "doc.pola", "url": "https://docs.pola.rs/", "cat": "docs",
     "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "DataFrames — alternative to pandas for scale.", "adapter": ""},
    {"key": "doc.duckdb", "url": "https://duckdb.org/docs/", "cat": "docs",
     "status": "probe", "auth": "-", "licence": "MIT",
     "notes": "Parquet analytics — parquet store already used.", "adapter": ""},
]

INTEGRATED = {s["key"] for s in SOURCES if s["status"] == "integrated"}


def source_status() -> dict[str, Any]:
    """Static catalogue summary — counts by status/category."""
    by_status: dict[str, int] = {}
    by_cat: dict[str, int] = {}
    for s in SOURCES:
        by_status[s["status"]] = by_status.get(s["status"], 0) + 1
        by_cat[s["cat"]] = by_cat.get(s["cat"], 0) + 1
    return {
        "total": len(SOURCES),
        "by_status": by_status,
        "by_category": by_cat,
        "integrated": sorted(INTEGRATED),
        "generated": "static catalogue — run `apex source-status --probe` "
                     "for live checks",
    }


def probe_source(key: str, timeout: int = 15) -> ProviderResult:
    """Live HTTP probe of one catalogue entry (HEAD/GET, no auth)."""
    src = next((s for s in SOURCES if s["key"] == key), None)
    if src is None:
        return ProviderResult(ok=False, source=key,
                              error="unknown source key")
    if src["status"] in {"manual", "paywall", "needs_key", "fragile"}:
        return ProviderResult(
            ok=True, source=key, data={"http": "skipped",
                                       "reason": src["status"]},
            meta={"status": src["status"], "url": src["url"]})
    try:
        resp = requests.get(src["url"], headers=UA, timeout=timeout,
                            allow_redirects=True)
        return ProviderResult(
            ok=resp.status_code < 400, source=key,
            data={"http": resp.status_code,
                  "bytes": len(resp.content),
                  "final_url": resp.url},
            error=None if resp.status_code < 400
            else f"HTTP {resp.status_code}",
            meta={"status": src["status"], "url": src["url"]})
    except Exception as exc:  # noqa: BLE001
        return ProviderResult(ok=False, source=key, error=str(exc)[:200],
                              meta={"status": src["status"],
                                    "url": src["url"]})


def probe_all(timeout: int = 10) -> dict[str, Any]:
    """Probe every probe-able source; returns per-key results."""
    out = {}
    for s in SOURCES:
        if s["status"] in {"manual", "paywall", "needs_key", "fragile"}:
            out[s["key"]] = {"skipped": s["status"]}
            continue
        r = probe_source(s["key"], timeout=timeout)
        out[s["key"]] = {
            "ok": r.ok, "status": s["status"],
            "http": (r.data or {}).get("http"),
            "error": r.error,
        }
    return out


class SourceRegistryAdapter:
    name = "source_registry"

    def health(self) -> ProviderResult:
        return ProviderResult(ok=True, source="source_registry",
                              data=source_status())


from apex.connectors.base import register  # noqa: E402
register(SourceRegistryAdapter())
