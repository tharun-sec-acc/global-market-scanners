"""APEX ORM models — security master, intelligence, predictions, ops.

Design rules:
- ``security_id`` is the internal key; a ticker is NEVER a global identifier.
- Issuer-level and security-level identity are separate tables.
- Every externally-sourced record carries provenance + retrieval timestamps.
- Prediction ledger is append-only and point-in-time honest.
"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from apex.db import Base


def _uuid() -> str:
    return uuid.uuid4().hex


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Country(str, enum.Enum):
    INDIA = "IN"
    US = "US"


class AssetType(str, enum.Enum):
    EQUITY = "equity"
    ETF = "etf"
    ADR = "adr"
    INDEX = "index"
    FUTURE = "future"
    OPTION = "option"
    BOND = "bond"
    OTHER = "other"


class Segment(str, enum.Enum):
    MAINBOARD = "mainboard"
    SME = "sme"
    SMALLCAP = "smallcap"
    MIDCAP = "midcap"
    LARGECAP = "largecap"
    UNKNOWN = "unknown"


class ListingStatus(str, enum.Enum):
    ACTIVE = "active"
    SUSPENDED = "suspended"
    DELISTED = "delisted"
    PENDING = "pending"


class EventType(str, enum.Enum):
    ORDER_WIN = "order_win"
    CONTRACT_AWARD = "contract_award"
    NEW_CUSTOMER = "new_customer"
    CAPACITY_EXPANSION = "capacity_expansion"
    NEW_FACILITY = "new_facility"
    PRODUCT_LAUNCH = "product_launch"
    REGULATORY_APPROVAL = "regulatory_approval"
    GOVERNMENT_TENDER = "government_tender"
    POLICY_CHANGE = "policy_change"
    MA_ACTIVITY = "ma_activity"
    FUNDRAISING = "fundraising"
    DEBT_REDUCTION = "debt_reduction"
    PROMOTER_BUY = "promoter_buy"
    PROMOTER_SELL = "promoter_sell"
    INSIDER_BUY = "insider_buy"
    INSIDER_SELL = "insider_sell"
    BULK_DEAL = "bulk_deal"
    BLOCK_DEAL = "block_deal"
    OWNERSHIP_CHANGE = "ownership_change"
    SHARE_PLEDGE = "share_pledge"
    PLEDGE_REDUCTION = "pledge_reduction"
    MGMT_CHANGE = "mgmt_change"
    AUDITOR_RESIGNATION = "auditor_resignation"
    LITIGATION = "litigation"
    REGULATORY_ACTION = "regulatory_action"
    EARNINGS_SURPRISE = "earnings_surprise"
    MARGIN_EXPANSION = "margin_expansion"
    MARGIN_CONTRACTION = "margin_contraction"
    CASHFLOW_DETERIORATION = "cashflow_deterioration"
    COMMODITY_MOVE = "commodity_move"
    SUPPLY_CHAIN = "supply_chain"
    SECTOR_DEVELOPMENT = "sector_development"
    GEOPOLITICAL = "geopolitical"
    OTHER = "other"


class SourceTier(str, enum.Enum):
    """How much the source itself is trusted as a fact carrier."""

    OFFICIAL_DISCLOSURE = "official_disclosure"  # exchange/regulator filing
    COMPANY_STATEMENT = "company_statement"  # company PR / IR
    ESTABLISHED_MEDIA = "established_media"
    OTHER_MEDIA = "other_media"
    RUMOUR = "rumour"
    MODEL_GENERATED = "model_generated"


class VerificationStatus(str, enum.Enum):
    UNVERIFIED = "unverified"
    SINGLE_SOURCE = "single_source"
    MULTI_SOURCE = "multi_source"
    OFFICIALLY_CONFIRMED = "officially_confirmed"
    CONTRADICTED = "contradicted"


class OpportunityState(str, enum.Enum):
    WATCH = "WATCH"
    WAIT = "WAIT"
    SETUP_FORMING = "SETUP_FORMING"
    CONFIRMED_SETUP = "CONFIRMED_SETUP"
    INVALIDATED = "INVALIDATED"
    AVOID = "AVOID"


class Horizon(str, enum.Enum):
    NEXT_SESSION = "1d"
    SWING_1W = "5d"
    SWING_2_4W = "10-20d"
    MONTH_2_3M = "30-60d"
    QUARTER = "90-120d"
    LONG_TERM = "long"


class AlertSeverity(str, enum.Enum):
    INFO = "info"
    WATCH = "watch"
    ACTION = "action"
    CRITICAL = "critical"


class Regime(str, enum.Enum):
    STRONG_BULL = "strong_bull"
    WEAK_BULL = "weak_bull"
    SIDEWAYS = "sideways"
    HIGH_VOL = "high_vol"
    BEAR = "bear"
    PANIC = "panic"


class PredictionStatus(str, enum.Enum):
    PENDING = "pending"
    EVALUATED = "evaluated"
    EXPIRED = "expired"
    VOID = "void"  # security delisted / data missing


class WorkerStatus(str, enum.Enum):
    IDLE = "idle"
    RUNNING = "running"
    ERROR = "error"
    DISABLED = "disabled"


# ---------------------------------------------------------------------------
# Security master
# ---------------------------------------------------------------------------


class Issuer(Base):
    __tablename__ = "issuers"

    issuer_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    country: Mapped[str] = mapped_column(String(2), nullable=False)
    sector: Mapped[str | None] = mapped_column(String(120))
    industry: Mapped[str | None] = mapped_column(String(160))
    website: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    securities: Mapped[list["Security"]] = relationship(back_populates="issuer")


class Security(Base):
    __tablename__ = "securities"
    __table_args__ = (
        UniqueConstraint("country", "exchange", "symbol", name="uq_security_listing"),
        Index("ix_sec_status", "status"),
        Index("ix_sec_issuer", "issuer_id"),
    )

    security_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    issuer_id: Mapped[str | None] = mapped_column(ForeignKey("issuers.issuer_id"))
    isin: Mapped[str | None] = mapped_column(String(12))
    country: Mapped[str] = mapped_column(String(2), nullable=False)
    exchange: Mapped[str] = mapped_column(String(20), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    asset_type: Mapped[AssetType] = mapped_column(
        Enum(AssetType, native_enum=False), default=AssetType.EQUITY
    )
    segment: Mapped[Segment] = mapped_column(
        Enum(Segment, native_enum=False), default=Segment.UNKNOWN
    )
    sector: Mapped[str | None] = mapped_column(String(120))
    industry: Mapped[str | None] = mapped_column(String(160))
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    listing_date: Mapped[date | None] = mapped_column(Date)
    delisting_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[ListingStatus] = mapped_column(
        Enum(ListingStatus, native_enum=False), default=ListingStatus.ACTIVE
    )
    # Provider identifiers, e.g. {"yfinance": "RELIANCE.NS", "cik": "...", "nse": "..."}
    provider_refs: Mapped[dict] = mapped_column(JSON, default=dict)
    trading_calendar: Mapped[str] = mapped_column(String(20), default="")
    provenance: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    issuer: Mapped[Issuer | None] = relationship(back_populates="securities")
    aliases: Mapped[list["SecurityAlias"]] = relationship(
        back_populates="security", cascade="all, delete-orphan"
    )
    listings: Mapped[list["Listing"]] = relationship(
        back_populates="security", cascade="all, delete-orphan"
    )

    @property
    def yf_symbol(self) -> str:
        return str(self.provider_refs.get("yfinance") or self.symbol)


class SecurityAlias(Base):
    """Historical ticker / name spellings for one security."""

    __tablename__ = "security_aliases"
    __table_args__ = (UniqueConstraint("symbol", "exchange", "valid_from", name="uq_alias"),)

    alias_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(
        ForeignKey("securities.security_id"), nullable=False
    )
    symbol: Mapped[str] = mapped_column(String(60), nullable=False)
    exchange: Mapped[str] = mapped_column(String(20), default="")
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(String(60), default="")

    security: Mapped[Security] = relationship(back_populates="aliases")


class Listing(Base):
    """A security's presence on an exchange over a date range."""

    __tablename__ = "listings"
    __table_args__ = (
        UniqueConstraint("security_id", "exchange", "valid_from", name="uq_listing_span"),
    )

    listing_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(
        ForeignKey("securities.security_id"), nullable=False
    )
    exchange: Mapped[str] = mapped_column(String(20), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    status: Mapped[ListingStatus] = mapped_column(
        Enum(ListingStatus, native_enum=False), default=ListingStatus.ACTIVE
    )

    security: Mapped[Security] = relationship(back_populates="listings")


# ---------------------------------------------------------------------------
# Intelligence: documents, news, events, relationships
# ---------------------------------------------------------------------------


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("url", name="uq_doc_url"),)

    doc_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    kind: Mapped[str] = mapped_column(String(40), default="other")
    source: Mapped[str] = mapped_column(String(120), default="")
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    title: Mapped[str] = mapped_column(String(500), default="")
    published_at: Mapped[datetime | None] = mapped_column(DateTime)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    storage_path: Mapped[str | None] = mapped_column(String(500))
    raw: Mapped[dict] = mapped_column(JSON, default=dict)


class NewsItem(Base):
    __tablename__ = "news_items"
    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_news_hash"),
        Index("ix_news_pub", "published_at"),
    )

    item_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    url: Mapped[str] = mapped_column(String(1000), default="")
    title: Mapped[str] = mapped_column(String(600), default="")
    publisher: Mapped[str] = mapped_column(String(160), default="")
    feed: Mapped[str] = mapped_column(String(160), default="")
    published_at: Mapped[datetime | None] = mapped_column(DateTime)
    retrieved_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    content: Mapped[str] = mapped_column(Text, default="")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    source_tier: Mapped[SourceTier] = mapped_column(
        Enum(SourceTier, native_enum=False), default=SourceTier.OTHER_MEDIA
    )
    # Set by the extraction worker
    classification: Mapped[dict | None] = mapped_column(JSON)
    processed: Mapped[bool] = mapped_column(Boolean, default=False)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_events_type_date", "event_type", "event_date"),)

    event_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    item_id: Mapped[str | None] = mapped_column(ForeignKey("news_items.item_id"))
    doc_id: Mapped[str | None] = mapped_column(ForeignKey("documents.doc_id"))
    event_type: Mapped[EventType] = mapped_column(
        Enum(EventType, native_enum=False), default=EventType.OTHER
    )
    country: Mapped[str | None] = mapped_column(String(2))
    sector: Mapped[str | None] = mapped_column(String(120))
    headline: Mapped[str] = mapped_column(String(600), default="")
    summary: Mapped[str] = mapped_column(Text, default="")
    event_date: Mapped[datetime | None] = mapped_column(DateTime)
    published_at: Mapped[datetime | None] = mapped_column(DateTime)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    materiality: Mapped[float] = mapped_column(Float, default=0.0)
    sentiment: Mapped[float] = mapped_column(Float, default=0.0)  # -1..+1
    direction: Mapped[str] = mapped_column(String(10), default="neutral")
    source_tier: Mapped[SourceTier] = mapped_column(
        Enum(SourceTier, native_enum=False), default=SourceTier.OTHER_MEDIA
    )
    verification: Mapped[VerificationStatus] = mapped_column(
        Enum(VerificationStatus, native_enum=False),
        default=VerificationStatus.UNVERIFIED,
    )
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    contradictory_evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    securities: Mapped[list["EventSecurity"]] = relationship(
        back_populates="event", cascade="all, delete-orphan"
    )


class EventSecurity(Base):
    __tablename__ = "event_securities"
    __table_args__ = (UniqueConstraint("event_id", "security_id", name="uq_event_sec"),)

    link_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    event_id: Mapped[str] = mapped_column(ForeignKey("events.event_id"), nullable=False)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    role: Mapped[str] = mapped_column(String(40), default="affected")

    event: Mapped[Event] = relationship(back_populates="securities")


class Relationship(Base):
    """Cross-market / governance relationship with evidence."""

    __tablename__ = "relationships"
    __table_args__ = (
        Index("ix_rel_from", "from_security_id"),
        Index("ix_rel_to", "to_security_id"),
    )

    rel_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    from_security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    to_security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    from_issuer_id: Mapped[str | None] = mapped_column(ForeignKey("issuers.issuer_id"))
    to_issuer_id: Mapped[str | None] = mapped_column(ForeignKey("issuers.issuer_id"))
    rel_type: Mapped[str] = mapped_column(String(40), nullable=False)
    # supplier|customer|competitor|peer|commodity|currency|geographic|policy|
    # ownership|contract
    mechanism: Mapped[str] = mapped_column(Text, default="")
    direction: Mapped[str] = mapped_column(String(10), default="neutral")
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    source: Mapped[str] = mapped_column(String(200), default="")
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


# ---------------------------------------------------------------------------
# Analytics outputs: fundamentals, scores, regime, predictions
# ---------------------------------------------------------------------------


class FundamentalSnapshot(Base):
    __tablename__ = "fundamental_snapshots"
    __table_args__ = (
        UniqueConstraint(
            "security_id", "period_end", "metric_set", name="uq_fund_snapshot"
        ),
    )

    snap_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    filed_at: Mapped[datetime | None] = mapped_column(DateTime)
    metric_set: Mapped[str] = mapped_column(String(40), default="annual")
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    source: Mapped[str] = mapped_column(String(80), default="")
    retrieved_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class SignalScore(Base):
    """One scored evaluation of one security at one point in time."""

    __tablename__ = "signal_scores"
    __table_args__ = (
        Index("ix_score_sec_date", "security_id", "as_of"),
        Index("ix_score_state", "state"),
    )

    score_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    horizon: Mapped[str] = mapped_column(String(20), default="30-60d")
    state: Mapped[OpportunityState] = mapped_column(
        Enum(OpportunityState, native_enum=False), default=OpportunityState.WATCH
    )
    opportunity_score: Mapped[float] = mapped_column(Float, default=0.0)
    components: Mapped[dict] = mapped_column(JSON, default=dict)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    missing_info: Mapped[list] = mapped_column(JSON, default=list)
    regime: Mapped[str | None] = mapped_column(String(20))
    model_version: Mapped[str] = mapped_column(String(80), default="score_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class RegimeHistory(Base):
    __tablename__ = "regime_history"
    __table_args__ = (UniqueConstraint("market", "as_of", name="uq_regime_day"),)

    regime_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    market: Mapped[str] = mapped_column(String(10), nullable=False)  # IN / US
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    regime: Mapped[Regime] = mapped_column(Enum(Regime, native_enum=False))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)


class Prediction(Base):
    """Append-only prediction ledger entry."""

    __tablename__ = "predictions"
    __table_args__ = (Index("ix_pred_status", "status", "resolve_by"),)

    prediction_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), default="v1")
    horizon: Mapped[str] = mapped_column(String(20), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    resolve_by: Mapped[date] = mapped_column(Date, nullable=False)
    # Point-in-time record
    features: Mapped[dict] = mapped_column(JSON, default=dict)
    signal: Mapped[dict] = mapped_column(JSON, default=dict)
    regime: Mapped[str | None] = mapped_column(String(20))
    expected_return: Mapped[float | None] = mapped_column(Float)
    probability: Mapped[float | None] = mapped_column(Float)
    uncertainty: Mapped[float | None] = mapped_column(Float)
    entry_assumptions: Mapped[dict] = mapped_column(JSON, default=dict)
    invalidation: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[PredictionStatus] = mapped_column(
        Enum(PredictionStatus, native_enum=False),
        default=PredictionStatus.PENDING,
    )

    outcome: Mapped["PredictionOutcome | None"] = relationship(
        back_populates="prediction", uselist=False, cascade="all, delete-orphan"
    )


class PredictionOutcome(Base):
    __tablename__ = "prediction_outcomes"

    outcome_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    prediction_id: Mapped[str] = mapped_column(
        ForeignKey("predictions.prediction_id"), nullable=False, unique=True
    )
    actual_return: Mapped[float | None] = mapped_column(Float)
    benchmark_return: Mapped[float | None] = mapped_column(Float)
    excess_return: Mapped[float | None] = mapped_column(Float)
    hit: Mapped[bool | None] = mapped_column(Boolean)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    notes: Mapped[str] = mapped_column(Text, default="")

    prediction: Mapped[Prediction] = relationship(back_populates="outcome")


class ModelRegistry(Base):
    __tablename__ = "model_registry"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_version"),)

    model_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    version: Mapped[str] = mapped_column(String(40), nullable=False)
    kind: Mapped[str] = mapped_column(String(40), default="classifier")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="candidate")
    # candidate|shadow|production|retired
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


# ---------------------------------------------------------------------------
# Ops: workers, heartbeats, checkpoints, alerts
# ---------------------------------------------------------------------------


class WorkerHeartbeat(Base):
    __tablename__ = "worker_heartbeats"

    worker: Mapped[str] = mapped_column(String(80), primary_key=True)
    status: Mapped[WorkerStatus] = mapped_column(
        Enum(WorkerStatus, native_enum=False), default=WorkerStatus.IDLE
    )
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_success_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_error: Mapped[str | None] = mapped_column(Text)
    run_count: Mapped[int] = mapped_column(Integer, default=0)
    meta: Mapped[dict] = mapped_column(JSON, default=dict)


class JobCheckpoint(Base):
    __tablename__ = "job_checkpoints"
    __table_args__ = (UniqueConstraint("worker", "key", name="uq_checkpoint"),)

    checkpoint_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    worker: Mapped[str] = mapped_column(String(80), nullable=False)
    key: Mapped[str] = mapped_column(String(200), nullable=False)
    state: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )


class WorkerFailure(Base):
    __tablename__ = "worker_failures"

    failure_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    worker: Mapped[str] = mapped_column(String(80), nullable=False)
    failed_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    error: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[dict] = mapped_column(JSON, default=dict)
    resolved: Mapped[bool] = mapped_column(Boolean, default=False)


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (Index("ix_alert_created", "created_at"),)

    alert_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    kind: Mapped[str] = mapped_column(String(60), nullable=False)
    severity: Mapped[AlertSeverity] = mapped_column(
        Enum(AlertSeverity, native_enum=False), default=AlertSeverity.INFO
    )
    security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    title: Mapped[str] = mapped_column(String(400), default="")
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)


# ---------------------------------------------------------------------------
# Watchlists, people/relationships, documents, research reports
# ---------------------------------------------------------------------------


class Watchlist(Base):
    __tablename__ = "watchlists"

    watchlist_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    kind: Mapped[str] = mapped_column(String(40), default="manual")
    # manual | growth_inflection | unusual_activity | model_top
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    items: Mapped[list["WatchlistItem"]] = relationship(
        back_populates="watchlist", cascade="all, delete-orphan"
    )


class WatchlistItem(Base):
    __tablename__ = "watchlist_items"
    __table_args__ = (UniqueConstraint("watchlist_id", "security_id", name="uq_wl_item"),)

    item_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    watchlist_id: Mapped[str] = mapped_column(
        ForeignKey("watchlists.watchlist_id"), nullable=False
    )
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    note: Mapped[str] = mapped_column(Text, default="")
    added_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    watchlist: Mapped[Watchlist] = relationship(back_populates="items")


class Person(Base):
    """A real-world person in the relationship graph (politician, promoter,
    director, donor). Kept separate from issuers/securities — personal
    relationships must never be conflated with corporate ownership."""

    __tablename__ = "people"

    person_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    country: Mapped[str | None] = mapped_column(String(2))
    role: Mapped[str] = mapped_column(String(120), default="")
    # politician | promoter | director | executive | donor | other
    source: Mapped[str] = mapped_column(String(200), default="")
    provenance: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class DocumentChunk(Base):
    """Chunked document text for RAG retrieval (annual reports, filings)."""

    __tablename__ = "document_chunks"
    __table_args__ = (Index("ix_chunk_doc", "doc_id"),)

    chunk_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.doc_id"), nullable=False)
    security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    seq: Mapped[int] = mapped_column(Integer, default=0)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    embedding: Mapped[list | None] = mapped_column(JSON)  # Ollama nomic-embed-text
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class GovernmentContract(Base):
    """Public contract/tender award involving a company or government body."""

    __tablename__ = "government_contracts"

    contract_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    issuer_id: Mapped[str | None] = mapped_column(ForeignKey("issuers.issuer_id"))
    person_id: Mapped[str | None] = mapped_column(ForeignKey("people.person_id"))
    agency: Mapped[str] = mapped_column(String(300), default="")
    title: Mapped[str] = mapped_column(String(500), default="")
    value: Mapped[float | None] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(3), default="INR")
    awarded_on: Mapped[date | None] = mapped_column(Date)
    source: Mapped[str] = mapped_column(String(300), default="")
    source_url: Mapped[str] = mapped_column(String(1000), default="")
    verification: Mapped[VerificationStatus] = mapped_column(
        Enum(VerificationStatus, native_enum=False),
        default=VerificationStatus.UNVERIFIED,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class PolicyExposure(Base):
    """Company/sector exposure to a government policy or regulation."""

    __tablename__ = "policy_exposures"

    exposure_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str | None] = mapped_column(ForeignKey("securities.security_id"))
    sector: Mapped[str | None] = mapped_column(String(120))
    policy: Mapped[str] = mapped_column(String(300), nullable=False)
    direction: Mapped[str] = mapped_column(String(20), default="neutral")
    # beneficiary | adversely_affected | neutral
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    source: Mapped[str] = mapped_column(String(300), default="")
    valid_from: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ResearchReport(Base):
    """Generated explainable research report with citations."""

    __tablename__ = "research_reports"

    report_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    kind: Mapped[str] = mapped_column(String(40), default="company_brief")
    model: Mapped[str] = mapped_column(String(120), default="")
    content: Mapped[str] = mapped_column(Text, default="")
    citations: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Signal(Base):
    """Standard signal schema — every strategy/screen emits these (spec §4/§8).

    Distinguishes observed_at (when the market data ends) from available_at
    (when the signal could first be known) — the PIT contract.
    """

    __tablename__ = "signals"
    __table_args__ = (
        Index("ix_signal_sec", "security_id", "signal_type", "observed_at"),
    )

    signal_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    security_id: Mapped[str] = mapped_column(ForeignKey("securities.security_id"), nullable=False)
    signal_type: Mapped[str] = mapped_column(String(80), nullable=False)
    # e.g. "screener:ema", "apex:momentum", "apex:event_materiality"
    direction: Mapped[str] = mapped_column(String(10), default="neutral")
    signal_value: Mapped[float | None] = mapped_column(Float)
    confidence: Mapped[float | None] = mapped_column(Float)
    time_horizon: Mapped[str] = mapped_column(String(40), default="")
    observed_at: Mapped[datetime | None] = mapped_column(DateTime)
    available_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    source: Mapped[str] = mapped_column(String(120), default="")
    model_version: Mapped[str] = mapped_column(String(80), default="")
    explanation: Mapped[str] = mapped_column(Text, default="")
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    risk_flags: Mapped[list] = mapped_column(JSON, default=list)


class Hypothesis(Base):
    """Quant research hypothesis registry (spec Phase 10).

    Every signal/screen/model claim is registered BEFORE outcomes are known.
    Lifecycle: proposed -> active -> validated | rejected | inconclusive.
    Results must cite the evaluation method (event study / walk-forward /
    prediction-ledger slice) — 'it went up' is not a result.
    """

    __tablename__ = "hypotheses"

    hypothesis_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    statement: Mapped[str] = mapped_column(Text, default="")
    mechanism: Mapped[str] = mapped_column(Text, default="")
    universe: Mapped[str] = mapped_column(String(120), default="")
    horizon: Mapped[str] = mapped_column(String(40), default="")
    signal_ref: Mapped[str] = mapped_column(String(200), default="")
    # e.g. "signal_scores.components.momentum" or "screener:rs_breakout"
    failure_conditions: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="proposed")
    # proposed | active | validated | rejected | inconclusive
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    # {method, n, period, metrics, benchmark, notes, evaluated_at}
    registered_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime)


# ---------------------------------------------------------------------------
# Canonical ML contracts (directive §3/§7/§10/§12/§19/§26)
# ---------------------------------------------------------------------------


class FeatureDefinition(Base):
    """Canonical feature registry — every feature the ML stack may use.

    ``features.py`` self-registers at import; the registry is the single
    source of truth for name/block/formula/version so experiments can pin
    ``feature_set_version`` and reproduce exactly.
    """

    __tablename__ = "feature_definitions"

    name: Mapped[str] = mapped_column(String(80), primary_key=True)
    block: Mapped[str] = mapped_column(String(40), default="price")
    # price | volatility | volume | technical | fundamental | valuation |
    # cross_sectional | event
    formula: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(200), default="")
    lookback_days: Mapped[int] = mapped_column(Integer, default=0)
    missing_policy: Mapped[str] = mapped_column(String(40), default="median")
    version: Mapped[str] = mapped_column(String(20), default="1")
    unit_test: Mapped[str] = mapped_column(String(200), default="")
    description: Mapped[str] = mapped_column(Text, default="")
    registered_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ModelRun(Base):
    """Experiment record — one row per train/eval attempt (§10).

    Distinct from ``model_registry`` (lifecycle state): this is the
    *experiment log* — hyperparams, data version, split spec, seed,
    metrics, artifact. Promotion decisions cite run_ids.
    """

    __tablename__ = "model_runs"
    __table_args__ = (
        Index("ix_modelrun_model", "model_name", "task", "created_at"),
    )

    run_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_version: Mapped[str] = mapped_column(String(40), default="")
    family: Mapped[str] = mapped_column(String(40), default="")
    task: Mapped[str] = mapped_column(String(40), default="")
    horizon: Mapped[str] = mapped_column(String(20), default="")
    kind: Mapped[str] = mapped_column(String(20), default="")
    features: Mapped[list] = mapped_column(JSON, default=list)
    feature_set_version: Mapped[str] = mapped_column(String(20), default="")
    hyperparams: Mapped[dict] = mapped_column(JSON, default=dict)
    train_window: Mapped[dict] = mapped_column(JSON, default=dict)
    # {start, end, n}
    val_window: Mapped[dict] = mapped_column(JSON, default=dict)
    test_window: Mapped[dict] = mapped_column(JSON, default=dict)
    universe: Mapped[str] = mapped_column(String(120), default="")
    benchmark: Mapped[str] = mapped_column(String(40), default="")
    data_version: Mapped[str] = mapped_column(String(80), default="")
    seed: Mapped[int | None] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="completed")
    # completed | failed | running
    artifact_path: Mapped[str] = mapped_column(String(400), default="")
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class AlphaCandidate(Base):
    """Discovered alpha/factor with lifecycle (§12).

    DISCOVERED -> VALIDATING -> APPROVED -> ACTIVE -> DECAYING -> RETIRED.
    Nothing reaches ACTIVE without walk-forward + cost + multiple-testing
    evidence recorded in ``alpha_experiments``.
    """

    __tablename__ = "alpha_candidates"

    candidate_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(300), nullable=False)
    definition: Mapped[dict] = mapped_column(JSON, default=dict)
    # {kind: feature_combo|expression|model, spec, features, params}
    source: Mapped[str] = mapped_column(String(60), default="manual")
    # manual | alphasearch | genetic | symbolic | imported
    market: Mapped[str] = mapped_column(String(10), default="")
    task: Mapped[str] = mapped_column(String(40), default="")
    status: Mapped[str] = mapped_column(String(20), default="DISCOVERED")
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    # latest {ic, rank_ic, auc, sharpe, p_value, n}
    rationale: Mapped[str] = mapped_column(Text, default="")
    discovered_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow,
                                                onupdate=_utcnow)


class AlphaExperiment(Base):
    """One validation attempt against an alpha candidate (§12/§10)."""

    __tablename__ = "alpha_experiments"
    __table_args__ = (
        Index("ix_alphaexp_cand", "candidate_id", "created_at"),
    )

    experiment_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    candidate_id: Mapped[str] = mapped_column(
        ForeignKey("alpha_candidates.candidate_id"), nullable=False)
    method: Mapped[str] = mapped_column(String(60), default="")
    # walk_forward | purged_cv | event_study | cost_analysis | live_paper
    period: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    notes: Mapped[str] = mapped_column(Text, default="")
    run_id: Mapped[str] = mapped_column(String(40), default="")
    # link to model_runs when the experiment trained a model
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class StockRanking(Base):
    """Persisted cross-sectional ranking row (§19/§26).

    One row per (as_of_date, market, symbol, task, horizon). This is what
    makes "what did the engine rank 30/60/90 days ago" answerable.
    """

    __tablename__ = "stock_rankings"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "symbol", "task",
                         "horizon", name="uq_ranking_key"),
        Index("ix_ranking_mkt", "market", "as_of_date", "rank"),
    )

    ranking_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    security_id: Mapped[str | None] = mapped_column(
        ForeignKey("securities.security_id"))
    task: Mapped[str] = mapped_column(String(40), default="C_outperform")
    horizon: Mapped[str] = mapped_column(String(20), default="20d")
    rank: Mapped[int | None] = mapped_column(Integer)
    score: Mapped[float | None] = mapped_column(Float)
    expected_return: Mapped[float | None] = mapped_column(Float)
    p_outperform: Mapped[float | None] = mapped_column(Float)
    model_agreement: Mapped[float | None] = mapped_column(Float)
    regime: Mapped[str] = mapped_column(String(40), default="")
    model_version: Mapped[str] = mapped_column(String(120), default="")
    n_scored: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class RecommendationSnapshot(Base):
    """Daily product output — the full recommend_market() payload (§26).

    Append-only history enables recommendation-performance evaluation:
    join snapshot -> forward returns -> did the top picks beat benchmark?
    """

    __tablename__ = "recommendation_snapshots"
    __table_args__ = (
        Index("ix_recsnap", "as_of_date", "market", "task"),
    )

    snapshot_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    task: Mapped[str] = mapped_column(String(40), default="C_outperform")
    horizon: Mapped[str] = mapped_column(String(20), default="20d")
    top_n: Mapped[int] = mapped_column(Integer, default=20)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    # full recommend_market() output minus nothing — JSON is cheap
    model_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    validation_summary: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class EnsemblePrediction(Base):
    """Per-member + combined prediction per date/symbol (§11).

    Storing member-level scores is what makes learned stacking possible:
    weights are fit on OOS member predictions only — never on the same
    rows used to evaluate the ensemble.
    """

    __tablename__ = "ensemble_predictions"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "symbol", "task",
                         "horizon", "model_name",
                         name="uq_enspred_key"),
        Index("ix_enspred", "market", "as_of_date"),
    )

    pred_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    security_id: Mapped[str | None] = mapped_column(
        ForeignKey("securities.security_id"))
    task: Mapped[str] = mapped_column(String(40), default="")
    horizon: Mapped[str] = mapped_column(String(20), default="")
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    # "__ensemble__" row carries the combined score
    score: Mapped[float | None] = mapped_column(Float)
    proba: Mapped[float | None] = mapped_column(Float)
    rule: Mapped[str] = mapped_column(String(40), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class DirectionPrediction(Base):
    """Immutable unified decision snapshot — one row per
    (as_of_date, market, symbol, horizon).

    This is the §F accountability substrate: every UP/DOWN/NEUTRAL/
    ABSTAIN conclusion with its calibrated probabilities, expected
    returns, uncertainty, evidence and abstain reasons is frozen here
    so ``resolve_directions`` can later answer "what did we predict,
    why, and what happened". Rows are never updated — only appended.
    """

    __tablename__ = "direction_predictions"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "symbol", "horizon",
                         name="uq_dirpred_key"),
        Index("ix_dirpred", "market", "as_of_date", "direction"),
    )

    pred_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    security_id: Mapped[str | None] = mapped_column(
        ForeignKey("securities.security_id"))
    horizon: Mapped[str] = mapped_column(String(20), nullable=False)
    direction: Mapped[str] = mapped_column(String(10), nullable=False)
    # UP | DOWN | NEUTRAL | ABSTAIN
    direction_reason: Mapped[str] = mapped_column(String(300), default="")
    p_up: Mapped[float | None] = mapped_column(Float)
    p_down: Mapped[float | None] = mapped_column(Float)
    p_neutral: Mapped[float | None] = mapped_column(Float)
    p_outperform: Mapped[float | None] = mapped_column(Float)
    expected_return: Mapped[float | None] = mapped_column(Float)
    expected_excess_return: Mapped[float | None] = mapped_column(Float)
    uncertainty: Mapped[float | None] = mapped_column(Float)
    member_spread: Mapped[float | None] = mapped_column(Float)
    n_members: Mapped[int] = mapped_column(Integer, default=0)
    regime: Mapped[str] = mapped_column(String(40), default="")
    supporting_families: Mapped[list] = mapped_column(JSON, default=list)
    contradicting_families: Mapped[list] = mapped_column(JSON, default=list)
    abstain_reasons: Mapped[list] = mapped_column(JSON, default=list)
    evidence: Mapped[dict] = mapped_column(JSON, default=dict)
    meta_coef: Mapped[dict] = mapped_column(JSON, default=dict)
    model_versions: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class DirectionEval(Base):
    """Resolved accountability metrics for one decide run.

    One row per (as_of_date, market, horizon) resolution — directional
    accuracy, per-class precision, calibration gap, rank IC, top-K.
    """

    __tablename__ = "direction_evals"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "horizon",
                         name="uq_direval_key"),
    )

    eval_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    horizon: Mapped[str] = mapped_column(String(20), nullable=False)
    n_predictions: Mapped[int] = mapped_column(Integer, default=0)
    n_resolved: Mapped[int] = mapped_column(Integer, default=0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class PortfolioSimulation(Base):
    """Append-only portfolio construction snapshot (§20/§24).

    One row per (as_of_date, market, horizon, scheme) — the hypothetical
    portfolio built from that day's decide rankings, with weights,
    constraints applied, exposure/concentration metrics, and turnover
    vs the previous simulation. Never updated; enables
    recommendation-to-portfolio accountability.
    """

    __tablename__ = "portfolio_simulations"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "horizon", "scheme",
                         name="uq_portfolio_sim"),
        Index("ix_portfolio_sim", "market", "as_of_date"),
    )

    sim_id: Mapped[str] = mapped_column(String(40), primary_key=True, default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    horizon: Mapped[str] = mapped_column(String(20), default="20d")
    scheme: Mapped[str] = mapped_column(String(40), default="")
    top_n: Mapped[int] = mapped_column(Integer, default=0)
    symbols: Mapped[list] = mapped_column(JSON, default=list)
    weights: Mapped[dict] = mapped_column(JSON, default=dict)
    sector_exposure: Mapped[dict] = mapped_column(JSON, default=dict)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    turnover_vs_prev: Mapped[float | None] = mapped_column(Float)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class InvestmentVerdict(Base):
    """Collective investment verdict — one row per
    (as_of_date, market, symbol, horizon_label). Append-only: verdicts
    are research classifications, never trading instructions, and are
    frozen so later evidence cannot rewrite history.

    ``domain_assessments`` holds the per-domain findings
    (fundamental/valuation/technical/quantitative/events/ownership/
    risk) that produced the verdict; ``conflicts`` records detected
    cross-domain contradictions; ``missing_info`` lists absent
    evidence. Verdict ∈ STRONG_BUY_CANDIDATE | BUY_CANDIDATE |
    HOLD_WATCH | AVOID | HIGH_RISK | INSUFFICIENT_EVIDENCE |
    NO_RECOMMENDATION.
    """

    __tablename__ = "investment_verdicts"
    __table_args__ = (
        UniqueConstraint("as_of_date", "market", "symbol",
                         "horizon_label", name="uq_verdict_key"),
        Index("ix_verdict", "market", "as_of_date", "verdict"),
    )

    verdict_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                            default=_uuid)
    as_of_date: Mapped[date] = mapped_column(Date, nullable=False)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    security_id: Mapped[str | None] = mapped_column(
        ForeignKey("securities.security_id"))
    horizon_label: Mapped[str] = mapped_column(String(20), default="swing")
    decision_horizon: Mapped[str] = mapped_column(String(20),
                                                  default="20d")
    verdict: Mapped[str] = mapped_column(String(30), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    domain_assessments: Mapped[dict] = mapped_column(JSON, default=dict)
    conflicts: Mapped[list] = mapped_column(JSON, default=list)
    missing_info: Mapped[list] = mapped_column(JSON, default=list)
    reasons: Mapped[list] = mapped_column(JSON, default=list)
    invalidation: Mapped[dict] = mapped_column(JSON, default=dict)
    model_version: Mapped[str] = mapped_column(String(40),
                                                default="verdict_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class OwnershipSnapshot(Base):
    """Quarterly shareholding-pattern observation (PIT).

    One row per (market, symbol, pattern_date). Percentages are as
    REPORTED at pattern_date — never treat as today's live holdings.
    ``raw`` preserves the source payload for audit.
    """

    __tablename__ = "ownership_snapshots"
    __table_args__ = (
        UniqueConstraint("market", "symbol", "pattern_date",
                         name="uq_ownsnap_key"),
        Index("ix_ownsnap_sym", "market", "symbol", "pattern_date"),
    )

    snap_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                         default=_uuid)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    pattern_date: Mapped[date] = mapped_column(Date, nullable=False)
    promoter_pct: Mapped[float | None] = mapped_column(Float)
    promoter_pledged_pct: Mapped[float | None] = mapped_column(Float)
    fii_pct: Mapped[float | None] = mapped_column(Float)
    dii_pct: Mapped[float | None] = mapped_column(Float)
    public_pct: Mapped[float | None] = mapped_column(Float)
    others_pct: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(120), default="")
    retrieved_at: Mapped[datetime] = mapped_column(DateTime,
                                                   default=_utcnow)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)


class PledgeSnapshot(Base):
    """Promoter share-pledge disclosure for one company & reporting date.

    Source: NSE ``corporate-pledgedata`` (PIT/pledge monitor). ``as_of``
    is the shareholding-pattern date the pledge figure belongs to —
    REPORTED data, not intraday. ``pct_of_promoter`` is derived
    (pledged_shares / promoter_shares); ``pct_of_total`` comes straight
    from the disclosure.
    """

    __tablename__ = "pledge_snapshots"
    __table_args__ = (
        UniqueConstraint("market", "symbol", "as_of",
                         name="uq_pledge_key"),
        Index("ix_pledge_sym", "market", "symbol", "as_of"),
    )

    pledge_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                           default=_uuid)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    as_of: Mapped[date] = mapped_column(Date, nullable=False)
    pledged_shares: Mapped[float | None] = mapped_column(Float)
    collateral_shares: Mapped[float | None] = mapped_column(Float)
    pct_of_total: Mapped[float | None] = mapped_column(Float)
    pct_of_promoter: Mapped[float | None] = mapped_column(Float)  # derived
    promoter_shares: Mapped[float | None] = mapped_column(Float)
    broadcast_at: Mapped[datetime | None] = mapped_column(DateTime)
    source: Mapped[str] = mapped_column(String(120), default="")
    retrieved_at: Mapped[datetime] = mapped_column(DateTime,
                                                   default=_utcnow)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)


class EventTypeStats(Base):
    """Measured post-event abnormal-return stats per event type.

    Computed by ``apex.intelligence.event_stats`` from stored Events +
    price history: market-adjusted returns in the N trading days AFTER
    each event's ``published_at``. One row per
    (market, event_type, horizon_days, lookback_days); ``usable``
    requires ``n_events >= min_n`` AND post-window coverage for most
    events — thin samples are persisted but flagged unusable so
    downstream consumers abstain honestly.
    """

    __tablename__ = "event_type_stats"
    __table_args__ = (
        UniqueConstraint("market", "event_type", "horizon_days",
                         "lookback_days", name="uq_etstats_key"),
        Index("ix_etstats_type", "market", "event_type"),
    )

    stat_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                         default=_uuid)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    horizon_days: Mapped[int] = mapped_column(Integer, nullable=False)
    lookback_days: Mapped[int] = mapped_column(Integer, nullable=False)
    n_events: Mapped[int] = mapped_column(Integer, default=0)
    n_evaluated: Mapped[int] = mapped_column(Integer, default=0)
    n_obs: Mapped[int] = mapped_column(Integer, default=0)  # pooled AR obs
    mean_car_post: Mapped[float | None] = mapped_column(Float)
    car_std: Mapped[float | None] = mapped_column(Float)
    t_stat: Mapped[float | None] = mapped_column(Float)
    hit_rate: Mapped[float | None] = mapped_column(Float)  # CAR>0 share
    mean_mat_car_post: Mapped[float | None] = mapped_column(Float)  # high-mat only
    usable: Mapped[bool] = mapped_column(Boolean, default=False)
    min_n: Mapped[int] = mapped_column(Integer, default=15)
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    computed_at: Mapped[datetime] = mapped_column(DateTime,
                                                   default=_utcnow)


class IrSource(Base):
    """Registered company IR / newsroom / press page to crawl.

    ``kind``: ``rss`` (feed URL parsed by the RSS parser) or ``html``
    (press-listing page mined for article links). One row per
    (symbol, url); ``enabled=False`` pauses polling without deleting
    history.
    """

    __tablename__ = "ir_sources"
    __table_args__ = (
        UniqueConstraint("market", "symbol", "url", name="uq_ir_source"),
        Index("ix_ir_enabled", "enabled"),
    )

    source_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                           default=_uuid)
    market: Mapped[str] = mapped_column(String(10), nullable=False)
    symbol: Mapped[str] = mapped_column(String(40), nullable=False)
    name: Mapped[str] = mapped_column(String(200), default="")
    url: Mapped[str] = mapped_column(String(1000), nullable=False)
    kind: Mapped[str] = mapped_column(String(10), default="html")
    security_id: Mapped[str | None] = mapped_column(
        ForeignKey("securities.security_id"))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    last_polled_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_status: Mapped[str] = mapped_column(String(40), default="")
    last_error: Mapped[str] = mapped_column(String(300), default="")
    n_items_seen: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


# ---------------------------------------------------------------------------
# Intelligence orchestrator — investigations & task trail
# ---------------------------------------------------------------------------


class InvestigationStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"          # budget exhausted / stopped early


class InvestigationTaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Investigation(Base):
    """One orchestrated research objective with full task trail."""

    __tablename__ = "investigations"
    __table_args__ = (Index("ix_inv_status", "status", "created_at"),)

    inv_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                       default=_uuid)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    # company|market|event|anomaly|institutional|relationship|user
    query: Mapped[str] = mapped_column(Text, default="")
    entities: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[InvestigationStatus] = mapped_column(
        Enum(InvestigationStatus, native_enum=False),
        default=InvestigationStatus.PENDING)
    budget: Mapped[dict] = mapped_column(JSON, default=dict)
    plan: Mapped[list] = mapped_column(JSON, default=list)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    n_tasks: Mapped[int] = mapped_column(Integer, default=0)
    n_completed: Mapped[int] = mapped_column(Integer, default=0)
    elapsed_s: Mapped[float | None] = mapped_column(Float)
    model_version: Mapped[str] = mapped_column(String(40),
                                                default="orchestrator_v1")
    created_at: Mapped[datetime] = mapped_column(DateTime,
                                                 default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime)

    tasks: Mapped[list["InvestigationTask"]] = relationship(
        back_populates="investigation", cascade="all, delete-orphan",
        order_by="InvestigationTask.seq")


class InvestigationTask(Base):
    """One capability invocation inside an investigation."""

    __tablename__ = "investigation_tasks"
    __table_args__ = (Index("ix_invt_inv", "investigation_id", "seq"),)

    task_id: Mapped[str] = mapped_column(String(40), primary_key=True,
                                         default=_uuid)
    investigation_id: Mapped[str] = mapped_column(
        ForeignKey("investigations.inv_id"), nullable=False)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    capability_id: Mapped[str] = mapped_column(String(120),
                                               nullable=False)
    depends_on: Mapped[list] = mapped_column(JSON, default=list)
    inputs: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[InvestigationTaskStatus] = mapped_column(
        Enum(InvestigationTaskStatus, native_enum=False),
        default=InvestigationTaskStatus.PENDING)
    output: Mapped[dict] = mapped_column(JSON, default=dict)
    evidence: Mapped[list] = mapped_column(JSON, default=list)
    limitations: Mapped[list] = mapped_column(JSON, default=list)
    error: Mapped[str | None] = mapped_column(Text)
    elapsed_s: Mapped[float | None] = mapped_column(Float)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)

    investigation: Mapped[Investigation] = relationship(
        back_populates="tasks")
