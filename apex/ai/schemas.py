"""Pydantic schemas for LLM structured output.

Every schema the Ollama worker asks the model to fill. Keep fields textual or
categorical — numeric claims must be verifiable against source text.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EventTypeLiteral = Literal[
    "order_win", "contract_award", "new_customer", "capacity_expansion",
    "new_facility", "product_launch", "regulatory_approval",
    "government_tender", "policy_change", "ma_activity", "fundraising",
    "debt_reduction", "promoter_buy", "promoter_sell", "insider_buy",
    "insider_sell", "share_pledge", "pledge_reduction", "mgmt_change",
    "auditor_resignation", "litigation", "regulatory_action",
    "earnings_surprise", "margin_expansion", "margin_contraction",
    "cashflow_deterioration", "commodity_move", "supply_chain",
    "sector_development", "geopolitical", "other", "not_financial",
]


class NewsClassification(BaseModel):
    """Routine per-article classification (small model)."""

    is_financial_news: bool = Field(
        description="Does this article concern a listed company, sector, "
        "market, or investable asset?"
    )
    event_type: EventTypeLiteral = "other"
    companies_mentioned: list[str] = Field(
        default_factory=list,
        description="Company names or tickers explicitly named in the text.",
    )
    sector: str | None = Field(
        default=None, description="Sector if identifiable, else null."
    )
    country: Literal["IN", "US", "GLOBAL", "OTHER"] = "OTHER"
    materiality: float = Field(
        ge=0.0, le=1.0,
        description="0=trivial, 1=market-moving. Be conservative.",
    )
    sentiment: float = Field(
        ge=-1.0, le=1.0,
        description="Directional implication for mentioned companies: "
        "-1 very negative, 0 neutral, +1 very positive.",
    )
    summary: str = Field(
        default="", description="One sentence, <=200 chars, factual only."
    )
    key_facts: list[str] = Field(
        default_factory=list,
        description="Verbatim short quotes carrying the key facts. Do not "
        "paraphrase numbers.",
    )


class EventExtraction(BaseModel):
    """Deep extraction for triggered events (large model, rare)."""

    event_type: EventTypeLiteral
    headline: str = Field(max_length=300)
    summary: str = Field(max_length=2000)
    companies: list[str] = Field(default_factory=list)
    countries: list[Literal["IN", "US", "GLOBAL"]] = Field(default_factory=list)
    sectors: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    materiality: float = Field(ge=0.0, le=1.0)
    sentiment: float = Field(ge=-1.0, le=1.0)
    direction: Literal["positive", "negative", "neutral", "mixed"] = "neutral"
    facts: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    needs_verification: bool = True


class FilingSummary(BaseModel):
    """10-K/10-Q/8-K section summary."""

    form_type: str
    period: str | None = None
    key_developments: list[str] = Field(default_factory=list)
    risk_factors_mentioned: list[str] = Field(default_factory=list)
    material_events: list[str] = Field(default_factory=list)
    sentiment: float = Field(ge=-1.0, le=1.0, default=0.0)


class DecisionNarrative(BaseModel):
    """LLM narrative for ONE direction decision (§8 explanation engine).

    The model may ONLY restate numbers present in the prompt's evidence
    block — it must not invent probabilities, returns, or catalysts.
    """

    summary: str = Field(
        max_length=600,
        description="2-3 sentence plain-language read of the decision. "
                    "Restate only figures given in the evidence.",
    )
    supporting_evidence: list[str] = Field(
        default_factory=list,
        description="Bullets naming WHICH verified inputs support the "
                    "direction (e.g. 'P(outperform)=0.71 above 0.62 gate').",
    )
    contradicting_evidence: list[str] = Field(
        default_factory=list,
        description="Verified inputs pulling the other way, if any.",
    )
    main_catalysts: list[str] = Field(
        default_factory=list,
        description="Only catalysts explicitly present in the evidence "
                    "(news/regime/members). Empty list if none given.",
    )
    main_risks: list[str] = Field(
        default_factory=list,
        description="Risks derivable from the evidence: uncertainty band, "
                    "member disagreement, abstain reasons, regime.",
    )
    invalidation_conditions: list[str] = Field(
        default_factory=list,
        description="What would flip the call, expressed via the given "
                    "thresholds (e.g. 'P(out) falls below 0.62').",
    )


SCHEMAS = {
    "news_classification": NewsClassification,
    "event_extraction": EventExtraction,
    "filing_summary": FilingSummary,
    "decision_narrative": DecisionNarrative,
}
