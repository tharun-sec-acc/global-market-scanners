"""Model routing — task -> model selection without hardcoding.

Two layers:

1. ``MODEL_REGISTRY`` — candidate models with metadata (size class, intended
   tasks, measured benchmark results once ``evaluate.py`` has run).
2. ``route(task)`` — resolves the configured model for a task, preferring
   benchmark-verified entries and falling back to env-configured defaults.

Rules (spec Part 2):
- No model is the permanent answer; routing is data-driven.
- Deterministic code owns all financial calculations — the LLM only
  classifies/extracts/summarizes text.
- Every AI result should record model + prompt version (callers pass them).
"""
from __future__ import annotations

import os
from typing import Any

from apex.config import SETTINGS

# Candidate pool. ``bench`` is filled by apex.ai.evaluate runs; None = untested.
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "qwen2.5:1.5b-instruct": {
        "family": "qwen2.5", "size_class": "small", "params_b": 1.5,
        "quant": "default", "license": "Apache-2.0",
        "context": 32768, "tasks": ["classify", "extract", "sentiment"],
        "notes": "fast on CPU (~12 tok/s measured); bench: 8-item news "
                 "classify -> 100% schema-valid, 75% event-type acc, "
                 "100% relevance acc, ~6s/item",
        "bench": {"news_classification": "etype_acc=0.75 rel_acc=1.0 "
                  "schema=1.0 tok_s=12.0 n=8"},
    },
    "qwen2.5:3b-instruct": {
        "family": "qwen2.5", "size_class": "small", "params_b": 3.0,
        "quant": "default", "license": "Apache-2.0",
        "context": 32768, "tasks": ["classify", "extract", "sentiment"],
        "notes": "env default for APEX_LLM_SMALL",
        "bench": None,
    },
    "qwen2.5:7b-instruct": {
        "family": "qwen2.5", "size_class": "medium", "params_b": 7.0,
        "quant": "default", "license": "Apache-2.0",
        "context": 32768,
        "tasks": ["classify", "extract", "sentiment", "synthesize"],
        "notes": "env default for APEX_LLM_LARGE",
        "bench": None,
    },
    "ornith-1.5:9b": {
        "family": "ornith", "size_class": "medium", "params_b": 9.0,
        "quant": "default", "license": "check-model-card",
        "context": 32768,
        "tasks": ["deep_extract", "synthesize", "contradiction"],
        "notes": "user-installed; ~2 tok/s on this CPU — deep pass only. "
                 "bench: 3-item classify -> 100% schema-valid, 66.7% "
                 "etype/rel acc, ~45s/item — NOT better than small model "
                 "on routine classification; reserve for deep_extract",
        "bench": {"news_classification": "etype_acc=0.667 rel_acc=0.667 "
                  "schema=1.0 tok_s=2.1 n=3"},
    },
    "nomic-embed-text": {
        "family": "nomic", "size_class": "embed", "params_b": 0.14,
        "quant": "default", "license": "Apache-2.0",
        "context": 8192, "tasks": ["embed"],
        "notes": "embeddings for RAG retrieval; not yet pulled",
        "bench": None,
    },
}

# task -> ordered model preference. Env overrides always win.
TASK_ROUTES: dict[str, str] = {
    "classify": "APEX_LLM_SMALL",
    "extract": "APEX_LLM_SMALL",
    "sentiment": "APEX_LLM_SMALL",
    "deep_extract": "APEX_LLM_LARGE",
    "synthesize": "APEX_LLM_LARGE",
    "contradiction": "APEX_LLM_LARGE",
    "embed": "APEX_EMBED_MODEL",
}

_TASK_ENV_DEFAULT = {
    "classify": SETTINGS.ollama_model_small,
    "extract": SETTINGS.ollama_model_small,
    "sentiment": SETTINGS.ollama_model_small,
    "deep_extract": SETTINGS.ollama_model_large,
    "synthesize": SETTINGS.ollama_model_large,
    "contradiction": SETTINGS.ollama_model_large,
    "embed": SETTINGS.ollama_embed_model,
}


def route(task: str) -> str:
    """Return the Ollama model name for a task.

    Resolution order: explicit env var for the task's route slot ->
    registry entry marked ``bench.best_for_task`` (future) -> size-class
    default. Unknown tasks fall back to the small model.
    """
    env_key = TASK_ROUTES.get(task)
    if env_key:
        val = os.environ.get(env_key)
        if val:
            return val
    return _TASK_ENV_DEFAULT.get(task, SETTINGS.ollama_model_small)


def registry_for_task(task: str) -> list[dict[str, Any]]:
    """Candidate models capable of ``task``, registry order preserved."""
    return [m for m in MODEL_REGISTRY.values() if task in m["tasks"]]


def record_bench(model: str, bench: dict[str, Any]) -> None:
    """Attach benchmark results to a registry entry (in-memory; persist via
    ModelRegistry table when results are promoted)."""
    if model in MODEL_REGISTRY:
        MODEL_REGISTRY[model]["bench"] = bench
