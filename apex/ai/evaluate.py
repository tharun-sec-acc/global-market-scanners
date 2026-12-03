"""Model evaluation harness — benchmark Ollama models on frozen labeled data.

Usage: ``python -m apex eval-models [--models a,b] [--limit N] [--dataset PATH]``

For each candidate model and each dataset example we measure:
- schema validity (did output parse + validate?)
- per-field accuracy vs gold labels
- latency (s) and tokens/sec
- failure mode (unparseable / validation error / timeout)

Results are written to ``data/model_benchmarks.jsonl`` (append) and printed.
A model is NOT considered suitable for a task until it has benchmark rows —
see ``apex/ai/router.py``. The dataset is frozen: do not edit examples to
make a model look better; add new examples instead.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from apex.ai.ollama import CLIENT
from apex.ai.router import MODEL_REGISTRY
from apex.config import SETTINGS

DATASET = Path(__file__).resolve().parent.parent / "eval" / "news_classification.jsonl"
OUT_PATH = SETTINGS.data_dir / "model_benchmarks.jsonl"

EVENT_TYPES = ["corporate_filing", "regulatory", "enforcement",
               "macro", "other"]


class NewsClass(BaseModel):
    event_type: Literal["corporate_filing", "regulatory", "enforcement",
                        "macro", "other"] = Field(
        description="one of: " + ", ".join(EVENT_TYPES))
    relevant: bool = Field(description="does this plausibly move markets?")
    confidence: float = Field(ge=0.0, le=1.0)


PROMPT = """Classify this financial-news item for a market-intelligence pipeline.

Rules:
- event_type: corporate_filing (company SEC filing), regulatory (rulemaking,
  guidance, proposals, market infrastructure), enforcement (fraud charges,
  penalties, judgments), macro (central bank, rates, economic data, research),
  or other (interviews, ceremonies, admin announcements, promotions).
- relevant: true only if the item could plausibly affect security prices or
  market structure. Interviews, exam handbooks, seminar announcements,
  committee meetings and staff promotions are NOT relevant.
- confidence: your honest confidence 0-1.

Publisher: {publisher}
Headline: {text}

Return ONLY JSON."""


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def evaluate_model(model: str, examples: list[dict], *,
                   limit: int | None = None) -> dict[str, Any]:
    rows = examples[:limit] if limit else examples
    results = []
    t_all = time.time()
    for ex in rows:
        prompt = PROMPT.format(publisher=ex["publisher"], text=ex["text"])
        parsed, meta = CLIENT.generate(model, prompt, schema=NewsClass,
                                       num_predict=200, temperature=0.0)
        rec = {
            "id": ex["id"], "model": model,
            "ok": bool(meta.get("ok")),
            "latency_s": meta.get("elapsed_s"),
            "tokens_per_s": (
                round(meta["eval_count"] / meta["eval_duration_s"], 1)
                if meta.get("eval_count") and meta.get("eval_duration_s")
                else None
            ),
            "pred": parsed.model_dump() if parsed else None,
            "gold": ex["gold"],
            "error": meta.get("error") or meta.get("last_error"),
        }
        if parsed:
            rec["event_type_correct"] = parsed.event_type == ex["gold"]["event_type"]
            rec["relevant_correct"] = parsed.relevant == ex["gold"]["relevant"]
        results.append(rec)
    n = len(results)
    ok = [r for r in results if r["ok"]]
    et_acc = (sum(1 for r in ok if r.get("event_type_correct")) / len(ok)
              if ok else None)
    rel_acc = (sum(1 for r in ok if r.get("relevant_correct")) / len(ok)
               if ok else None)
    summary = {
        "model": model,
        "n": n,
        "schema_valid_rate": round(len(ok) / n, 3) if n else None,
        "event_type_accuracy": round(et_acc, 3) if et_acc is not None else None,
        "relevance_accuracy": round(rel_acc, 3) if rel_acc is not None else None,
        "mean_latency_s": round(sum(r["latency_s"] or 0 for r in results) / n, 2) if n else None,
        "mean_tok_s": round(
            sum(r["tokens_per_s"] or 0 for r in results if r["tokens_per_s"]) /
            max(1, sum(1 for r in results if r["tokens_per_s"])), 1
        ) if any(r["tokens_per_s"] for r in results) else None,
        "wall_s": round(time.time() - t_all, 1),
        "dataset": str(DATASET.name),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return {"summary": summary, "rows": results}


def run(models: list[str] | None = None, limit: int | None = None,
        dataset: Path = DATASET) -> list[dict[str, Any]]:
    examples = load_dataset(dataset)
    models = models or [SETTINGS.ollama_model_small, SETTINGS.ollama_model_large]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    for m in models:
        if m not in CLIENT.models():
            print(f"[skip] {m} not installed")
            continue
        print(f"[eval] {m} on {len(examples[:limit] if limit else examples)} items…")
        res = evaluate_model(m, examples, limit=limit)
        summaries.append(res["summary"])
        with OUT_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res["summary"]) + "\n")
            for r in res["rows"]:
                f.write(json.dumps({"detail": r}) + "\n")
        s = res["summary"]
        print(f"      valid={s['schema_valid_rate']} "
              f"etype={s['event_type_accuracy']} rel={s['relevance_accuracy']} "
              f"lat={s['mean_latency_s']}s tok/s={s['mean_tok_s']}")
    return summaries


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dataset", default=str(DATASET))
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()] or None
    run(models=models, limit=args.limit or None, dataset=Path(args.dataset))


if __name__ == "__main__":
    main()
