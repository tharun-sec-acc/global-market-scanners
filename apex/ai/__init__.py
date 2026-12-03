"""Local AI layer — Ollama client, model registry, structured output.

Design rules from the spec:
- All inference is local (Ollama). No paid API.
- Structured outputs are validated with Pydantic — the model proposes, the
  schema disposes. Invalid JSON is retried once, then the item falls back to
  the deterministic classifier.
- The LLM never invents numbers: extraction schemas only carry text fields
  plus categorical labels; every financial figure must also exist in the
  source text (checked by ``ai.schemas`` validators where possible).
- Small model for routine classification; large model only for triggered
  deep-dives.
"""
