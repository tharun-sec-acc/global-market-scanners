"""Provider adapter contract.

A provider adapter knows how to talk to ONE external source. It returns plain
dicts/dataclasses — never ORM objects — so connectors stay decoupled from the
schema and can be swapped or mocked in tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ProviderResult:
    """Uniform envelope for connector output."""

    ok: bool
    source: str
    data: Any = None
    error: str | None = None
    retrieved_at: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class ProviderAdapter(Protocol):
    """Structural interface every connector implements."""

    name: str

    def health(self) -> ProviderResult:
        """Cheap liveness/coverage probe."""
        ...


# Registry of instantiated adapters, populated by connector modules.
REGISTRY: dict[str, ProviderAdapter] = {}


def register(adapter: ProviderAdapter) -> ProviderAdapter:
    REGISTRY[adapter.name] = adapter
    return adapter
