"""Plugin & capability contracts — blueprint §24.

Every pluggable unit (source connector, model, feature family, worker,
strategy, market adapter, agent) declares a ``PluginManifest`` and
registers in the ``CapabilityRegistry``. New plugins must not require
changes to unrelated core modules — this contract is how the platform
stays extensible.

A manifest is *declarative metadata*; it never executes. Health checks
are named callables resolved lazily by the registry, so importing the
registry never imports heavy connector deps.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Callable


class PluginType(str, enum.Enum):
    SOURCE = "source"                # data connector / feed
    MODEL = "model"                  # predictive model (zoo member etc.)
    FEATURE_FAMILY = "feature_family"
    WORKER = "worker"                # scheduled job
    STRATEGY = "strategy"
    MARKET_ADAPTER = "market_adapter"
    AGENT = "agent"
    EVENT_TYPE = "event_type"
    RISK_METHOD = "risk_method"


@dataclass(frozen=True)
class PluginManifest:
    """What a plugin is, what it needs, what it may do.

    ``health_check`` is a dotted path ("module:function") resolved at
    call time — keeps registration import-light.
    """
    plugin_id: str
    plugin_type: PluginType
    name: str
    version: str = "0.1.0"
    description: str = ""
    market_coverage: tuple[str, ...] = ()
    asset_coverage: tuple[str, ...] = ("equity",)
    access_method: str = ""           # api|feed|scrape|file|library
    auth_required: bool = False
    license_notes: str = ""           # terms/licensing summary
    rate_limit_notes: str = ""
    refresh_schedule: str = ""        # human-readable cadence
    input_schema: str = ""
    output_schema: str = ""
    dependencies: tuple[str, ...] = ()
    resource_requirements: str = "cpu"
    config_schema: dict[str, Any] = field(default_factory=dict)
    health_check: str = ""            # dotted path, optional
    test_suite: str = ""
    status: str = "experimental"      # experimental|validated|deprecated
    evidence: str = ""                # link/note proving it works


class CapabilityRegistry:
    """Central catalog of plugin manifests.

    Registration is explicit (no auto-discovery magic) so the catalog
    itself is auditable — `/api/intelligence/source-health` and the
    evidence pack read from it.
    """

    def __init__(self) -> None:
        self._m: dict[str, PluginManifest] = {}

    def register(self, m: PluginManifest) -> PluginManifest:
        if m.plugin_id in self._m:
            raise ValueError(f"duplicate plugin_id {m.plugin_id!r}")
        self._m[m.plugin_id] = m
        return m

    def get(self, plugin_id: str) -> PluginManifest | None:
        return self._m.get(plugin_id)

    def list(self, plugin_type: PluginType | None = None
             ) -> list[PluginManifest]:
        out = list(self._m.values())
        if plugin_type is not None:
            out = [m for m in out if m.plugin_type == plugin_type]
        return sorted(out, key=lambda m: (m.plugin_type.value,
                                          m.plugin_id))

    def as_dict(self) -> list[dict[str, Any]]:
        return [{
            "plugin_id": m.plugin_id, "plugin_type": m.plugin_type.value,
            "name": m.name, "version": m.version,
            "market_coverage": list(m.market_coverage),
            "access_method": m.access_method,
            "auth_required": m.auth_required,
            "license_notes": m.license_notes,
            "refresh_schedule": m.refresh_schedule,
            "status": m.status, "evidence": m.evidence,
        } for m in self.list()]

    def health(self, plugin_id: str) -> dict[str, Any]:
        """Run a manifest's declared health check, if any."""
        m = self._m.get(plugin_id)
        if m is None:
            return {"plugin_id": plugin_id, "ok": False,
                    "error": "unknown plugin"}
        if not m.health_check:
            return {"plugin_id": plugin_id, "ok": None,
                    "note": "no health_check declared"}
        try:
            mod_name, fn_name = m.health_check.rsplit(".", 1)
            import importlib
            fn: Callable = getattr(importlib.import_module(mod_name),
                                   fn_name)
            res = fn()
            return {"plugin_id": plugin_id, "ok": bool(
                getattr(res, "ok", res)),
                "detail": getattr(res, "error", None)}
        except Exception as exc:  # noqa: BLE001
            return {"plugin_id": plugin_id, "ok": False,
                    "error": str(exc)[:200]}


# Module-level default registry; populated by apex/core/plugins.py
REGISTRY = CapabilityRegistry()


def register(m: PluginManifest) -> PluginManifest:
    return REGISTRY.register(m)


__all__ = ["PluginType", "PluginManifest", "CapabilityRegistry",
           "REGISTRY", "register"]
