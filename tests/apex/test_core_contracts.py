"""Plugin contracts + market adapters (blueprint §24 / Part B.4)."""
from __future__ import annotations

import os
from datetime import datetime, time
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
os.environ.setdefault("APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("APEX_DATA_DIR", str(_TMP / "data"))

from apex.core import markets as mkt  # noqa: E402
from apex.core.contracts import (PluginManifest, PluginType,  # noqa: E402
                                 CapabilityRegistry)


def test_market_adapter_session_labels():
    in_mkt = mkt.get("IN")
    assert in_mkt is not None
    # 08:00 IST -> premarket; 10:00 IST -> open; 16:00 IST -> post_open
    assert in_mkt.session_label(datetime(2026, 1, 5, 8, 0)) == "premarket"
    assert in_mkt.session_label(datetime(2026, 1, 5, 10, 0)) == "open"
    assert in_mkt.session_label(datetime(2026, 1, 5, 16, 0)) == "post_open"
    us = mkt.get("US")
    assert us.open_time == time(9, 30)


def test_registry_register_list_health():
    reg = CapabilityRegistry()
    m = PluginManifest(plugin_id="t.src", plugin_type=PluginType.SOURCE,
                       name="test", health_check="")
    reg.register(m)
    assert reg.get("t.src") is m
    assert len(reg.list(PluginType.SOURCE)) == 1
    assert reg.list(PluginType.MODEL) == []
    h = reg.health("t.src")
    assert h["ok"] is None and "no health_check" in h["note"]
    assert reg.health("nope")["ok"] is False


def test_seeded_registry_covers_platform():
    import apex.core.plugins  # noqa: F401 — seeds REGISTRY
    from apex.core.contracts import REGISTRY, PluginType
    types = {m.plugin_type for m in REGISTRY.list()}
    assert PluginType.SOURCE in types
    assert PluginType.MODEL in types
    assert PluginType.MARKET_ADAPTER in types
    assert len(REGISTRY.list()) >= 30
    # every manifest must carry license/status metadata
    for m in REGISTRY.list():
        assert m.status in ("experimental", "validated", "deprecated")
