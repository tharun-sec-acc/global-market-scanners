"""APEX data connectors — replaceable provider adapters.

Every connector is a small class with a uniform interface; the application
never calls provider APIs directly. Add a provider by subclassing
:class:`ProviderAdapter` and registering it.
"""

from apex.connectors.base import ProviderAdapter, ProviderResult

__all__ = ["ProviderAdapter", "ProviderResult"]
