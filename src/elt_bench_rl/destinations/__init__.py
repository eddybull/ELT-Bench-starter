"""Pluggable destination warehouse backends for ELT-Bench RLVR."""

from __future__ import annotations

from elt_bench_rl.config import DestinationConfig
from elt_bench_rl.destinations.base import (
    DestinationBackend,
    Stage1Report,
    Stage1TableResult,
)
from elt_bench_rl.destinations.databricks import DatabricksDestination
from elt_bench_rl.destinations.local import LocalDuckDBDestination
from elt_bench_rl.destinations.redshift import RedshiftDestination
from elt_bench_rl.destinations.snowflake import SnowflakeDestination

_BACKENDS: dict[str, type[DestinationBackend]] = {
    "local_duckdb": LocalDuckDBDestination,
    "snowflake": SnowflakeDestination,
    "databricks": DatabricksDestination,
    "redshift": RedshiftDestination,
}


def register_destination_backend(name: str, cls: type[DestinationBackend]) -> None:
    """Register an additional warehouse backend (e.g., BigQuery, ClickHouse)."""
    _BACKENDS[name.lower()] = cls


def unregister_destination_backend(name: str) -> None:
    """Remove a registered warehouse backend (primarily for test cleanup)."""
    _BACKENDS.pop(name.lower(), None)


def resolve_elt_bench_destination(backend: str) -> str:
    """Map a registered backend name to its official ELT-Bench task-bundle key."""
    key = backend.lower()
    cls = _BACKENDS.get(key)
    if cls is not None and cls.elt_bench_destination is not None:
        return cls.elt_bench_destination
    return key


def get_destination_backend(config: DestinationConfig) -> DestinationBackend:
    """Instantiate the configured destination backend."""
    key = config.backend.lower()
    if key not in _BACKENDS:
        raise ValueError(
            f"Unsupported destination backend {config.backend!r}; "
            f"registered backends: {sorted(_BACKENDS)}"
        )
    return _BACKENDS[key](config)


__all__ = [
    "DatabricksDestination",
    "DestinationBackend",
    "LocalDuckDBDestination",
    "RedshiftDestination",
    "SnowflakeDestination",
    "Stage1Report",
    "Stage1TableResult",
    "get_destination_backend",
    "register_destination_backend",
    "resolve_elt_bench_destination",
    "unregister_destination_backend",
]
