"""Host-side Airbyte control-plane provenance verifier for anti-reward-hacking.

Verifies directly against the Airbyte server (using host-only credentials,
never trusting agent-writable ``terraform.tfstate``) that expected raw tables
in a rollout's ``(database, physical_schema)`` were actually loaded by a
succeeded Airbyte sync job.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import requests

from elt_bench_rl.destinations.base import Stage1Report, Stage1TableResult

logger = logging.getLogger(__name__)

_MAX_API_PAGES = 20
_TRANSIENT_HTTP_STATUSES = frozenset({429, 502, 503, 504})
_GET_MAX_ATTEMPTS = 3
_GET_BACKOFF_SEC = 2.0


@dataclass(frozen=True)
class AirbyteProvenanceReport:
    """Host-verified Airbyte sync provenance for one rollout namespace."""

    checked: bool
    ok: bool
    verified_tables: frozenset[str]
    stream_rows_synced: dict[str, int | None]
    verified_by_stream_stats: frozenset[str] = frozenset()
    matched_destination_ids: tuple[str, ...] = ()
    matched_connection_ids: tuple[str, ...] = ()
    succeeded_job_ids: tuple[int, ...] = ()
    error: str | None = None


def _build_auth_headers(cred_path: Path) -> tuple[dict[str, str], str | None]:
    raw = json.loads(cred_path.read_text(encoding="utf-8"))
    user = str(raw.get("username") or "").strip()
    pwd = str(raw.get("password") or "").strip()
    if not user or not pwd:
        raise ValueError(f"Airbyte credentials missing username/password in {cred_path}")
    workspace_id = str(raw.get("workspace_id") or "").strip() or None
    token = base64.b64encode(f"{user}:{pwd}".encode()).decode("ascii")
    headers = {
        "Authorization": f"Basic {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    return headers, workspace_id


def _internal_api_v1_url(public_v1_url: str) -> str:
    stripped = public_v1_url.rstrip("/")
    if stripped.endswith("/api/public/v1"):
        return stripped[: -len("/api/public/v1")] + "/api/v1"
    parsed = urlsplit(stripped)
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}/api/v1"
    return stripped


def _get_with_retry(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str] | None,
    timeout_sec: float,
) -> requests.Response:
    """GET with bounded retries for transient Airbyte ingress 502/503/504 hiccups."""
    last_exc: Exception | None = None
    for attempt in range(1, _GET_MAX_ATTEMPTS + 1):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=timeout_sec)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_exc = exc
            if attempt >= _GET_MAX_ATTEMPTS:
                raise
            time.sleep(_GET_BACKOFF_SEC * attempt)
            continue
        if resp.status_code in _TRANSIENT_HTTP_STATUSES and attempt < _GET_MAX_ATTEMPTS:
            time.sleep(_GET_BACKOFF_SEC * attempt)
            continue
        resp.raise_for_status()
        return resp
    assert last_exc is not None
    raise last_exc


def _paginated_get(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str],
    timeout_sec: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    base_parts = urlsplit(url)
    raw_limit = params.get("limit")
    page_limit = int(raw_limit) if raw_limit and raw_limit.isdigit() else None
    next_url: str | None = url
    next_params: dict[str, str] | None = dict(params)
    for _ in range(_MAX_API_PAGES):
        if not next_url:
            break
        resp = _get_with_retry(
            next_url,
            headers=headers,
            params=next_params,
            timeout_sec=timeout_sec,
        )
        payload = resp.json()
        page_items = payload.get("data", []) if isinstance(payload, dict) else []
        valid_items = (
            [x for x in page_items if isinstance(x, dict)]
            if isinstance(page_items, list)
            else []
        )
        items.extend(valid_items)
        # Airbyte 1.5.1 emits a non-null `next` link even on partial/final pages.
        if not valid_items or (page_limit is not None and len(valid_items) < page_limit):
            break
        raw_next = payload.get("next") if isinstance(payload, dict) else None
        if not raw_next:
            break
        # Airbyte 1.5.1 builds `next` with its internal server port (e.g. localhost:8001);
        # rewrite scheme/netloc back to the caller's reachable Airbyte base URL.
        next_parts = urlsplit(str(raw_next).strip())
        if base_parts.scheme and base_parts.netloc:
            next_url = urlunsplit(
                (base_parts.scheme, base_parts.netloc, next_parts.path, next_parts.query, "")
            )
        else:
            next_url = str(raw_next).strip()
        # `next` URL already includes query parameters
        next_params = None
    return items


def _connection_matches_schema(
    conn: dict[str, Any],
    *,
    dest_schema: str,
    physical_schema: str,
) -> bool:
    target = physical_schema.strip().lower()
    ns_def = str(conn.get("namespaceDefinition") or "destination").strip().lower()
    if ns_def in ("", "destination"):
        return dest_schema.strip().lower() == target
    if ns_def == "custom_format":
        ns_fmt = str(conn.get("namespaceFormat") or "").strip().lower()
        return ns_fmt == target
    # `source` namespace uses upstream source schema (e.g. "public"), not rollout schema.
    return False


def _configured_stream_tables(conn: dict[str, Any]) -> list[str]:
    prefix = str(conn.get("prefix") or "")
    configs = conn.get("configurations") or {}
    streams = configs.get("streams") or []
    tables: list[str] = []
    if isinstance(streams, list):
        for stream in streams:
            if isinstance(stream, dict) and stream.get("name"):
                tables.append(f"{prefix}{stream['name']}".lower())
    return tables


def _fetch_job_stream_stats(
    internal_v1_base: str,
    job_id: int,
    *,
    headers: dict[str, str],
    prefix: str,
    timeout_sec: float,
) -> dict[str, int] | None:
    """Best-effort query to Airbyte `/api/v1/jobs/get` for per-stream committed counts."""
    try:
        resp = requests.post(
            f"{internal_v1_base}/jobs/get",
            headers=headers,
            json={"id": job_id},
            timeout=timeout_sec,
        )
        if not resp.ok:
            return None
        payload = resp.json()
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None

    attempts = payload.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        return None

    stream_counts: dict[str, int] = {}
    for entry in attempts:
        if not isinstance(entry, dict):
            continue
        raw_attempt = entry.get("attempt")
        attempt: dict[str, Any] = raw_attempt if isinstance(raw_attempt, dict) else entry
        status = str(attempt.get("status") or "").lower()
        if status and status != "succeeded":
            continue
        stream_stats = attempt.get("streamStats")
        if not isinstance(stream_stats, list):
            continue
        for stat_entry in stream_stats:
            if not isinstance(stat_entry, dict):
                continue
            name = stat_entry.get("streamName")
            stats = stat_entry.get("stats")
            if not name or not isinstance(stats, dict):
                continue
            raw_count = stats.get("recordsCommitted")
            if raw_count is None:
                raw_count = stats.get("recordsEmitted")
            if raw_count is None:
                continue
            table_key = f"{prefix}{name}".lower()
            count_val = int(raw_count)
            prev = stream_counts.get(table_key)
            stream_counts[table_key] = count_val if prev is None else max(prev, count_val)

    return stream_counts or None


def verify_airbyte_provenance(
    *,
    airbyte_host_url: str,
    airbyte_credential_path: Path,
    database: str,
    physical_schema: str,
    timeout_sec: float = 15.0,
) -> AirbyteProvenanceReport:
    """Query Airbyte's control-plane API to verify succeeded syncs for ``physical_schema``.

    Fails closed (``ok=False``, empty ``verified_tables``) on missing credentials,
    auth errors, or unreachable Airbyte API.
    """
    if not airbyte_credential_path.is_file():
        return AirbyteProvenanceReport(
            checked=True,
            ok=False,
            verified_tables=frozenset(),
            stream_rows_synced={},
            error=f"Airbyte credential file not found: {airbyte_credential_path}",
        )

    try:
        headers, workspace_id = _build_auth_headers(airbyte_credential_path)
    except Exception as exc:
        return AirbyteProvenanceReport(
            checked=True,
            ok=False,
            verified_tables=frozenset(),
            stream_rows_synced={},
            error=str(exc),
        )

    public_base = airbyte_host_url.rstrip("/")
    internal_base = _internal_api_v1_url(public_base)
    ws_params: dict[str, str] = {"limit": "100"}
    if workspace_id:
        ws_params["workspaceIds"] = workspace_id

    try:
        destinations = _paginated_get(
            f"{public_base}/destinations",
            headers=headers,
            params=ws_params,
            timeout_sec=timeout_sec,
        )
        connections = _paginated_get(
            f"{public_base}/connections",
            headers=headers,
            params=ws_params,
            timeout_sec=timeout_sec,
        )
    except Exception as exc:
        logger.warning("Airbyte control-plane provenance query failed: %s", exc)
        return AirbyteProvenanceReport(
            checked=True,
            ok=False,
            verified_tables=frozenset(),
            stream_rows_synced={},
            error=f"Airbyte API unreachable or rejected request: {exc}",
        )

    target_db = database.strip().lower()
    # Map destinationId -> configured schema for destinations targeting this database
    matching_dest_schemas: dict[str, str] = {}
    for dest in destinations:
        dest_id = str(dest.get("destinationId") or "").strip()
        cfg = dest.get("configuration")
        if not dest_id or not isinstance(cfg, dict):
            continue
        dest_db = str(cfg.get("database") or cfg.get("catalog") or "").strip().lower()
        if target_db and dest_db != target_db:
            continue
        dest_schema = str(cfg.get("schema") or "").strip()
        matching_dest_schemas[dest_id] = dest_schema

    matched_conns: list[dict[str, Any]] = []
    for conn in connections:
        dest_id = str(conn.get("destinationId") or "").strip()
        if dest_id not in matching_dest_schemas:
            continue
        if _connection_matches_schema(
            conn,
            dest_schema=matching_dest_schemas[dest_id],
            physical_schema=physical_schema,
        ):
            matched_conns.append(conn)

    verified_tables: set[str] = set()
    verified_by_stats: set[str] = set()
    stream_rows_synced: dict[str, int | None] = {}
    succeeded_job_ids: list[int] = []
    matched_dest_ids: set[str] = set()
    matched_conn_ids: list[str] = []

    try:
        for conn in matched_conns:
            cid = str(conn.get("connectionId") or "").strip()
            if not cid:
                continue
            matched_conn_ids.append(cid)
            matched_dest_ids.add(str(conn.get("destinationId") or "").strip())
            prefix = str(conn.get("prefix") or "")
            configured_tables = _configured_stream_tables(conn)

            jobs = _paginated_get(
                f"{public_base}/jobs",
                headers=headers,
                params={
                    "connectionId": cid,
                    "jobType": "sync",
                    "status": "succeeded",
                    "limit": "20",
                },
                timeout_sec=timeout_sec,
            )

            for job in jobs:
                status = str(job.get("status") or "").lower()
                jtype = str(job.get("jobType") or "sync").lower()
                if status != "succeeded" or jtype != "sync":
                    continue
                raw_jid = job.get("jobId")
                job_id: int | None = int(raw_jid) if raw_jid is not None else None
                if job_id is not None and job_id not in succeeded_job_ids:
                    succeeded_job_ids.append(job_id)

                # Prefer per-stream committed row stats from Airbyte internal API
                stats_map = (
                    _fetch_job_stream_stats(
                        internal_base,
                        job_id,
                        headers=headers,
                        prefix=prefix,
                        timeout_sec=timeout_sec,
                    )
                    if job_id is not None
                    else None
                )
                if stats_map:
                    for tbl, count in stats_map.items():
                        verified_tables.add(tbl)
                        verified_by_stats.add(tbl)
                        prev = stream_rows_synced.get(tbl)
                        stream_rows_synced[tbl] = count if prev is None else max(prev, count)
                    continue

                # Fallback to public v1 connection stream list + job rowsSynced
                raw_rows = job.get("rowsSynced")
                job_rows: int | None = int(raw_rows) if raw_rows is not None else None
                for tbl in configured_tables:
                    verified_tables.add(tbl)
                    prev = stream_rows_synced.get(tbl)
                    if job_rows is None:
                        stream_rows_synced.setdefault(tbl, None)
                    else:
                        stream_rows_synced[tbl] = job_rows if prev is None else max(prev, job_rows)
    except Exception as exc:
        logger.warning("Airbyte job provenance query failed: %s", exc)
        return AirbyteProvenanceReport(
            checked=True,
            ok=False,
            verified_tables=frozenset(),
            stream_rows_synced={},
            matched_destination_ids=tuple(sorted(matched_dest_ids)),
            matched_connection_ids=tuple(matched_conn_ids),
            error=f"Airbyte jobs API query failed: {exc}",
        )

    return AirbyteProvenanceReport(
        checked=True,
        ok=True,
        verified_tables=frozenset(verified_tables),
        stream_rows_synced=stream_rows_synced,
        verified_by_stream_stats=frozenset(verified_by_stats),
        matched_destination_ids=tuple(sorted(matched_dest_ids)),
        matched_connection_ids=tuple(matched_conn_ids),
        succeeded_job_ids=tuple(succeeded_job_ids),
    )


def apply_airbyte_provenance(
    stage1: Stage1Report,
    provenance: AirbyteProvenanceReport,
    *,
    require_provenance: bool,
) -> Stage1Report:
    """Reconcile warehouse Stage-1 results against Airbyte control-plane provenance."""
    if not provenance.checked or not require_provenance:
        return stage1

    updated_tables: dict[str, Stage1TableResult] = {}
    for table, res in stage1.tables.items():
        key = table.lower()
        in_verified = provenance.ok and key in provenance.verified_tables
        synced_rows = provenance.stream_rows_synced.get(key)
        rows_sufficient = (
            synced_rows is None
            or synced_rows >= res.reference_rows
        )
        control_plane_ok = in_verified and rows_sufficient
        combined_prov = res.has_airbyte_provenance and control_plane_ok

        if res.passed and not control_plane_ok:
            if not provenance.ok:
                reason = provenance.error or "Airbyte control-plane provenance check failed"
            elif not in_verified:
                reason = (
                    f"Table {table!r} has no succeeded Airbyte sync job targeting this rollout schema"
                )
            else:
                reason = (
                    f"Airbyte synced only {synced_rows} rows for {table!r}, "
                    f"below expected {res.reference_rows} rows"
                )
            updated_tables[table] = replace(
                res,
                status="missing_provenance",
                has_airbyte_provenance=False,
                error=reason,
            )
        else:
            updated_tables[table] = replace(res, has_airbyte_provenance=combined_prov)

    total = len(updated_tables)
    passed = sum(1 for r in updated_tables.values() if r.passed)
    frac = (passed / total) if total > 0 else 1.0
    return Stage1Report(
        tables=updated_tables,
        passed_tables=passed,
        total_tables=total,
        el_table_frac=frac,
        el_pass=(passed == total and total > 0),
    )
