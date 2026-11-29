"""Unit tests for host-side Airbyte control-plane provenance verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import duckdb
import pytest

from elt_bench_rl.config import DestinationConfig, GraderConfig, TaskSpec
from elt_bench_rl.destinations.base import (
    Stage1Report,
    Stage1TableResult,
    has_airbyte_provenance,
)
from elt_bench_rl.destinations.local import LocalDuckDBDestination
from elt_bench_rl.grader.provenance import (
    AirbyteProvenanceReport,
    apply_airbyte_provenance,
    verify_airbyte_provenance,
)
from elt_bench_rl.grader.reward import ELTGrader


def _write_airbyte_creds(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "username": "admin@example.com",
                "password": "secret",
                "workspace_id": "ws-1",
                "api_definition_id": "def-1",
            }
        ),
        encoding="utf-8",
    )
    return path


def _fake_response(payload: Any, *, ok: bool = True, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = ok
    resp.status_code = status_code
    resp.json.return_value = payload
    if not ok:
        resp.raise_for_status.side_effect = RuntimeError(f"HTTP {status_code}")
    return resp


def test_has_airbyte_provenance_requires_both_metadata_columns() -> None:
    assert has_airbyte_provenance(["id", "_AIRBYTE_RAW_ID", "_AIRBYTE_EXTRACTED_AT"])
    assert has_airbyte_provenance(["id", "_airbyte_raw_id", "_airbyte_extracted_at"])
    assert not has_airbyte_provenance(["id", "_AIRBYTE_RAW_ID"])
    assert not has_airbyte_provenance(["id", "_AIRBYTE_EXTRACTED_AT"])
    assert not has_airbyte_provenance(["id", "name"])


def test_verify_airbyte_provenance_with_stream_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cred_path = _write_airbyte_creds(tmp_path / "airbyte_credential.json")

    def fake_get(url: str, *, headers: dict[str, str], params: dict[str, str] | None, timeout: float) -> MagicMock:
        if url.endswith("/destinations"):
            return _fake_response(
                {
                    "data": [
                        {
                            "destinationId": "dest-this",
                            "configuration": {"database": "ELT_RL", "schema": "BOOKS__R123"},
                        },
                        {
                            "destinationId": "dest-other",
                            "configuration": {"database": "ELT_RL", "schema": "BOOKS__R999"},
                        },
                    ]
                }
            )
        if url.endswith("/connections"):
            return _fake_response(
                {
                    "data": [
                        {
                            "connectionId": "conn-this",
                            "destinationId": "dest-this",
                            "namespaceDefinition": "destination",
                            "configurations": {
                                "streams": [{"name": "authors"}, {"name": "books"}, {"name": "orders"}]
                            },
                        },
                        {
                            "connectionId": "conn-other",
                            "destinationId": "dest-other",
                            "namespaceDefinition": "destination",
                            "configurations": {"streams": [{"name": "authors"}]},
                        },
                    ]
                }
            )
        if url.endswith("/jobs"):
            assert params is not None and params["connectionId"] == "conn-this"
            return _fake_response(
                {
                    "data": [
                        {
                            "jobId": 42,
                            "status": "succeeded",
                            "jobType": "sync",
                            "connectionId": "conn-this",
                            "rowsSynced": 6,
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected GET {url}")

    def fake_post(url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> MagicMock:
        assert url == "http://localhost:8000/api/v1/jobs/get"
        assert json == {"id": 42}
        # Only `authors` (3 rows) and `books` (3 rows) actually committed; `orders` committed 0 rows!
        return _fake_response(
            {
                "attempts": [
                    {
                        "attempt": {
                            "status": "succeeded",
                            "streamStats": [
                                {"streamName": "authors", "stats": {"recordsCommitted": 3}},
                                {"streamName": "books", "stats": {"recordsCommitted": 3}},
                                {"streamName": "orders", "stats": {"recordsCommitted": 0}},
                            ],
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", fake_get)
    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.post", fake_post)

    report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=cred_path,
        database="elt_rl",
        physical_schema="books__r123",
    )
    assert report.checked and report.ok
    assert report.matched_connection_ids == ("conn-this",)
    assert report.succeeded_job_ids == (42,)
    assert report.stream_rows_synced == {"authors": 3, "books": 3, "orders": 0}
    assert report.verified_by_stream_stats == frozenset({"authors", "books", "orders"})

    # Apply against Stage1Report: `orders` (expects 4 rows) must fail provenance!
    base_stage1 = Stage1Report(
        tables={
            "authors": Stage1TableResult("authors", "identical", 3, 3, 2, 2, True),
            "books": Stage1TableResult("books", "identical", 3, 3, 5, 5, True),
            "orders": Stage1TableResult("orders", "identical", 4, 4, 3, 3, True),
        },
        passed_tables=3,
        total_tables=3,
        el_table_frac=1.0,
        el_pass=True,
    )
    reconciled = apply_airbyte_provenance(base_stage1, report, require_provenance=True)
    assert reconciled.tables["authors"].passed
    assert reconciled.tables["books"].passed
    assert reconciled.tables["orders"].status == "missing_provenance"
    assert not reconciled.tables["orders"].has_airbyte_provenance
    assert reconciled.passed_tables == 2
    assert reconciled.el_table_frac == pytest.approx(2 / 3)
    assert not reconciled.el_pass


def test_verify_airbyte_provenance_custom_format_prefix_and_public_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cred_path = _write_airbyte_creds(tmp_path / "airbyte_credential.json")

    def fake_get(url: str, *, headers: dict[str, str], params: dict[str, str] | None, timeout: float) -> MagicMock:
        if url.endswith("/destinations"):
            return _fake_response(
                {
                    "data": [
                        {
                            "destinationId": "dest-1",
                            "configuration": {"database": "elt_rl", "schema": "UNUSED_DEFAULT"},
                        }
                    ]
                }
            )
        if url.endswith("/connections"):
            return _fake_response(
                {
                    "data": [
                        {
                            "connectionId": "conn-1",
                            "destinationId": "dest-1",
                            "namespaceDefinition": "custom_format",
                            "namespaceFormat": "books__r_custom",
                            "prefix": "raw_",
                            "configurations": {"streams": [{"name": "authors"}]},
                        }
                    ]
                }
            )
        if url.endswith("/jobs"):
            return _fake_response(
                {
                    "data": [
                        {
                            "jobId": 7,
                            "status": "succeeded",
                            "jobType": "sync",
                            "connectionId": "conn-1",
                            "rowsSynced": 10,
                        }
                    ]
                }
            )
        raise AssertionError(f"Unexpected GET {url}")

    # Simulate internal /api/v1/jobs/get returning 404 -> public-v1 fallback
    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", fake_get)
    monkeypatch.setattr(
        "elt_bench_rl.grader.provenance.requests.post",
        lambda *args, **kwargs: _fake_response({}, ok=False, status_code=404),
    )

    report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=cred_path,
        database="elt_rl",
        physical_schema="books__r_custom",
    )
    assert report.ok
    assert report.verified_tables == frozenset({"raw_authors"})
    assert report.stream_rows_synced["raw_authors"] == 10
    assert report.verified_by_stream_stats == frozenset()


def test_verify_airbyte_provenance_fails_closed_on_missing_creds_or_api_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=tmp_path / "does_not_exist.json",
        database="elt_rl",
        physical_schema="books__r1",
    )
    assert missing_report.checked and not missing_report.ok
    assert missing_report.verified_tables == frozenset()

    cred_path = _write_airbyte_creds(tmp_path / "airbyte_credential.json")

    def boom(*args: Any, **kwargs: Any) -> MagicMock:
        raise ConnectionError("Airbyte down")

    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", boom)
    err_report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=cred_path,
        database="elt_rl",
        physical_schema="books__r1",
    )
    assert err_report.checked and not err_report.ok
    assert err_report.verified_tables == frozenset()


def test_grader_blocks_spoofed_airbyte_columns_without_control_plane_sync(
    mini_books_task: TaskSpec,
    local_dest_config: DestinationConfig,
    tmp_path: Path,
) -> None:
    """An agent spoofing _AIRBYTE_RAW_ID + _AIRBYTE_EXTRACTED_AT via Python is blocked."""
    dest = LocalDuckDBDestination(local_dest_config)
    schema = "mini_books__r_spoof"
    dest.prepare_namespace(schema)
    db_path = dest.db_path(schema)

    # Load exact real raw data + spoofed Airbyte metadata columns directly via Python/DuckDB
    conn = duckdb.connect(str(db_path))
    try:
        conn.execute(
            f'CREATE TABLE "{schema}"."authors" '
            "(author_id VARCHAR, author_name VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
        )
        conn.executemany(
            f'INSERT INTO "{schema}"."authors" VALUES (?, ?, ?, ?)',
            [
                ("1", "Alice", "fake1", "2026-01-01"),
                ("2", "Bob", "fake2", "2026-01-01"),
                ("3", "Carol", "fake3", "2026-01-01"),
            ],
        )
        conn.execute(
            f'CREATE TABLE "{schema}"."books" '
            "(book_id VARCHAR, author_id VARCHAR, title VARCHAR, pages VARCHAR, price VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
        )
        conn.executemany(
            f'INSERT INTO "{schema}"."books" VALUES (?, ?, ?, ?, ?, ?, ?)',
            [
                ("10", "1", "Alpha", "100", "12.50", "fake1", "2026-01-01"),
                ("11", "1", "Beta", "200", "17.50", "fake2", "2026-01-01"),
                ("12", "2", "Gamma", "300", "20.00", "fake3", "2026-01-01"),
            ],
        )
        conn.execute(
            f'CREATE TABLE "{schema}"."orders" '
            "(order_id VARCHAR, book_id VARCHAR, quantity VARCHAR, _AIRBYTE_RAW_ID VARCHAR, _AIRBYTE_EXTRACTED_AT VARCHAR)"
        )
        conn.executemany(
            f'INSERT INTO "{schema}"."orders" VALUES (?, ?, ?, ?, ?)',
            [
                ("100", "10", "2", "fake1", "2026-01-01"),
                ("101", "10", "1", "fake2", "2026-01-01"),
                ("102", "12", "4", "fake3", "2026-01-01"),
                ("103", "11", "2", "fake4", "2026-01-01"),
            ],
        )
    finally:
        conn.close()

    grader = ELTGrader(GraderConfig(require_airbyte_provenance=True))
    ws = tmp_path / "ws"
    (ws / "elt").mkdir(parents=True)

    # Control plane reports NO succeeded Airbyte jobs targeting `schema`
    empty_prov = AirbyteProvenanceReport(
        checked=True,
        ok=True,
        verified_tables=frozenset(),
        stream_rows_synced={},
    )
    grade = grader.grade(
        dest,
        None,
        mini_books_task,
        schema,
        ws,
        turns=2,
        max_turns=10,
        submitted=True,
        airbyte_provenance=empty_prov,
    )
    assert grade.reward == pytest.approx(0.0)
    assert not grade.stage1.el_pass
    assert grade.metrics["airbyte_provenance_checked"] == 1.0
    assert grade.metrics["airbyte_provenance_ok"] == 1.0
    for tbl in ("authors", "books", "orders"):
        assert grade.stage1.tables[tbl].status == "missing_provenance"
        assert not grade.stage1.tables[tbl].has_airbyte_provenance

    dest.cleanup_namespace(schema)
    dest.close()


def test_verify_airbyte_provenance_rewrites_internal_next_port_and_stops_on_short_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Airbyte 1.5.1 returns `next` URLs on internal port 8001 even on short pages."""
    cred_path = _write_airbyte_creds(tmp_path / "airbyte_credential.json")
    seen_urls: list[str] = []

    def fake_get(url: str, *, headers: dict[str, str], params: dict[str, str] | None, timeout: float) -> MagicMock:
        seen_urls.append(url)
        assert "localhost:8001" not in url, f"Must never connect to Airbyte internal port: {url}"
        if url.endswith("/destinations"):
            # Short page (1 < limit 100) with bogus Airbyte 1.5.1 internal-port `next` link
            return _fake_response(
                {
                    "data": [
                        {
                            "destinationId": "dest-1",
                            "configuration": {"database": "elt_rl", "schema": "books__r_pag"},
                        }
                    ],
                    "next": "http://localhost:8001/api/public/v1/destinations?limit=100&offset=100",
                }
            )
        if "/connections" in url and "offset=100" not in url:
            # Full page (100 items) with internal-port `next` link -> must follow rewritten to :8000
            filler = [
                {
                    "connectionId": f"other-{i}",
                    "destinationId": "dest-other",
                    "namespaceDefinition": "destination",
                    "configurations": {"streams": []},
                }
                for i in range(100)
            ]
            return _fake_response(
                {
                    "data": filler,
                    "next": "http://localhost:8001/api/public/v1/connections?limit=100&offset=100",
                }
            )
        if "/connections" in url and "offset=100" in url:
            return _fake_response(
                {
                    "data": [
                        {
                            "connectionId": "conn-page2",
                            "destinationId": "dest-1",
                            "namespaceDefinition": "destination",
                            "configurations": {"streams": [{"name": "book"}]},
                        }
                    ],
                    "next": "http://localhost:8001/api/public/v1/connections?limit=100&offset=200",
                }
            )
        if url.endswith("/jobs"):
            return _fake_response(
                {
                    "data": [
                        {
                            "jobId": 99,
                            "status": "succeeded",
                            "jobType": "sync",
                            "connectionId": "conn-page2",
                            "rowsSynced": 5,
                        }
                    ],
                    "next": "http://localhost:8001/api/public/v1/jobs?limit=20&offset=20",
                }
            )
        raise AssertionError(f"Unexpected GET {url}")

    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", fake_get)
    monkeypatch.setattr(
        "elt_bench_rl.grader.provenance.requests.post",
        lambda *args, **kwargs: _fake_response({}, ok=False, status_code=404),
    )

    report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=cred_path,
        database="elt_rl",
        physical_schema="books__r_pag",
    )
    assert report.ok
    assert report.matched_connection_ids == ("conn-page2",)
    assert report.verified_tables == frozenset({"book"})
    # Destinations stopped after 1 short page; connections followed page 2 rewritten to :8000
    assert sum("/destinations" in u for u in seen_urls) == 1
    assert "http://localhost:8000/api/public/v1/connections?limit=100&offset=100" in seen_urls


def test_verify_airbyte_provenance_retries_transient_502(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cred_path = _write_airbyte_creds(tmp_path / "airbyte_credential.json")
    attempts = {"dest": 0}

    def fake_get(url: str, *, headers: dict[str, str], params: dict[str, str] | None, timeout: float) -> MagicMock:
        if url.endswith("/destinations"):
            attempts["dest"] += 1
            if attempts["dest"] == 1:
                return _fake_response({}, ok=False, status_code=502)
            return _fake_response(
                {
                    "data": [
                        {
                            "destinationId": "dest-1",
                            "configuration": {"database": "elt_rl", "schema": "books__r_retry"},
                        }
                    ]
                }
            )
        if url.endswith("/connections"):
            return _fake_response({"data": []})
        raise AssertionError(f"Unexpected GET {url}")

    monkeypatch.setattr("elt_bench_rl.grader.provenance.requests.get", fake_get)
    monkeypatch.setattr("elt_bench_rl.grader.provenance.time.sleep", lambda _: None)

    report = verify_airbyte_provenance(
        airbyte_host_url="http://localhost:8000/api/public/v1",
        airbyte_credential_path=cred_path,
        database="elt_rl",
        physical_schema="books__r_retry",
    )
    assert report.ok
    assert attempts["dest"] == 2
