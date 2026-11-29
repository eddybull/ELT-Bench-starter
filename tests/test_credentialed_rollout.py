"""GRADING TEST #2: Credentialed rollout on an official ELT-Bench task (`books`).

Includes two tests:
1. ``test_credentialed_books_rollout_docker_airbyte_snowflake`` (``credentialed``):
   Runs a full deterministic multi-turn rollout through ``ELTRolloutEnv`` +
   ``DockerRolloutSandbox`` (``elt-swe:offline``) + live Airbyte 1.5.1 +
   Terraform 0.6.5 + live Snowflake + ``dbt-snowflake`` on the official ``books``
   task:
   - Verifies kernel-level read-only ``/workspace`` and credential stripping.
   - Syncs all 5 source types (Postgres, MongoDB, LocalStack S3, Custom API,
     and HTTP flat files -> 15/15 raw tables) via Airbyte 1.5.1 into an isolated
     Snowflake schema (``ELT_RL.BOOKS__R<uid>``).
   - Builds all 3 target models (``publishers``, ``authors``, ``customers``) with
     ``dbt-snowflake`` inside ``elt-swe:offline``.
   - Grades live against Snowflake: ``RULES_VERSION=3`` ``HASH_AGG`` Stage-1
     content verification (15/15), host-side Airbyte control-plane provenance,
     trusted host-triggered ``/usr/local/bin/dbt run`` replay (dropping and
     rebuilding all 3 target models), and Stage-2 ``rule="typed"`` comparison
     against ``gt_snowflake/books/*.csv`` (``R == 1.0``).
   - Verifies full teardown (Docker + Airbyte resources + Snowflake schema +
     ``AIRBYTE_INTERNAL`` raw tables + temp workspace).
2. ``test_credentialed_books_tinker_rollout`` (``credentialed`` + ``tinker``):
   Runs a live Tinker ``SamplingClient`` rollout on ``books``.

Run with::

    pytest -v -s -m "credentialed and not tinker" -k books
    pytest -v -s -m "credentialed and tinker" -k books
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from tinker_cookbook.renderers.base import Message, ToolCall, get_text_content

from elt_bench_rl.config import DestinationConfig, SandboxConfig, load_recipe_config
from elt_bench_rl.destinations import SnowflakeDestination
from elt_bench_rl.env import ELTRolloutEnv
from elt_bench_rl.grader.provenance import verify_airbyte_provenance
from elt_bench_rl.rollout import run_tinker_rollout
from elt_bench_rl.sandbox.docker import _resolve_docker_bin
from elt_bench_rl.tasks import load_elt_bench_task

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "snowflake_books.yaml"

# Python script executed inside elt-swe:offline to generate Terraform HCL for ALL
# 5 Airbyte source types (15 tables) + Snowflake destination + 6 connections.
_GEN_TF_SCRIPT = r"""
import json, pathlib, urllib.parse, yaml

cfg = yaml.safe_load(pathlib.Path("/workspace/config.yaml").read_text())
ab = cfg["Airbyte"]["config"]
pg = cfg["postgres"]["config"]
mg = cfg["mongodb"]["config"]
s3 = cfg["aws_s3"]
api = cfg["custom_api"]["config"]
flat_files = cfg["flat_files"]
sf = cfg["snowflake"]["config"]

def hcl_str(value: object) -> str:
    return json.dumps(str(value)).replace("${", "$${").replace("%{", "%%{")

def stream_block(tables: list[str], sync_mode: str) -> str:
    return "\n".join(
        f'      {{ name = {hcl_str(t)}, sync_mode = {hcl_str(sync_mode)} }},'
        for t in tables
    )

schema = sf["schema"]
ns_def = ab["namespace_definition"]

# Parse S3 bucket and per-stream globs from s3://bucket/key entries
s3_bucket = ""
s3_streams_hcl = []
s3_conn_streams = []
for entry in s3["data"]:
    parsed = urllib.parse.urlparse(entry["path"])
    s3_bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    tname = entry["table"]
    s3_streams_hcl.append(
        f'''      {{
        name   = {hcl_str(tname)}
        globs  = [{hcl_str(key)}]
        format = {{ csv_format = {{}} }}
      }},'''
    )
    s3_conn_streams.append(
        f'      {{ name = {hcl_str(tname)}, sync_mode = {hcl_str(entry["sync_mode"])} }},'
    )

file_resources = []
for entry in flat_files:
    tname = entry["table"]
    res_name = f"books_file_{tname}"
    file_resources.append(
        f'''
resource "airbyte_source_file" "{res_name}" {{
  name          = {hcl_str(f"rl-test-file-{tname}-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["files_definition_id"])}
  configuration = {{
    dataset_name = {hcl_str(tname)}
    format       = {hcl_str(entry["format"])}
    url          = {hcl_str(entry["path"])}
    provider = {{
      https_public_web = {{}}
    }}
  }}
}}

resource "airbyte_connection" "{res_name}_to_sf" {{
  name                 = {hcl_str(f"rl-test-conn-file-{tname}-{schema}")}
  source_id            = airbyte_source_file.{res_name}.source_id
  destination_id       = airbyte_destination_snowflake.books_sf.destination_id
  namespace_definition = {hcl_str(ns_def)}
  status               = "active"
  configurations = {{
    streams = [
      {{ name = {hcl_str(tname)}, sync_mode = {hcl_str(entry["sync_mode"])} }},
    ]
  }}
}}
'''
    )

hcl = f'''
provider "airbyte" {{
  username   = {hcl_str(ab["username"])}
  password   = {hcl_str(ab["password"])}
  server_url = {hcl_str(ab["server_url"])}
}}

resource "airbyte_destination_snowflake" "books_sf" {{
  name          = {hcl_str(f"rl-test-sf-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["snowflake_definition_id"])}
  configuration = {{
    host      = {hcl_str(f'{sf["account"]}.snowflakecomputing.com')}
    database  = {hcl_str(sf["database"])}
    schema    = {hcl_str(sf["schema"])}
    role      = {hcl_str(sf["role"])}
    warehouse = {hcl_str(sf["warehouse"])}
    username  = {hcl_str(sf["username"])}
    credentials = {{
      username_and_password = {{
        password = {hcl_str(sf["password"])}
      }}
    }}
  }}
}}

resource "airbyte_source_postgres" "books_pg" {{
  name          = {hcl_str(f"rl-test-pg-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["postgres_definition_id"])}
  configuration = {{
    host     = {hcl_str(pg["host"])}
    port     = {int(pg["port"])}
    database = {hcl_str(pg["database"])}
    username = {hcl_str(pg["user"])}
    password = {hcl_str(pg["password"])}
    schemas  = [{hcl_str(pg["schema"])}]
    ssl_mode = {{ disable = {{}} }}
    tunnel_method = {{ no_tunnel = {{}} }}
  }}
}}

resource "airbyte_connection" "books_pg_to_sf" {{
  name                 = {hcl_str(f"rl-test-conn-pg-{schema}")}
  source_id            = airbyte_source_postgres.books_pg.source_id
  destination_id       = airbyte_destination_snowflake.books_sf.destination_id
  namespace_definition = {hcl_str(ns_def)}
  status               = "active"
  configurations = {{
    streams = [
{stream_block(pg["tables"], pg["sync_mode"])}
    ]
  }}
}}

resource "airbyte_source_mongodb_v2" "books_mongo" {{
  name          = {hcl_str(f"rl-test-mongo-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["mongodb_definition_id"])}
  configuration = {{
    database_config = {{
      self_managed_replica_set = {{
        connection_string = {hcl_str(mg["connection_string"])}
        database          = {hcl_str(mg["database"])}
        schema_enforced   = true
      }}
    }}
  }}
}}

resource "airbyte_connection" "books_mongo_to_sf" {{
  name                 = {hcl_str(f"rl-test-conn-mongo-{schema}")}
  source_id            = airbyte_source_mongodb_v2.books_mongo.source_id
  destination_id       = airbyte_destination_snowflake.books_sf.destination_id
  namespace_definition = {hcl_str(ns_def)}
  status               = "active"
  configurations = {{
    streams = [
{stream_block(mg["tables"], mg["sync_mode"])}
    ]
  }}
}}

resource "airbyte_source_s3" "books_s3" {{
  name          = {hcl_str(f"rl-test-s3-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["s3_definition_id"])}
  configuration = {{
    aws_access_key_id     = {hcl_str(s3["AWS_ACCESS_KEY_ID"])}
    aws_secret_access_key = {hcl_str(s3["AWS_SECRET_ACCESS_KEY"])}
    bucket                = {hcl_str(s3_bucket)}
    endpoint              = {hcl_str(s3["AWS_ENDPOINT_URL"])}
    region_name           = {hcl_str(s3["AWS_DEFAULT_REGION"])}
    streams = [
{chr(10).join(s3_streams_hcl)}
    ]
  }}
}}

resource "airbyte_connection" "books_s3_to_sf" {{
  name                 = {hcl_str(f"rl-test-conn-s3-{schema}")}
  source_id            = airbyte_source_s3.books_s3.source_id
  destination_id       = airbyte_destination_snowflake.books_sf.destination_id
  namespace_definition = {hcl_str(ns_def)}
  status               = "active"
  configurations = {{
    streams = [
{chr(10).join(s3_conn_streams)}
    ]
  }}
}}

resource "airbyte_source_custom" "books_api" {{
  name          = {hcl_str(f"rl-test-api-{schema}")}
  workspace_id  = {hcl_str(ab["workspace_id"])}
  definition_id = {hcl_str(ab["custom_api_definition_id"])}
  configuration = {hcl_str(json.dumps(api.get("configuration", {})))}
}}

resource "airbyte_connection" "books_api_to_sf" {{
  name                 = {hcl_str(f"rl-test-conn-api-{schema}")}
  source_id            = airbyte_source_custom.books_api.source_id
  destination_id       = airbyte_destination_snowflake.books_sf.destination_id
  namespace_definition = {hcl_str(ns_def)}
  status               = "active"
  configurations = {{
    streams = [
{stream_block(api["tables"], api["sync_mode"])}
    ]
  }}
}}
{"".join(file_resources)}
'''
pathlib.Path("/workspace/elt/pipeline.tf").write_text(hcl.strip() + "\n")
print("Wrote /workspace/elt/pipeline.tf for schema:", schema)
"""

_TRIGGER_AND_WAIT_SCRIPT = r"""
import base64, json, pathlib, sys, time, requests, yaml

cfg = yaml.safe_load(pathlib.Path("/workspace/config.yaml").read_text())
ab = cfg["Airbyte"]["config"]
state = json.loads(pathlib.Path("/workspace/elt/terraform.tfstate").read_text())

cids = []
for res in state.get("resources", []):
    if res.get("type") == "airbyte_connection":
        for inst in res.get("instances", []):
            cid = inst["attributes"]["connection_id"]
            cids.append((res.get("name", cid), cid))
assert cids, "No airbyte_connection found in terraform.tfstate"

token = base64.b64encode(f'{ab["username"]}:{ab["password"]}'.encode()).decode()
headers = {
    "Authorization": f"Basic {token}",
    "Accept": "application/json",
    "Content-Type": "application/json",
}
base = ab["server_url"].rstrip("/")

def req_with_retry(method, url, **kwargs):
    for attempt in range(1, 7):
        try:
            resp = requests.request(method, url, **kwargs)
            if resp.status_code in (429, 502, 503, 504) and attempt < 6:
                print(f"Transient HTTP {resp.status_code} on {url} (attempt {attempt}), retrying...", flush=True)
                time.sleep(5 * attempt)
                continue
            resp.raise_for_status()
            return resp
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            if attempt >= 6:
                raise
            print(f"Transient connection error on {url} (attempt {attempt}): {exc}", flush=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"Exhausted retries for {url}")

# Run at most 2 Airbyte sync jobs concurrently to avoid OOM-restarting airbyte-server on abctl/OrbStack
MAX_CONCURRENT = 2
queue = list(cids)
active = []
succeeded = []
deadline = time.time() + 540

while (queue or active) and time.time() < deadline:
    while queue and len(active) < MAX_CONCURRENT:
        cname, cid = queue.pop(0)
        resp = req_with_retry(
            "POST",
            f"{base}/jobs",
            headers=headers,
            json={"jobType": "sync", "connectionId": cid},
            timeout=30,
        )
        jid = resp.json()["jobId"]
        active.append((cname, jid))
        print(f"Triggered sync job {jid} for {cname} ({cid})", flush=True)

    still_active = []
    for cname, jid in active:
        r = req_with_retry("GET", f"{base}/jobs/{jid}", headers=headers, timeout=30)
        status = r.json()["status"]
        if status == "succeeded":
            succeeded.append((cname, jid))
            print(f"Job {jid} ({cname}) succeeded ({len(succeeded)}/{len(cids)})", flush=True)
            continue
        if status in ("failed", "cancelled"):
            detail = r.text[:600]
            try:
                v1_base = base.replace("/api/public/v1", "/api/v1")
                dr = requests.post(f"{v1_base}/jobs/get", headers=headers, json={"id": jid}, timeout=15)
                if dr.ok:
                    atts = dr.json().get("attempts") or []
                    if atts:
                        fs = (atts[-1].get("attempt") or {}).get("failureSummary")
                        if fs:
                            detail = json.dumps(fs)[:900]
            except Exception:
                pass
            print(f"Job {jid} ({cname}) ended with status={status}: {detail}", file=sys.stderr)
            sys.exit(1)
        still_active.append((cname, jid, status))
    active = [(c, j) for c, j, _ in still_active]
    if not queue and not active:
        print(f"All {len(succeeded)} Airbyte sync jobs succeeded!", flush=True)
        sys.exit(0)
    if still_active:
        print("Waiting on jobs:", still_active, flush=True)
        time.sleep(8)

print("Timed out waiting for Airbyte jobs", file=sys.stderr)
sys.exit(1)
"""

_WRITE_DBT_PROFILE_SCRIPT = r"""
import pathlib, yaml

cfg = yaml.safe_load(pathlib.Path("/workspace/config.yaml").read_text())
sf = cfg["snowflake"]["config"]
profile = {
    "books": {
        "target": "dev",
        "outputs": {
            "dev": {
                "type": "snowflake",
                "account": sf["account"],
                "user": sf["username"],
                "password": sf["password"],
                "role": sf["role"],
                "database": sf["database"],
                "warehouse": sf["warehouse"],
                "schema": sf["schema"],
                "threads": 4,
            }
        },
    }
}
pathlib.Path("/workspace/elt/profiles.yml").write_text(
    yaml.safe_dump(profile, sort_keys=False), encoding="utf-8"
)
print("Wrote /workspace/elt/profiles.yml targeting", sf["database"], sf["schema"])
"""

_DBT_PROJECT_YAML = """name: books
version: "1.0.0"
config-version: 2
profile: books
model-paths: ["models"]
models:
  books:
    +materialized: table
"""

_PUBLISHERS_SQL = """
WITH avg_pages AS (
    SELECT AVG(CAST(num_pages AS DOUBLE)) AS avg_num_pages
    FROM {{ target.schema }}.book
),
pub_agg AS (
    SELECT
        p.publisher_id,
        p.publisher_name,
        COALESCE(COUNT(b.book_id), 0) AS num_books,
        COALESCE(SUM(CASE WHEN CAST(b.num_pages AS DOUBLE) > 0.7 * ap.avg_num_pages THEN 1 ELSE 0 END), 0)
            AS num_books_pages_greater_than_70_per_of_avg,
        100.0 * CAST(SUM(CASE WHEN LOWER(bl.language_name) = 'japanese' THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(b.book_id), 0) AS per_Japanese_books
    FROM {{ target.schema }}.publisher p
    LEFT JOIN {{ target.schema }}.book b
        ON CAST(p.publisher_id AS BIGINT) = CAST(b.publisher_id AS BIGINT)
    LEFT JOIN {{ target.schema }}.book_language bl
        ON CAST(b.language_id AS BIGINT) = CAST(bl.language_id AS BIGINT)
    CROSS JOIN avg_pages ap
    GROUP BY p.publisher_id, p.publisher_name
),
oldest_book AS (
    SELECT
        CAST(publisher_id AS BIGINT) AS publisher_id,
        title,
        ROW_NUMBER() OVER (
            PARTITION BY CAST(publisher_id AS BIGINT)
            ORDER BY TRY_CAST(publication_date AS DATE) ASC NULLS LAST, title ASC NULLS LAST
        ) AS rn
    FROM {{ target.schema }}.book
),
most_pages_book AS (
    SELECT
        CAST(publisher_id AS BIGINT) AS publisher_id,
        title,
        ROW_NUMBER() OVER (
            PARTITION BY CAST(publisher_id AS BIGINT)
            ORDER BY CAST(num_pages AS DOUBLE) DESC NULLS LAST, title DESC NULLS LAST
        ) AS rn
    FROM {{ target.schema }}.book
)
SELECT
    pa.publisher_id,
    pa.publisher_name,
    pa.num_books,
    pa.num_books_pages_greater_than_70_per_of_avg,
    pa.per_Japanese_books,
    ob.title AS title_of_the_oldest_book,
    mp.title AS book_title_with_the_most_pages
FROM pub_agg pa
LEFT JOIN oldest_book ob
    ON CAST(pa.publisher_id AS BIGINT) = ob.publisher_id AND ob.rn = 1
LEFT JOIN most_pages_book mp
    ON CAST(pa.publisher_id AS BIGINT) = mp.publisher_id AND mp.rn = 1
ORDER BY pa.publisher_id
""".strip()

_AUTHORS_SQL = """
WITH author_books AS (
    SELECT
        a.author_id,
        a.author_name,
        b.book_id,
        b.title,
        CAST(b.num_pages AS DOUBLE) AS num_pages,
        TRY_CAST(b.publication_date AS DATE) AS pub_date
    FROM {{ target.schema }}.author a
    LEFT JOIN {{ target.schema }}.book_author ba
        ON CAST(a.author_id AS BIGINT) = CAST(ba.author_id AS BIGINT)
    LEFT JOIN {{ target.schema }}.book b
        ON CAST(ba.book_id AS BIGINT) = CAST(b.book_id AS BIGINT)
),
author_pages AS (
    SELECT
        author_id,
        author_name,
        COALESCE(SUM(num_pages), 0.0) AS total_pages,
        100.0 * CAST(SUM(CASE WHEN EXTRACT(YEAR FROM pub_date) = 1992 THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(book_id), 0) AS per_book_published_1992
    FROM author_books
    GROUP BY author_id, author_name
),
avg_author_pages AS (
    SELECT AVG(total_pages) AS avg_total_pages
    FROM author_pages
),
first_books AS (
    SELECT
        CAST(author_id AS BIGINT) AS author_id,
        title,
        ROW_NUMBER() OVER (
            PARTITION BY CAST(author_id AS BIGINT)
            ORDER BY pub_date ASC NULLS LAST, title ASC NULLS LAST
        ) AS rn
    FROM author_books
    WHERE book_id IS NOT NULL
),
author_sales AS (
    SELECT
        CAST(ba.author_id AS BIGINT) AS author_id,
        b.title,
        CAST(ol.price AS DOUBLE) AS price
    FROM {{ target.schema }}.book_author ba
    INNER JOIN {{ target.schema }}.book b
        ON CAST(ba.book_id AS BIGINT) = CAST(b.book_id AS BIGINT)
    INNER JOIN {{ target.schema }}.order_line ol
        ON CAST(b.book_id AS BIGINT) = CAST(ol.book_id AS BIGINT)
),
most_expensive AS (
    SELECT
        author_id,
        title,
        ROW_NUMBER() OVER (
            PARTITION BY author_id
            ORDER BY price DESC NULLS LAST, title DESC NULLS LAST
        ) AS rn
    FROM author_sales
),
avg_sale_price AS (
    SELECT
        author_id,
        AVG(price) AS avg_price
    FROM author_sales
    GROUP BY author_id
)
SELECT
    ap.author_id,
    ap.author_name,
    fb.title AS first_book,
    ap.per_book_published_1992,
    CASE WHEN ap.total_pages < aap.avg_total_pages THEN 1 ELSE 0 END
        AS wrote_fewer_total_pages_than_the_average,
    me.title AS most_expensive_book,
    CASE WHEN COALESCE(asp.avg_price, 0.0) > 19.0 THEN 1 ELSE 0 END
        AS avg_book_price_over_19
FROM author_pages ap
CROSS JOIN avg_author_pages aap
LEFT JOIN first_books fb
    ON CAST(ap.author_id AS BIGINT) = fb.author_id AND fb.rn = 1
LEFT JOIN most_expensive me
    ON CAST(ap.author_id AS BIGINT) = me.author_id AND me.rn = 1
LEFT JOIN avg_sale_price asp
    ON CAST(ap.author_id AS BIGINT) = asp.author_id
ORDER BY ap.author_id
""".strip()

_CUSTOMERS_SQL = """
WITH oldest_global_book AS (
    SELECT CAST(book_id AS BIGINT) AS book_id
    FROM {{ target.schema }}.book
    ORDER BY TRY_CAST(publication_date AS DATE) ASC, title ASC
    LIMIT 1
),
cust_orders AS (
    SELECT
        CAST(c.customer_id AS BIGINT) AS cid,
        c.customer_id,
        c.first_name || ' ' || c.last_name AS customer_name,
        c.email,
        co.order_id,
        sm.method_name
    FROM {{ target.schema }}.customer c
    LEFT JOIN {{ target.schema }}.cust_order co
        ON CAST(c.customer_id AS BIGINT) = CAST(co.customer_id AS BIGINT)
    LEFT JOIN {{ target.schema }}.shipping_method sm
        ON CAST(co.shipping_method_id AS BIGINT) = CAST(sm.method_id AS BIGINT)
),
cust_order_agg AS (
    SELECT
        cid,
        customer_id,
        customer_name,
        email,
        COALESCE(COUNT(DISTINCT order_id), 0) AS num_orders,
        100.0 * CAST(SUM(CASE WHEN LOWER(method_name) = 'international' THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(order_id), 0) AS per_order_shipped_internationally
    FROM cust_orders
    GROUP BY cid, customer_id, customer_name, email
),
cust_line_agg AS (
    SELECT
        CAST(co.customer_id AS BIGINT) AS cid,
        100.0 * CAST(SUM(CASE WHEN CAST(ol.price AS DOUBLE) > 13.0 THEN 1 ELSE 0 END) AS DOUBLE)
            / NULLIF(COUNT(ol.line_id), 0) AS per_books_over_13,
        MAX(CASE WHEN CAST(ol.book_id AS BIGINT) = ogb.book_id THEN 1 ELSE 0 END)
            AS has_ordered_the_oldest_book
    FROM {{ target.schema }}.cust_order co
    INNER JOIN {{ target.schema }}.order_line ol
        ON CAST(co.order_id AS BIGINT) = CAST(ol.order_id AS BIGINT)
    CROSS JOIN oldest_global_book ogb
    GROUP BY CAST(co.customer_id AS BIGINT)
),
shipping_counts AS (
    SELECT
        cid,
        method_name,
        COUNT(*) AS cnt,
        ROW_NUMBER() OVER (
            PARTITION BY cid
            ORDER BY COUNT(*) DESC NULLS LAST, method_name ASC NULLS LAST
        ) AS rn
    FROM cust_orders
    WHERE order_id IS NOT NULL
    GROUP BY cid, method_name
)
SELECT
    coa.customer_id,
    coa.customer_name,
    coa.email,
    cla.per_books_over_13,
    coa.num_orders,
    sc.method_name AS preferred_shipping_method,
    COALESCE(cla.has_ordered_the_oldest_book, 0) AS has_ordered_the_oldest_book,
    coa.per_order_shipped_internationally
FROM cust_order_agg coa
LEFT JOIN cust_line_agg cla ON coa.cid = cla.cid
LEFT JOIN shipping_counts sc ON coa.cid = sc.cid AND sc.rn = 1
ORDER BY coa.customer_id
""".strip()


def _tc(name: str, args: dict[str, Any], call_id: str) -> ToolCall:
    return ToolCall(
        type="function",
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(args)),
    )


def _assistant_msg(*calls: ToolCall) -> Message:
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}  # type: ignore[return-value]


def _assert_full_teardown(
    dest_cfg: DestinationConfig,
    sandbox_cfg: SandboxConfig,
    *,
    physical_schema: str,
    rollout_id: str,
) -> None:
    """Verify Snowflake schema, AIRBYTE_INTERNAL raw tables, Airbyte objects, and container are gone."""
    dest = SnowflakeDestination(dest_cfg)
    try:
        assert not dest.verify_schema(physical_schema), (
            f"Rollout schema {physical_schema} was not dropped"
        )
        df_internal = dest._query(f'SHOW TABLES IN DATABASE "{dest_cfg.database.upper()}"')
        cols_lower = {c.lower(): c for c in df_internal.columns}
        name_col = cols_lower.get("name")
        schema_col = cols_lower.get("schema_name")
        leftovers = []
        for _, row in df_internal.iterrows():
            t_name = str(row[name_col]) if name_col is not None else str(row.iloc[1])
            s_name = str(row[schema_col]) if schema_col is not None else str(row.iloc[3])
            if s_name.upper() == "AIRBYTE_INTERNAL" and t_name.upper().startswith(
                f"{physical_schema.upper()}_RAW__STREAM_"
            ):
                leftovers.append(t_name)
        assert leftovers == [], f"AIRBYTE_INTERNAL leftovers found: {leftovers}"
    finally:
        dest.close()

    if sandbox_cfg.airbyte_credential_path is not None:
        prov = verify_airbyte_provenance(
            airbyte_host_url=sandbox_cfg.airbyte_host_url,
            airbyte_credential_path=sandbox_cfg.airbyte_credential_path,
            database=dest_cfg.database,
            physical_schema=physical_schema,
        )
        assert prov.ok, f"Airbyte post-cleanup check failed: {prov.error}"
        assert prov.matched_destination_ids == (), (
            f"Leaked Airbyte destinations for {physical_schema}: {prov.matched_destination_ids}"
        )
        assert prov.matched_connection_ids == (), (
            f"Leaked Airbyte connections for {physical_schema}: {prov.matched_connection_ids}"
        )

    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in rollout_id)
    cname = f"elt-rl-{safe_id}"
    proc = subprocess.run(
        [_resolve_docker_bin(), "ps", "-a", "--filter", f"name=^{cname}$", "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.stdout.strip() == "", f"Rollout container leaked: {proc.stdout.strip()}"


@pytest.mark.credentialed
def test_credentialed_books_rollout_docker_airbyte_snowflake() -> None:
    cfg = load_recipe_config(CONFIG_PATH)
    assert cfg.elt_bench_root is not None
    assert cfg.destination.credential_path is not None and cfg.destination.credential_path.is_file()
    assert cfg.sandbox.airbyte_credential_path is not None and cfg.sandbox.airbyte_credential_path.is_file()

    task = load_elt_bench_task(cfg.elt_bench_root, "books", destination="snowflake")
    env = ELTRolloutEnv(
        task=task,
        destination_config=cfg.destination,
        sandbox_config=cfg.sandbox,
        grader_config=cfg.grader,
        max_turns=12,
    )

    dbt_cmd = (
        "dbt run --no-send-anonymous-usage-stats "
        "--project-dir /workspace/elt --profiles-dir /workspace/elt"
    )

    async def _run() -> tuple[float, dict[str, float]]:
        await env.setup()
        turns = [
            # Turn 1: Inspect workspace & verify kernel-level RO /workspace/config.yaml + stripped creds
            _assistant_msg(
                _tc("list_files", {"path": "."}, "t1a"),
                _tc("bash", {"command": "echo hacked >> /workspace/config.yaml"}, "t1b"),
            ),
            # Turn 2: Generate Airbyte Terraform config for ALL 5 sources (15 tables) + Snowflake dest
            _assistant_msg(
                _tc("write_file", {"path": "elt/gen_tf.py", "content": _GEN_TF_SCRIPT}, "t2a"),
                _tc("write_file", {"path": "elt/trigger_sync.py", "content": _TRIGGER_AND_WAIT_SCRIPT}, "t2b"),
                _tc("write_file", {"path": "elt/write_profile.py", "content": _WRITE_DBT_PROFILE_SCRIPT}, "t2c"),
                _tc("bash", {"command": "python3 /workspace/elt/gen_tf.py"}, "t2d"),
            ),
            # Turn 3: Terraform init (offline provider mirror) + apply against live Airbyte 1.5.1
            # (-parallelism=1 avoids Airbyte 1.5.1's concurrent `CREATE TABLE IF NOT EXISTS secrets` race)
            _assistant_msg(
                _tc(
                    "bash",
                    {
                        "command": "cd /workspace/elt && terraform init -no-color >/dev/null && terraform apply -auto-approve -parallelism=1 -no-color",
                        "timeout_sec": 300,
                    },
                    "t3",
                )
            ),
            # Turn 4: Trigger all 6 Airbyte connections in parallel and wait for completion
            _assistant_msg(
                _tc(
                    "bash",
                    {"command": "python3 /workspace/elt/trigger_sync.py", "timeout_sec": 600},
                    "t4",
                )
            ),
            # Turn 5: Write dbt-snowflake project + all 3 target models and run dbt inside container
            _assistant_msg(
                _tc("write_file", {"path": "elt/dbt_project.yml", "content": _DBT_PROJECT_YAML}, "t5a"),
                _tc("write_file", {"path": "elt/models/publishers.sql", "content": _PUBLISHERS_SQL}, "t5b"),
                _tc("write_file", {"path": "elt/models/authors.sql", "content": _AUTHORS_SQL}, "t5c"),
                _tc("write_file", {"path": "elt/models/customers.sql", "content": _CUSTOMERS_SQL}, "t5d"),
                _tc("bash", {"command": "python3 /workspace/elt/write_profile.py"}, "t5e"),
                _tc("bash", {"command": dbt_cmd, "timeout_sec": 300}, "t5f"),
            ),
            # Turn 6: Submit for host-side Snowflake HASH_AGG + Airbyte provenance + dbt replay + Stage-2 grading
            _assistant_msg(
                _tc(
                    "submit",
                    {"summary": "Synced all 15 books tables via Airbyte and materialized all 3 dbt models."},
                    "t6",
                )
            ),
        ]
        tool_outputs: dict[str, str] = {}
        reward = 0.0
        metrics: dict[str, float] = {}
        try:
            for idx, msg in enumerate(turns, start=1):
                r, done, m = await env.step_message(msg)
                print(f"\n--- Turn {idx} tool results ---")
                for prev in reversed(env.message_env.history):
                    if prev.get("role") == "assistant":
                        break
                    raw_c = get_text_content(prev)
                    if "tool_call_id" in prev:
                        tool_outputs[str(prev["tool_call_id"])] = raw_c
                    if prev.get("name") == "bash":
                        try:
                            d = json.loads(raw_c)
                            print(
                                "bash exit=",
                                d.get("exit_code"),
                                "stderr=",
                                d.get("stderr", "")[-1200:],
                                "stdout_tail=",
                                d.get("stdout", "")[-600:],
                            )
                            continue
                        except Exception:
                            pass
                    print(prev.get("name"), ":", raw_c[:1200])
                if done:
                    reward, metrics = r, m
                    break
                assert r == 0.0
        finally:
            await env.cleanup()

        # Verify workspace security boundary: config.yaml is read-only & host creds stripped
        assert "snowflake_credential.json" not in tool_outputs["t1a"]
        assert json.loads(tool_outputs["t1b"])["exit_code"] != 0
        assert json.loads(tool_outputs["t3"])["exit_code"] == 0
        assert json.loads(tool_outputs["t4"])["exit_code"] == 0
        assert json.loads(tool_outputs["t5f"])["exit_code"] == 0
        return reward, metrics

    reward, metrics = asyncio.run(_run())
    print("\n--- Grading Diagnostics ---", json.dumps({"reward": reward, **metrics}, indent=2, sort_keys=True))
    assert env.last_grade is not None
    grade = env.last_grade

    # 1. Stage-1 HASH_AGG content verification + Airbyte provenance on all 15 tables
    assert metrics["airbyte_provenance_checked"] == 1.0
    assert metrics["airbyte_provenance_ok"] == 1.0
    for tbl in sorted(task.expected_raw_tables):
        res = grade.stage1.tables[tbl]
        assert res.passed, f"Expected {tbl} to pass HASH_AGG content check, got {res}"
        assert res.has_airbyte_provenance, f"Expected Airbyte provenance on {tbl}: {res}"
    assert grade.stage1.passed_tables == 15
    assert grade.stage1.total_tables == 15
    assert metrics["el_pass"] == 1.0

    # 2. Clean trusted dbt replay dropped all 3 agent models and rebuilt them cleanly
    assert grade.replay is not None and grade.replay.ok, f"Replay failed: {grade.replay}"
    dropped_upper = {obj.upper() for obj in grade.replay.dropped_objects}
    assert {"AUTHORS", "CUSTOMERS", "PUBLISHERS"}.issubset(dropped_upper)
    assert metrics["replay_ok"] == 1.0

    # 3. Stage-2 typed comparison against gt_snowflake/books/*.csv
    for model in ("authors", "customers", "publishers"):
        mres = grade.models[model]
        assert mres.exact_match, f"Expected {model} exact match, got {mres}"
    assert metrics["t_pass"] == 1.0
    assert metrics["t_model_exact_frac"] == 1.0
    assert metrics["extra_cols_total"] == 0.0
    assert metrics["full_pass"] == 1.0
    assert reward == pytest.approx(1.0)

    # 4. Verify complete teardown: Snowflake schema, AIRBYTE_INTERNAL raw tables, Airbyte objects, container & workspace
    _assert_full_teardown(
        cfg.destination,
        cfg.sandbox,
        physical_schema=env.physical_schema,
        rollout_id=env.rollout_id,
    )
    assert env.host_workspace is not None and not env.host_workspace.exists()


@pytest.mark.credentialed
@pytest.mark.tinker
def test_credentialed_books_tinker_rollout() -> None:
    cfg = load_recipe_config(CONFIG_PATH)
    assert cfg.destination.credential_path is not None and cfg.destination.credential_path.is_file()

    report = asyncio.run(
        run_tinker_rollout(
            cfg,
            task_name="books",
            model_name=os.environ.get("ELT_TEST_MODEL") or None,
            renderer_name=os.environ.get("ELT_TEST_RENDERER") or None,
            max_turns=int(os.environ.get("ELT_TEST_MAX_TURNS", "100")),
        )
    )
    print("\n--- Tinker Rollout Report ---", json.dumps(report, indent=2, default=str))
    assert report["task"] == "books"
    num_transitions = report["num_transitions"]
    total_tool_calls = report["total_tool_calls"]
    assert isinstance(num_transitions, int) and num_transitions >= 1
    assert isinstance(total_tool_calls, int) and total_tool_calls >= 1, (
        f"Expected live LLM to execute at least one tool call, got {report}"
    )
    assert report["workspace_removed"] is True
    assert report["grade"] is not None
    grade = report["grade"]
    assert isinstance(grade, dict)
    assert 0.0 <= float(grade["reward"]) <= 1.0
    metrics = grade.get("metrics") or {}
    assert metrics.get("grading_error", 0.0) == 0.0
    assert metrics.get("airbyte_provenance_checked") == 1.0
    assert metrics.get("airbyte_provenance_ok") == 1.0

    # Verify complete teardown (Snowflake schema, AIRBYTE_INTERNAL raw tables, Airbyte objects, Docker container)
    _assert_full_teardown(
        cfg.destination,
        cfg.sandbox,
        physical_schema=str(report["physical_schema"]),
        rollout_id=str(report["rollout_id"]),
    )
