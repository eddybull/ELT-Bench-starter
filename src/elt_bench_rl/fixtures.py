"""Self-contained synthetic ELT-Bench fixtures for credential-free local runs and RL smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

MOCK_AIRBYTE_SCRIPT = '''"""Offline Airbyte-equivalent loader for the mini_books DuckDB integration fixture."""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import uuid
from pathlib import Path

import duckdb
import yaml


def _quote_ident(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", default="", help="Optional comma-separated tables to load")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    workspace = cfg_path.parent
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    dest_cfg = cfg["local_duckdb"]["config"]
    db_path = Path(dest_cfg["db_path"])
    schema = str(dest_cfg["schema"])
    schema_q = _quote_ident(schema)
    only = {t.strip() for t in args.only.split(",") if t.strip()} if args.only else None

    conn = duckdb.connect(str(db_path))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        conn.execute(f"CREATE SCHEMA IF NOT EXISTS {schema_q}")
        for src in cfg["sources"]:
            table = src["table"]
            if only is not None and table not in only:
                continue
            src_path = workspace / src["path"]
            if src["format"] == "csv":
                with src_path.open(encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
            elif src["format"] == "json":
                rows = json.loads(src_path.read_text(encoding="utf-8"))
            else:
                raise ValueError(f"Unsupported format: {src['format']}")
            if not rows:
                continue
            cols = list(rows[0].keys())
            all_cols = cols + ["_AIRBYTE_RAW_ID", "_AIRBYTE_EXTRACTED_AT"]
            col_defs = ", ".join(f"{_quote_ident(c)} VARCHAR" for c in all_cols)
            table_q = _quote_ident(table)
            conn.execute(f"DROP TABLE IF EXISTS {schema_q}.{table_q}")
            conn.execute(f"CREATE TABLE {schema_q}.{table_q} ({col_defs})")
            placeholders = ", ".join("?" for _ in all_cols)
            values = [
                [None if row.get(c) is None else str(row.get(c)) for c in cols]
                + [str(uuid.uuid4()), now]
                for row in rows
            ]
            conn.executemany(f"INSERT INTO {schema_q}.{table_q} VALUES ({placeholders})", values)
            print(f"Loaded {len(rows)} rows into {schema}.{table}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
'''


def build_mini_books_fixture(root: Path) -> Path:
    """Create a complete, self-contained multi-source ELT fixture under ``root``."""
    task = "mini_books"
    input_dir = root / "inputs" / task
    sources_dir = input_dir / "sources"
    schemas_dir = input_dir / "schemas"
    elt_dir = input_dir / "elt"
    eval_dir = root / "evaluation"
    sql_dir = eval_dir / "sql" / task
    raw_ref_dir = eval_dir / "raw_reference" / task
    gt_dir = root / "ground_truth" / task

    for d in (sources_dir, schemas_dir, elt_dir, sql_dir, raw_ref_dir, gt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Raw source data: 2 CSVs + 1 JSON (heterogeneous sources)
    authors_csv = (
        "author_id,author_name\n"
        "1,Alice\n"
        "2,Bob\n"
        "3,Carol\n"
    )
    books_csv = (
        "book_id,author_id,title,pages,price\n"
        "10,1,Alpha,100,12.50\n"
        "11,1,Beta,200,17.50\n"
        "12,2,Gamma,300,20.00\n"
    )
    orders_data = [
        {"order_id": 100, "book_id": 10, "quantity": 2},
        {"order_id": 101, "book_id": 10, "quantity": 1},
        {"order_id": 102, "book_id": 12, "quantity": 4},
        {"order_id": 103, "book_id": 11, "quantity": 2},
    ]
    orders_csv = (
        "order_id,book_id,quantity\n"
        "100,10,2\n"
        "101,10,1\n"
        "102,12,4\n"
        "103,11,2\n"
    )

    (sources_dir / "authors.csv").write_text(authors_csv, encoding="utf-8")
    (sources_dir / "books.csv").write_text(books_csv, encoding="utf-8")
    (sources_dir / "orders.json").write_text(json.dumps(orders_data, indent=2), encoding="utf-8")

    # Host-only raw reference CSVs for Stage-1 content verification
    (raw_ref_dir / "authors.csv").write_text(authors_csv, encoding="utf-8")
    (raw_ref_dir / "books.csv").write_text(books_csv, encoding="utf-8")
    (raw_ref_dir / "orders.csv").write_text(orders_csv, encoding="utf-8")

    # Task config.yaml (db_path and schema get rewritten per rollout)
    config_yaml = {
        "local_duckdb": {"config": {"database": "elt_local", "schema": task, "db_path": ""}},
        "sources": [
            {"table": "authors", "format": "csv", "path": "sources/authors.csv"},
            {"table": "books", "format": "csv", "path": "sources/books.csv"},
            {"table": "orders", "format": "json", "path": "sources/orders.json"},
        ],
    }
    (input_dir / "config.yaml").write_text(yaml.safe_dump(config_yaml, sort_keys=False), encoding="utf-8")

    data_model_yaml = """models:
  - name: author_stats
    description: Per-author book count, total pages, and average price.
    columns:
      - name: author_id
        description: Unique author identifier.
      - name: author_name
        description: Name of the author.
      - name: num_books
        description: Number of books written, replacing NULL with 0.
      - name: total_pages
        description: Sum of book pages, replacing NULL with 0.
      - name: avg_price
        description: Average book price rounded to 2 decimals, replacing NULL with 0.0.
  - name: book_sales
    description: Per-book units sold and total revenue.
    columns:
      - name: book_id
        description: Unique book identifier.
      - name: title
        description: Book title.
      - name: units_sold
        description: Total quantity ordered, replacing NULL with 0.
      - name: revenue
        description: Total revenue (units_sold * price), replacing NULL with 0.0.
"""
    (input_dir / "data_model.yaml").write_text(data_model_yaml, encoding="utf-8")
    (schemas_dir / "authors.txt").write_text("author_id INT, author_name TEXT\n", encoding="utf-8")
    (schemas_dir / "books.txt").write_text(
        "book_id INT, author_id INT, title TEXT, pages INT, price REAL\n", encoding="utf-8"
    )
    (schemas_dir / "orders.txt").write_text("order_id INT, book_id INT, quantity INT\n", encoding="utf-8")
    (input_dir / "mock_airbyte.py").write_text(MOCK_AIRBYTE_SCRIPT, encoding="utf-8")

    # Host-only evaluation metadata
    (eval_dir / "table.json").write_text(
        json.dumps({task: {"authors": 3, "books": 3, "orders": 4}}, indent=2),
        encoding="utf-8",
    )
    (eval_dir / "sort_key.json").write_text(
        json.dumps(
            {task: {"author_stats": ["author_id"], "book_sales": ["book_id"]}},
            indent=2,
        ),
        encoding="utf-8",
    )
    (sql_dir / "author_stats.sql").write_text(
        f"SELECT * FROM {task}.author_stats ORDER BY author_id;\n", encoding="utf-8"
    )
    (sql_dir / "book_sales.sql").write_text(
        f"SELECT * FROM {task}.book_sales ORDER BY book_id;\n", encoding="utf-8"
    )

    # Host-only ground-truth CSVs
    (gt_dir / "author_stats.csv").write_text(
        "author_id,author_name,num_books,total_pages,avg_price\n"
        "1,Alice,2,300,15.0\n"
        "2,Bob,1,300,20.0\n"
        "3,Carol,0,0,0.0\n",
        encoding="utf-8",
    )
    (gt_dir / "book_sales.csv").write_text(
        "book_id,title,units_sold,revenue\n"
        "10,Alpha,3,37.5\n"
        "11,Beta,2,35.0\n"
        "12,Gamma,4,80.0\n",
        encoding="utf-8",
    )
    return root
