"""Run the five business SQL queries and save a combined result summary.

Reads sql/2_business_queries.sql, executes each SELECT against data/churn.db,
prints a short table for every query, and writes every result row to
data/sql_insights_summary.csv with query_number and query_name columns.
"""

import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "churn.db"
SQL_PATH = ROOT / "sql" / "2_business_queries.sql"
OUT_PATH = ROOT / "data" / "sql_insights_summary.csv"

QUERY_HEADER = re.compile(r"(?m)^-- === QUERY (\d+): (.+) ===\s*$")
PREVIEW_ROWS = 12


def load_queries(sql_text):
    """Split the SQL file into (number, title, statement) tuples."""
    parts = QUERY_HEADER.split(sql_text)
    if len(parts) < 4:
        raise ValueError(f"No query headers found in {SQL_PATH}")

    queries = []
    index = 1
    while index < len(parts):
        number = int(parts[index])
        title = parts[index + 1].strip()
        statement = parts[index + 2].strip()
        if not statement:
            raise ValueError(f"Query {number} ({title}) is empty")
        queries.append((number, title, statement))
        index += 3
    return queries


def print_query_result(number, title, frame):
    """Print a compact terminal view. Long lists show a head plus totals."""
    print("=" * 88)
    print(f"Query {number}: {title}")
    print("-" * 88)
    print(f"rows: {len(frame):,}")

    if frame.empty:
        print("(no rows)")
        print()
        return

    preview = frame if len(frame) <= PREVIEW_ROWS else frame.head(PREVIEW_ROWS)
    print(preview.to_string(index=False))
    if len(frame) > PREVIEW_ROWS:
        print(f"... showing {PREVIEW_ROWS} of {len(frame):,} rows")

    if "priority_reason" in frame.columns:
        print()
        print("priority_reason counts:")
        print(frame["priority_reason"].value_counts().to_string())
        print(f"monthly_charges on list: {frame['monthly_charges'].sum():,.2f}")
        print(f"total_charges on list:   {frame['total_charges'].sum():,.2f}")
    print()


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")
    if not SQL_PATH.exists():
        raise FileNotFoundError(f"SQL file not found: {SQL_PATH}")

    queries = load_queries(SQL_PATH.read_text(encoding="utf-8"))
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 40)

    frames = []
    conn = sqlite3.connect(DB_PATH)
    try:
        for number, title, statement in queries:
            frame = pd.read_sql_query(statement, conn)
            print_query_result(number, title, frame)
            labeled = frame.copy()
            labeled.insert(0, "query_name", title)
            labeled.insert(0, "query_number", number)
            frames.append(labeled)
    finally:
        conn.close()

    summary = pd.concat(frames, ignore_index=True, sort=False)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_PATH, index=False)

    print("=" * 88)
    print(f"Saved {len(summary):,} result rows to {OUT_PATH}")
    print(f"Queries executed: {len(queries)}")


if __name__ == "__main__":
    main()
