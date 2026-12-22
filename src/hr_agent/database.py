"""Safe, read-only access to the HR database.

Model-written SQL is untrusted, so there are two layers of protection:
1. The SQL is parsed, and only a single SELECT over known tables is allowed.
2. The connection is read-only, cannot touch files or the network, and has a time limit.
"""

import threading
from dataclasses import dataclass
from functools import lru_cache

import duckdb
import sqlglot
from sqlglot import exp

from .config import DB_PATH

MAX_ROWS = 200
TIMEOUT_SECONDS = 10


class UnsafeSQLError(ValueError):
    """The SQL is not a single read-only query over known tables."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool = False


def connect() -> duckdb.DuckDBPyConnection:
    if not DB_PATH.exists():
        raise FileNotFoundError("Database not found. Run: python -m hr_agent.generate_data")
    config = {"enable_external_access": "false", "lock_configuration": "true"}
    return duckdb.connect(str(DB_PATH), read_only=True, config=config)


@lru_cache
def get_columns() -> dict[str, list[tuple[str, str]]]:
    with connect() as con:
        rows = con.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position").fetchall()
    tables: dict[str, list[tuple[str, str]]] = {}
    for table, column, kind in rows:
        tables.setdefault(table, []).append((column, kind))
    return tables


def validate(sql: str) -> str:
    """Return the cleaned SQL, or raise UnsafeSQLError."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.SqlglotError as error:
        raise UnsafeSQLError(f"Could not parse SQL: {error}") from error
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    if tree.find(exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command, exp.Into):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    allowed = set(get_columns()) | {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        # A function used as a table, such as read_csv(), is not a plain identifier.
        if not isinstance(table.this, exp.Identifier) or table.args.get("db"):
            raise UnsafeSQLError("Only the listed HR tables can be queried.")
        if table.name.lower() not in allowed:
            raise UnsafeSQLError(f"Unknown table: {table.name}")
    return sql.strip().rstrip(";")


def run_query(sql: str, max_rows: int = MAX_ROWS, timeout: float = TIMEOUT_SECONDS) -> QueryResult:
    sql = validate(sql)
    with connect() as con:
        timer = threading.Timer(timeout, con.interrupt)
        timer.start()
        try:
            cursor = con.execute(sql)
            columns = [c[0] for c in cursor.description]
            rows = cursor.fetchmany(max_rows + 1)
        except duckdb.InterruptException as error:
            raise TimeoutError(f"Query exceeded {timeout} seconds.") from error
        finally:
            timer.cancel()
    return QueryResult(columns, rows[:max_rows], len(rows) > max_rows)
