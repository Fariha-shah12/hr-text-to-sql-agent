"""MCP server that lets any MCP client explore and query the HR database.

Usage: python -m hr_agent.mcp_server   (stdio transport)
"""

from typing import Any

import duckdb
from mcp.server.mcpserver import MCPServer

from . import database, semantic

server = MCPServer("hr-database", instructions="Call get_schema before run_query.")


def _plain(value):
    """Make dates and decimals safe to send as JSON."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return float(value) if hasattr(value, "as_tuple") else str(value)


@server.tool()
def get_schema(question: str) -> str:
    """Return tables, joins and the business metric definitions that match the question."""
    return semantic.build_context(question)


@server.tool()
def run_query(sql: str) -> dict[str, Any]:
    """Run one read-only DuckDB SELECT. Returns columns and rows, or an error to fix."""
    try:
        result = database.run_query(sql)
    except (database.UnsafeSQLError, duckdb.Error, TimeoutError) as error:
        return {"ok": False, "error": str(error)[:600]}
    return {"ok": True, "columns": result.columns, "truncated": result.truncated,
            "rows": [[_plain(v) for v in row] for row in result.rows]}


if __name__ == "__main__":
    server.run()
