import pytest

from hr_agent.database import UnsafeSQLError, run_query, validate
from hr_agent.generate_data import build_frames


@pytest.mark.parametrize("sql", [
    "DROP TABLE employees",
    "DELETE FROM employees",
    "SELECT 1; SELECT 2",
    "INSERT INTO departments VALUES (9, 'X', 'Y', 1)",
    "COPY employees TO 'out.csv'",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM '/etc/passwd'",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM customers",
    "ATTACH 'other.db'",
    "PRAGMA database_list",
    "not sql at all",
])
def test_unsafe_sql_is_blocked(sql):
    with pytest.raises(UnsafeSQLError):
        validate(sql)


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM employees;",
    "WITH a AS (SELECT * FROM employees) SELECT COUNT(*) FROM a",
    "SELECT employee_id FROM employees UNION SELECT employee_id FROM payroll",
])
def test_safe_sql_runs(sql):
    assert run_query(sql).rows


def test_rows_are_capped():
    result = run_query("SELECT * FROM attendance", max_rows=5)
    assert len(result.rows) == 5 and result.truncated


def test_slow_query_is_stopped():
    with pytest.raises(TimeoutError):
        run_query("SELECT SUM(a.hours_worked * b.hours_worked * c.hours_worked) "
                  "FROM attendance a, attendance b, attendance c", timeout=0.5)


def test_data_is_reproducible():
    first, second = build_frames(7), build_frames(7)
    assert all(first[name].equals(second[name]) for name in first)


def test_data_is_consistent():
    checks = [
        "SELECT COUNT(*) FROM employees WHERE termination_date < hire_date",
        "SELECT COUNT(*) FROM employees WHERE (status = 'Active') <> (termination_date IS NULL)",
        "SELECT COUNT(*) FROM payroll "
        "WHERE abs(base_pay + overtime_pay - deductions - net_pay) > 0.01",
        "SELECT COUNT(*) FROM leave_requests l JOIN employees e USING (employee_id) "
        "WHERE l.start_date < e.hire_date OR l.start_date > e.termination_date",
    ]
    assert [run_query(sql).rows[0][0] for sql in checks] == [0, 0, 0, 0]
