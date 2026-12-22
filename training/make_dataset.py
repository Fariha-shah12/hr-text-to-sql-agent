"""Build the fine-tuning data from templates, check it, and keep test questions out of it.

Every SQL query is executed. Any example whose query has the same structure as a golden query
is dropped, even when the values differ, so the model cannot memorize the test.

Usage: python -m training.make_dataset
"""

import json
import random
from collections import Counter
from itertools import product

import sqlglot
import yaml
from sqlglot import exp

from hr_agent.config import GOLDEN_PATH, ROOT
from hr_agent.database import run_query
from hr_agent.llm import build_messages
from hr_agent.semantic import build_context

OUT = ROOT / "data"
DEPTS = ["Engineering", "Sales", "Marketing", "Finance", "Human Resources", "Operations",
         "Customer Support", "Legal"]
VALUES = {
    "dept": DEPTS, "city": ["Seattle", "Chicago", "New York", "Dallas"],
    "title": ["Analyst", "Specialist", "Engineer", "Manager"],
    "level": ["Junior", "Mid", "Senior"], "etype": ["Full-time", "Part-time", "Contract"],
    "leave": ["Annual", "Sick", "Parental", "Unpaid"],
    "lstatus": ["Approved", "Rejected", "Pending"], "year": [2024, 2025],
    "month": [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)],
    "source": ["LinkedIn", "Referral", "Job Board", "Company Website"],
    "stage": ["Interview", "Rejected", "Hired", "Offer Declined"],
    "astatus": ["Present", "Remote", "Late", "Absent"], "n": [3, 7, 10, 15],
    "salary": [60000, 80000, 100000, 120000], "rating": [2, 3, 4],
}
DEPT = "JOIN departments d ON e.department_id = d.department_id"

# (question wordings, SQL). Names in braces are filled from VALUES.
TEMPLATES = [
    (["How many active employees are in {dept}?", "What is the headcount of {dept}?"],
     f"SELECT COUNT(*) FROM employees e {DEPT} "
     "WHERE d.department_name = '{dept}' AND e.status = 'Active'"),
    (["List {etype} employees in {dept} by employee ID.",
      "Which {etype} staff are active in {dept}? Return employee IDs."],
     f"SELECT e.employee_id FROM employees e {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND e.employment_type = '{etype}' AND e.status = 'Active'"),
    (["How many {level} {title}s are active?", "Count the active {level} {title}s."],
     "SELECT COUNT(*) FROM employees e JOIN jobs j ON e.job_id = j.job_id WHERE "
     "j.job_level = '{level}' AND j.job_title = '{title}' AND e.status = 'Active'"),
    (["What is the average salary of a {level} {title}?",
      "On average, how much do active {level} {title}s earn per year?"],
     "SELECT AVG(e.annual_salary) FROM employees e JOIN jobs j ON e.job_id = j.job_id WHERE "
     "j.job_level = '{level}' AND j.job_title = '{title}' AND e.status = 'Active'"),
    (["Which active employees in {dept} earn over {salary}?",
      "Return IDs of active {dept} staff paid more than {salary} a year."],
     f"SELECT e.employee_id FROM employees e {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND e.annual_salary > {salary} AND e.status = 'Active'"),
    (["Who are the {n} longest-serving active employees in {dept}? Return IDs and hire dates.",
      "Show the {n} active {dept} employees with the earliest hire dates."],
     f"SELECT e.employee_id, e.hire_date FROM employees e {DEPT} WHERE "
     "d.department_name = '{dept}' AND e.status = 'Active' ORDER BY e.hire_date LIMIT {n}"),
    (["How much gross pay did {dept} cost in {month}?",
      "What was the payroll cost for {dept} in {month}?"],
     "SELECT SUM(p.base_pay + p.overtime_pay) FROM payroll p JOIN employees e "
     f"ON p.employee_id = e.employee_id {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND p.pay_month = DATE '{month}-01'"),
    (["What was total net pay by city in {month}?",
      "Break down take-home pay by office location for {month}."],
     "SELECT d.location, SUM(p.net_pay) FROM payroll p JOIN employees e "
     f"ON p.employee_id = e.employee_id {DEPT} WHERE p.pay_month = DATE '{{month}}-01' "
     "GROUP BY d.location"),
    (["Which {n} employees earned the most overtime in {year}?",
      "Show the top {n} employees by overtime pay for {year}, with totals."],
     "SELECT employee_id, SUM(overtime_pay) AS total_overtime FROM payroll WHERE "
     "EXTRACT(year FROM pay_month) = {year} GROUP BY employee_id "
     "ORDER BY total_overtime DESC LIMIT {n}"),
    (["How many {lstatus} {leave} leave requests started in {year}?",
      "Count {leave} leave requests with status {lstatus} in {year}."],
     "SELECT COUNT(*) FROM leave_requests l JOIN leave_types t ON l.leave_type_id = "
     "t.leave_type_id WHERE t.leave_name = '{leave}' AND l.status = '{lstatus}' "
     "AND EXTRACT(year FROM l.start_date) = {year}"),
    (["How many days of leave did {dept} take in {year}?",
      "Total time off taken by {dept} in {year}, in days?"],
     "SELECT SUM(l.days_requested) FROM leave_requests l JOIN employees e "
     f"ON l.employee_id = e.employee_id {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND l.status = 'Approved' AND EXTRACT(year FROM l.start_date) = {year}"),
    (["What was the absence rate in {dept} in {month}, as a percentage?",
      "What percent of {dept} attendance records were absences in {month}?"],
     "SELECT 100.0 * COUNT(*) FILTER (WHERE a.status = 'Absent') / COUNT(*) FROM attendance a "
     f"JOIN employees e ON a.employee_id = e.employee_id {DEPT} WHERE "
     "d.department_name = '{dept}' AND date_trunc('month', a.work_date) = DATE '{month}-01'"),
    (["Count the {astatus} days per employee in {dept} during 2025.",
      "For each {dept} employee, how many {astatus} days were recorded in 2025?"],
     "SELECT a.employee_id, COUNT(*) FILTER (WHERE a.status = '{astatus}') FROM attendance a "
     f"JOIN employees e ON a.employee_id = e.employee_id {DEPT} WHERE "
     "d.department_name = '{dept}' GROUP BY a.employee_id"),
    (["What was the average rating in {dept} for {year}?",
      "How did {dept} score on average in the {year} performance reviews?"],
     "SELECT AVG(r.rating) FROM performance_reviews r JOIN employees e "
     f"ON r.employee_id = e.employee_id {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND r.review_year = {year}"),
    (["Which {dept} employees were rated below {rating} in {year}? Return IDs and ratings.",
      "List IDs and ratings for {dept} staff who scored under {rating} in {year}."],
     "SELECT r.employee_id, r.rating FROM performance_reviews r JOIN employees e "
     f"ON r.employee_id = e.employee_id {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND r.review_year = {year} AND r.rating < {rating}"),
    (["How many {source} applicants for {dept} jobs reached the {stage} stage?",
      "Count {dept} applications from {source} with stage {stage}."],
     "SELECT COUNT(*) FROM applications a JOIN job_openings o ON a.opening_id = o.opening_id "
     "JOIN departments d ON o.department_id = d.department_id WHERE "
     "d.department_name = '{dept}' AND a.source = '{source}' AND a.stage = '{stage}'"),
    (["What is the average time to fill for {dept} roles?",
      "How many days does {dept} take to fill a job, on average?"],
     "SELECT AVG(o.closed_date - o.opened_date) FROM job_openings o JOIN departments d "
     "ON o.department_id = d.department_id WHERE d.department_name = '{dept}' "
     "AND o.status = 'Filled'"),
    (["What was the turnover rate in {city} in {year}, as a percentage?",
      "Calculate {year} attrition for the {city} office as a percentage."],
     "SELECT 100.0 * COUNT(*) FILTER (WHERE EXTRACT(year FROM e.termination_date) = {year}) "
     f"/ COUNT(*) FROM employees e {DEPT} WHERE d.location = '{{city}}' "
     "AND e.hire_date <= DATE '{year}-12-31' AND (e.termination_date IS NULL "
     "OR e.termination_date >= DATE '{year}-01-01')"),
    (["Rank active {dept} employees by salary. Return IDs, salaries and ranks.",
      "Give each active {dept} employee a salary rank, highest first."],
     "SELECT e.employee_id, e.annual_salary, RANK() OVER (ORDER BY e.annual_salary DESC) "
     f"AS salary_rank FROM employees e {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND e.status = 'Active' ORDER BY salary_rank"),
    (["Which active {dept} employees took no {leave} leave in {year}? Return IDs.",
      "Return IDs of active {dept} staff without approved {leave} leave in {year}."],
     f"SELECT e.employee_id FROM employees e {DEPT} WHERE d.department_name = '{{dept}}' "
     "AND e.status = 'Active' AND NOT EXISTS (SELECT 1 FROM leave_requests l JOIN leave_types t "
     "ON l.leave_type_id = t.leave_type_id WHERE l.employee_id = e.employee_id AND "
     "t.leave_name = '{leave}' AND l.status = 'Approved' "
     "AND EXTRACT(year FROM l.start_date) = {year})"),
    (["Who is the best-paid active {title} in each city? Return city, ID and salary.",
      "For each office city, find the active {title} with the highest salary."],
     f"SELECT d.location, e.employee_id, e.annual_salary FROM employees e {DEPT} "
     "JOIN jobs j ON e.job_id = j.job_id WHERE j.job_title = '{title}' AND e.status = 'Active' "
     "QUALIFY ROW_NUMBER() OVER (PARTITION BY d.location ORDER BY e.annual_salary DESC) = 1"),
    (["What is the average tenure in years of active {etype} employees in {city}?",
      "How long have active {etype} staff in {city} worked here on average, in years?"],
     f"SELECT AVG((DATE '2025-12-31' - e.hire_date) / 365.25) FROM employees e {DEPT} WHERE "
     "d.location = '{city}' AND e.employment_type = '{etype}' AND e.status = 'Active'"),
    (["How did {dept} net pay compare between {year} and all other years? Return both totals.",
      "Return {dept} net pay in {year}, then net pay in every other year."],
     "SELECT SUM(p.net_pay) FILTER (WHERE EXTRACT(year FROM p.pay_month) = {year}), "
     "SUM(p.net_pay) FILTER (WHERE EXTRACT(year FROM p.pay_month) <> {year}) FROM payroll p "
     f"JOIN employees e ON p.employee_id = e.employee_id {DEPT} "
     "WHERE d.department_name = '{dept}'"),
]


def skeleton(sql: str) -> str:
    """The shape of a query: values replaced with ?, and aliases normalized."""
    tree = sqlglot.parse_one(sql, read="duckdb")
    aliases = {t.alias: t.name for t in tree.find_all(exp.Table) if t.alias}
    for column in tree.find_all(exp.Column):
        if column.table in aliases:
            column.set("table", exp.to_identifier(aliases[column.table]))
    for table in tree.find_all(exp.Table):
        table.set("alias", None)
    tree = tree.transform(lambda n: exp.Placeholder() if isinstance(n, exp.Literal) else n)
    return tree.sql(dialect="duckdb").lower()


def expand(wordings: list[str], sql: str, rng: random.Random, limit: int) -> list[tuple[str, str]]:
    names = [k for k in VALUES if "{" + k + "}" in sql + "".join(wordings)]
    combos = list(product(*(VALUES[k] for k in names)))
    rng.shuffle(combos)
    pairs = []
    for i, combo in enumerate(combos[:limit]):
        values = dict(zip(names, combo, strict=True))
        pairs.append((wordings[i % len(wordings)].format(**values), sql.format(**values)))
    return pairs


def build(limit_per_template: int = 120, seed: int = 42) -> tuple[list[dict], Counter]:
    rng, stats = random.Random(seed), Counter()
    golden = yaml.safe_load(GOLDEN_PATH.read_text())
    golden_shapes = {skeleton(q["sql"]) for q in golden}
    golden_text = {q["question"].lower() for q in golden}
    examples = []
    for wordings, sql in TEMPLATES:
        for question, query in expand(wordings, sql, rng, limit_per_template):
            if skeleton(query) in golden_shapes or question.lower() in golden_text:
                stats["dropped: same shape as a golden query"] += 1
                continue
            rows = run_query(query).rows
            if not rows or all(value is None for value in rows[0]):
                stats["dropped: empty result"] += 1
                continue
            messages = build_messages(build_context(question), question)
            examples.append({"prompt": messages,
                             "completion": [{"role": "assistant", "content": query}]})
    rng.shuffle(examples)
    stats["kept"] = len(examples)
    return examples, stats


def main() -> None:
    examples, stats = build()
    cut = int(len(examples) * 0.9)
    OUT.mkdir(exist_ok=True)
    for name, rows in (("train", examples[:cut]), ("valid", examples[cut:])):
        with open(OUT / f"{name}.jsonl", "w") as file:
            file.writelines(json.dumps(row) + "\n" for row in rows)
        print(f"{name}: {len(rows)} examples")
    print(dict(stats))


if __name__ == "__main__":
    main()
