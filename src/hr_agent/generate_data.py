"""Create the synthetic HR database. No real people or company data are used.

Usage: python -m hr_agent.generate_data
"""

import random
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from .config import DB_PATH

SEED = 42
START, TODAY = date(2024, 1, 1), date(2025, 12, 31)
N_EMPLOYEES = 300

DDL = """
CREATE TABLE departments (department_id INTEGER PRIMARY KEY, department_name VARCHAR,
    location VARCHAR, annual_budget DECIMAL(12,2));
CREATE TABLE jobs (job_id INTEGER PRIMARY KEY, job_title VARCHAR, job_level VARCHAR,
    min_salary DECIMAL(10,2), max_salary DECIMAL(10,2));
CREATE TABLE employees (employee_id INTEGER PRIMARY KEY, first_name VARCHAR, last_name VARCHAR,
    hire_date DATE, termination_date DATE, status VARCHAR, department_id INTEGER, job_id INTEGER,
    manager_id INTEGER, employment_type VARCHAR, annual_salary DECIMAL(10,2));
CREATE TABLE attendance (employee_id INTEGER, work_date DATE, status VARCHAR,
    hours_worked DECIMAL(4,2));
CREATE TABLE leave_types (leave_type_id INTEGER PRIMARY KEY, leave_name VARCHAR,
    is_paid BOOLEAN, days_allowed INTEGER);
CREATE TABLE leave_requests (request_id INTEGER PRIMARY KEY, employee_id INTEGER,
    leave_type_id INTEGER, start_date DATE, end_date DATE, days_requested INTEGER, status VARCHAR);
CREATE TABLE payroll (payroll_id INTEGER PRIMARY KEY, employee_id INTEGER, pay_month DATE,
    base_pay DECIMAL(10,2), overtime_pay DECIMAL(10,2), deductions DECIMAL(10,2),
    net_pay DECIMAL(10,2));
CREATE TABLE performance_reviews (review_id INTEGER PRIMARY KEY, employee_id INTEGER,
    review_year INTEGER, rating INTEGER);
CREATE TABLE job_openings (opening_id INTEGER PRIMARY KEY, department_id INTEGER, job_id INTEGER,
    opened_date DATE, closed_date DATE, status VARCHAR);
CREATE TABLE applications (application_id INTEGER PRIMARY KEY, opening_id INTEGER, source VARCHAR,
    applied_date DATE, stage VARCHAR);
"""

DEPARTMENTS = [
    ("Engineering", "Seattle", 9_000_000), ("Sales", "Chicago", 6_000_000),
    ("Marketing", "New York", 3_000_000), ("Finance", "New York", 3_500_000),
    ("Human Resources", "Seattle", 2_000_000), ("Operations", "Dallas", 5_000_000),
    ("Customer Support", "Dallas", 3_000_000), ("Legal", "Chicago", 1_800_000),
]
TITLES = ["Analyst", "Specialist", "Engineer", "Manager"]
LEVELS = [("Junior", 50_000, 75_000), ("Mid", 75_000, 105_000), ("Senior", 105_000, 150_000)]
FIRST = ("Aisha Liam Sofia Noah Mei Omar Elena Raj Grace Mateo Hana Lucas Priya Ethan Zara "
         "Daniel Ingrid Samuel Leila Victor").split()
LAST = ("Khan Smith Garcia Chen Patel Johnson Kim Ali Brown Nguyen Silva Martin Lopez Wilson "
        "Ahmed Novak Clark Tanaka Moore Rossi").split()


def _month_starts():
    return [date(y, m, 1) for y in (2024, 2025) for m in range(1, 13)]


def build_frames(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = random.Random(seed)

    def day_between(lo: date, hi: date) -> date:
        return lo + timedelta(days=rng.randint(0, (hi - lo).days))

    departments = [(i, *d) for i, d in enumerate(DEPARTMENTS, 1)]
    jobs = []
    for title in TITLES:
        for level, lo, hi in LEVELS:
            jobs.append((len(jobs) + 1, title, level, lo, hi))

    employees, managers = [], {}
    dept_weights = [70, 50, 25, 30, 20, 45, 45, 15]
    for eid in range(1, N_EMPLOYEES + 1):
        # The first eight employees lead one department each, so they are active senior managers.
        lead = eid <= len(DEPARTMENTS)
        dept = eid if lead else rng.choices(range(1, 9), dept_weights)[0]
        job = jobs[-1] if lead else rng.choice(jobs[:-1])
        hired = day_between(date(2018, 1, 1), date(2019, 12, 31) if lead else date(2025, 10, 31))
        left = None
        if not lead and rng.random() < 0.18:
            left = day_between(max(hired + timedelta(days=60), START), TODAY)
        if lead:
            managers[dept] = eid
        kind = "Full-time" if lead else rng.choices(
            ["Full-time", "Part-time", "Contract"], [80, 10, 10])[0]
        salary = round(rng.uniform(job[3], job[4]), -2)
        employees.append((eid, rng.choice(FIRST), rng.choice(LAST), hired, left,
                          "Terminated" if left else "Active", dept, job[0],
                          None if lead else managers[dept], kind, salary))

    leave_types = [(1, "Annual", True, 20), (2, "Sick", True, 10), (3, "Parental", True, 60),
                   (4, "Unpaid", False, 30)]
    leaves, on_leave = [], set()
    for emp in employees:
        eid, hired, left = emp[0], emp[3], emp[4] or TODAY
        first = max(hired, START)
        for _ in range(rng.randint(0, 6)):
            if (left - first).days < 20:
                break
            kind = rng.choices([1, 2, 3, 4], [55, 30, 3, 12])[0]
            days = {1: rng.randint(1, 10), 2: rng.randint(1, 4),
                    3: rng.randint(20, 60), 4: rng.randint(1, 8)}[kind]
            begin = day_between(first, left - timedelta(days=10))
            end = begin + timedelta(days=days - 1)
            status = rng.choices(["Approved", "Rejected", "Pending"], [80, 13, 7])[0]
            leaves.append((len(leaves) + 1, eid, kind, begin, end, days, status))
            if status == "Approved":
                on_leave.update((eid, begin + timedelta(days=i)) for i in range(days))

    attendance, payroll, reviews = [], [], []
    for emp in employees:
        eid, hired, left, salary = emp[0], emp[3], emp[4], float(emp[10])
        day, last = max(hired, date(2025, 1, 1)), min(left or TODAY, TODAY)
        while day <= last:  # Attendance covers 2025 only.
            if day.weekday() < 5 and (eid, day) not in on_leave:
                status = rng.choices(["Present", "Remote", "Late", "Absent"], [68, 22, 7, 3])[0]
                hours = 0 if status == "Absent" else round(rng.uniform(7, 9.5), 2)
                attendance.append((eid, day, status, hours))
            day += timedelta(days=1)
        for month in _month_starts():
            if hired <= month and (left is None or left >= month):
                base = round(salary / 12, 2)
                overtime = round(rng.uniform(50, 900), 2) if rng.random() < 0.3 else 0.0
                deductions = round((base + overtime) * rng.uniform(0.18, 0.28), 2)
                payroll.append((len(payroll) + 1, eid, month, base, overtime, deductions,
                                round(base + overtime - deductions, 2)))
        for year in (2024, 2025):
            if hired < date(year, 7, 1) and (left is None or left > date(year, 12, 15)):
                rating = rng.choices([1, 2, 3, 4, 5], [4, 11, 42, 31, 12])[0]
                reviews.append((len(reviews) + 1, eid, year, rating))

    openings, applications = [], []
    for oid in range(1, 81):
        opened = day_between(START, date(2025, 12, 1))
        closed = opened + timedelta(days=rng.randint(20, 120))
        status = "Open" if closed > TODAY else rng.choices(["Filled", "Cancelled"], [85, 15])[0]
        openings.append((oid, rng.randint(1, 8), rng.randint(1, len(jobs)), opened,
                         None if status == "Open" else closed, status))
        end = min(closed, TODAY)
        n = rng.randint(5, 40)
        hired_index = rng.randrange(n) if status == "Filled" else -1
        for i in range(n):
            stage = "Hired" if i == hired_index else rng.choices(
                ["Applied", "Interview", "Offer Declined", "Rejected"],
                [30, 20, 3, 47] if status == "Open" else [0, 0, 5, 95])[0]
            source = rng.choices(["LinkedIn", "Referral", "Job Board", "Company Website"],
                                 [40, 15, 25, 20])[0]
            applications.append((len(applications) + 1, oid, source, day_between(opened, end),
                                 stage))

    rows = dict(departments=departments, jobs=jobs, employees=employees, attendance=attendance,
                leave_types=leave_types, leave_requests=leaves, payroll=payroll,
                performance_reviews=reviews, job_openings=openings, applications=applications)
    return {name: pd.DataFrame(data) for name, data in rows.items()}


def create_database(path: Path = DB_PATH, seed: int = SEED) -> dict[str, int]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    counts = {}
    with duckdb.connect(str(path)) as con:
        con.execute(DDL)
        for name, frame in build_frames(seed).items():
            con.register("frame", frame)
            con.execute(f"INSERT INTO {name} SELECT * FROM frame")
            con.unregister("frame")
            counts[name] = len(frame)
    return counts


if __name__ == "__main__":
    for table, count in create_database().items():
        print(f"{table:<22}{count:>8,} rows")
    print(f"Saved to {DB_PATH}")
