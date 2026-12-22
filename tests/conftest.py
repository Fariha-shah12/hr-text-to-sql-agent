import pytest

from hr_agent.config import DB_PATH
from hr_agent.generate_data import create_database


@pytest.fixture(scope="session", autouse=True)
def hr_database():
    if not DB_PATH.exists():
        create_database()
