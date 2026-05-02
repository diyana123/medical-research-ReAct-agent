"""Load root `.env` into the process environment."""
from pathlib import Path

from dotenv import load_dotenv

_ROOT = Path(__file__).resolve().parent


def load_project_env() -> None:
    load_dotenv(_ROOT / ".env")
