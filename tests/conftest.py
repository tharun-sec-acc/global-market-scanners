"""Pytest bootstrap — MUST run before any test module imports apex.*.

apex.config._load_dotenv() fills os.environ from .env (which points at the
live data/apex.db). Individual test modules guard with os.environ.setdefault,
but that only works if their module-level code runs before the first apex
import in the whole pytest session — collection order made that unreliable,
leaking test fixtures (TESTSYM1, SECTST, FUNDTST, ZZSNAP1, ...) into the live
database. Setting the vars here, unconditionally and before collection,
guarantees isolation regardless of import order.
"""
import os
from pathlib import Path

_TMP = Path(os.environ.get("APEX_TEST_TMP", "/tmp/apex_test"))
_TMP.mkdir(parents=True, exist_ok=True)
os.environ["APEX_DATABASE_URL"] = os.environ.get(
    "APEX_DATABASE_URL", f"sqlite:///{_TMP}/test.db"
)
os.environ["APEX_DATA_DIR"] = os.environ.get(
    "APEX_DATA_DIR", str(_TMP / "data")
)
