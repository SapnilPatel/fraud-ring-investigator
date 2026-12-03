"""Shared test fixtures. The Spark session is started once for the whole test run."""
import pandas as pd
import pytest

from src.features import get_spark


@pytest.fixture(scope="session")
def spark():
    session = get_spark("tests")
    yield session
    session.stop()


def edge(src, dst, currency="US Dollar", usd=5000.0, hour=0, history=1, txn_id=0, payment_format="ACH"):
    """One row of the Spark edge table."""
    ts = pd.Timestamp("2022-09-07") + pd.Timedelta(hours=hour)
    return {"src": src, "dst": dst, "n_txn_history": history, "n_txn": 1, "total_usd": usd, "first_ts": ts,
            "last_ts": ts, "txn_id": txn_id, "currency": currency, "payment_format": payment_format}
