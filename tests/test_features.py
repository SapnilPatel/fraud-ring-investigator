"""Step 1: per-account features computed by Spark on a tiny hand-made dataset."""
from datetime import datetime

import pytest

from src.features import FEATURE_COLUMNS, add_usd_amount, build_account_features, build_account_labels, build_edges

COLUMNS = ["txn_id", "ts", "from_account", "to_account", "amount_received", "receiving_currency",
           "amount_paid", "payment_currency", "payment_format", "is_laundering", "window"]


@pytest.fixture(scope="module")
def txns(spark):
    rows = [
        # A pays B twice and C once, all in the same hour
        (1, datetime(2022, 9, 7, 10, 0), "A", "B", 500.0, "US Dollar", 500.0, "US Dollar", "ACH", 0, "test"),
        (2, datetime(2022, 9, 7, 10, 30), "A", "B", 200.0, "US Dollar", 200.0, "US Dollar", "ACH", 0, "test"),
        (3, datetime(2022, 9, 7, 10, 45), "A", "C", 123.0, "US Dollar", 123.0, "US Dollar", "Cheque", 1, "test"),
        # B moves money to itself
        (4, datetime(2022, 9, 7, 12, 0), "B", "B", 50.0, "US Dollar", 50.0, "US Dollar", "Reinvestment", 0, "test"),
        # C pays A in Euro two hours later; D converts dollars to euros (sets the exchange rate: 0.5 EUR per USD)
        (5, datetime(2022, 9, 7, 12, 45), "C", "A", 100.0, "Euro", 100.0, "Euro", "Wire", 0, "test"),
        (6, datetime(2022, 9, 6, 9, 0), "D", "D", 50.0, "Euro", 100.0, "US Dollar", "ACH", 0, "train"),
    ]
    return add_usd_amount(spark.createDataFrame(rows, COLUMNS))


def by_account(df):
    return {row["account"]: row.asDict() for row in df.collect()}


def test_exchange_rate_is_derived_from_the_data(txns):
    amounts = {row["txn_id"]: row["amount_usd"] for row in txns.collect()}
    assert amounts[5] == pytest.approx(200.0)  # 100 EUR at 0.5 EUR per USD
    assert amounts[1] == pytest.approx(500.0)  # dollars are unchanged


def test_counts_and_fan_out(txns):
    features = by_account(build_account_features(txns.filter("window = 'test'")))
    a = features["A"]
    assert (a["n_txn"], a["n_out"], a["n_in"], a["n_self"]) == (4, 3, 1, 0)
    assert (a["fan_out"], a["fan_in"]) == (2, 1)  # sends to B and C; receives from C
    assert a["out_share"] == pytest.approx(0.75)
    assert a["total_out_usd"] == pytest.approx(823.0)
    assert a["total_in_usd"] == pytest.approx(200.0)
    assert set(FEATURE_COLUMNS) <= set(a)


def test_burstiness_round_amounts_and_mix(txns):
    features = by_account(build_account_features(txns.filter("window = 'test'")))
    a = features["A"]
    assert a["peak_txn_per_hour"] == 3            # three transfers between 10:00 and 10:59
    assert a["round_amount_share"] == pytest.approx(0.75)  # 500, 200 and 100 are round; 123 is not
    assert a["n_currencies"] == 2 and a["n_formats"] == 3
    assert a["share_ach"] == pytest.approx(0.5)
    assert a["active_hours"] == pytest.approx(2.75)


def test_self_transfer_is_counted_once(txns):
    b = by_account(build_account_features(txns.filter("window = 'test'")))["B"]
    assert (b["n_txn"], b["n_in"], b["n_out"], b["n_self"]) == (3, 2, 0, 1)


def test_labels_cover_sender_and_receiver(txns):
    labels = {r["account"]: r["is_laundering"] for r in build_account_labels(txns.filter("window = 'test'")).collect()}
    assert labels == {"A": 1, "C": 1, "B": 0}


def test_edges_mark_one_off_pairs(txns):
    edges = {(r["src"], r["dst"]): r.asDict() for r in build_edges(txns, "test").collect()}
    assert set(edges) == {("A", "B"), ("A", "C"), ("C", "A")}  # no self-transfers, no train-only pairs
    assert edges[("A", "B")]["n_txn_history"] == 2
    assert edges[("A", "C")]["n_txn_history"] == 1
    assert edges[("C", "A")]["currency"] == "Euro" and edges[("C", "A")]["txn_id"] == 5
