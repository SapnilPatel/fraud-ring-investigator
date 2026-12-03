"""Step 4: the metric math, on cases small enough to check by hand."""
import pandas as pd

from src.evaluate import (compare_with_xgboost, parse_patterns, pattern_is_detected, precision_recall,
                          ring_is_hit, ring_metrics, true_pattern_for_ring)

PATTERN_FILE = """BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 3-degree Fan-Out
2022/09/08 00:06,021,A,012,B,100.00,Euro,100.00,Euro,ACH,1
2022/09/08 04:33,021,A,020,C,200.00,Euro,200.00,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT

BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 3 hops
2022/09/02 01:00,01,X,02,Y,5.00,US Dollar,5.00,US Dollar,ACH,1
2022/09/03 01:00,02,Y,01,X,5.00,US Dollar,5.00,US Dollar,ACH,1
END LAUNDERING ATTEMPT - CYCLE
"""


def ring(accounts, rank, score, flagged=True):
    return {"accounts": accounts, "rank": rank, "score": score, "flagged": flagged}


def test_parse_patterns(tmp_path):
    path = tmp_path / "patterns.txt"
    path.write_text(PATTERN_FILE)
    fan_out, cycle = parse_patterns(path)
    assert fan_out["pattern"] == "FAN-OUT" and fan_out["accounts"] == {"A", "B", "C"}
    assert cycle["pattern"] == "CYCLE" and cycle["first_ts"] == "2022-09-02 01:00"


def test_precision_recall():
    assert precision_recall({"a", "b", "c", "d"}, {"a", "b", "z"}) == {"flagged": 4, "true_positives": 2, "precision": 0.5, "recall": 0.6667}
    assert precision_recall(set(), {"a"})["precision"] == 0.0


def test_pattern_needs_more_than_half_its_accounts_flagged():
    assert pattern_is_detected({"a", "b", "c"}, {"a", "b"})
    assert not pattern_is_detected({"a", "b", "c", "d"}, {"a", "b"})  # exactly half is not enough


def test_ring_is_hit_when_at_least_half_is_laundering():
    assert ring_is_hit(["a", "b", "c", "d"], {"a", "b"})
    assert not ring_is_hit(["a", "b", "c"], {"a"})


def test_true_pattern_needs_two_shared_accounts():
    patterns = [{"pattern": "CYCLE", "accounts": {"a", "b", "c"}}, {"pattern": "FAN-IN", "accounts": {"c", "x"}}]
    assert true_pattern_for_ring(["a", "b", "q"], patterns) == "CYCLE"
    assert true_pattern_for_ring(["c", "q"], patterns) is None


def test_ring_metrics():
    rings = [ring(["a", "b", "c"], 1, 0.9), ring(["d", "e", "f"], 2, 0.8), ring(["g", "h", "i"], 3, 0.1, flagged=False)]
    patterns = [{"pattern": "CYCLE", "accounts": {"a", "b", "c"}}, {"pattern": "CYCLE", "accounts": {"g", "h", "z"}}]
    metrics = ring_metrics(rings, laundering={"a", "b", "c", "g", "h", "z"}, patterns=patterns)
    assert metrics["account_level"] == {"flagged": 6, "true_positives": 3, "precision": 0.5, "recall": 0.5}
    assert metrics["ring_level"]["share_detected"] == 0.5          # the second true ring was not flagged
    assert metrics["ring_level"]["share_found_as_candidate"] == 1.0  # but it was a candidate
    assert metrics["analyst_workload"]["top_10"]["precision_majority_laundering"] == round(2 / 3, 4)


def test_what_each_approach_catches():
    rings = [ring(["a", "b", "n1"], 1, 0.9)]
    xgb = pd.DataFrame({
        "account": ["a", "b", "c", "n1", "n2", "n3"],
        "is_laundering": [1, 1, 1, 0, 0, 0],
        "xgb_score": [0.9, 0.1, 0.8, 0.2, 0.7, 0.0],
    })
    result = compare_with_xgboost(rings, xgb)
    assert result["unsupervised_rings"]["precision"] == round(2 / 3, 4)
    assert result["xgboost_threshold_0.5"]["true_positives"] == 2  # a and c; n2 is a false alarm
    assert result["caught_by_one_missed_by_other"]["vs_xgboost_threshold_0.5"] == {
        "rings_catch_xgboost_misses": 1,  # b
        "xgboost_catches_rings_miss": 1,  # c
        "both_catch": 1,                  # a
        "neither_catches": 0,
    }
