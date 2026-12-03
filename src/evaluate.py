"""Step 4 - score both approaches against the labels -> results/metrics.json.

Run:  python -m src.evaluate

This is the only place the unsupervised rings meet the labels.

Two kinds of ground truth come with the dataset:
  account labels   an account is "laundering" if any of its transfers in the window is labeled
  pattern file     HI-Small_Patterns.txt lists each laundering attempt (the true rings) with
                   its pattern type and its transfers

The headline numbers are from the TEST window (Sep 7 onward). The same ring metrics on the
TRAIN window are saved too, marked as the development window, because that is where the
detector's design was chosen.
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from src.baseline import SCORES_PATH
from src.features import SPLIT_DATE
from src.rings import FLAG_TOP_K, load_rings

PATTERNS_PATH = Path("data/raw/HI-Small_Patterns.txt")
METRICS_PATH = Path("results/metrics.json")
TOP_KS = [10, 25, 50, 100, 250]
TAIL_START = "2022-09-11"


def parse_patterns(path: Path = PATTERNS_PATH) -> list[dict]:
    """Read the generator's pattern file into a list of true rings.

    The file is blocks of transfer rows between BEGIN/END lines, e.g.
        BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
        2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
        END LAUNDERING ATTEMPT - FAN-OUT
    """
    patterns, current = [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("BEGIN LAUNDERING ATTEMPT - "):
            pattern_type = line.removeprefix("BEGIN LAUNDERING ATTEMPT - ").split(":")[0].strip()
            current = {"pattern": pattern_type, "accounts": set(), "transfers": []}
        elif line.startswith("END LAUNDERING ATTEMPT"):
            current["first_ts"] = min(t["ts"] for t in current["transfers"])
            current["last_ts"] = max(t["ts"] for t in current["transfers"])
            patterns.append(current)
            current = None
        elif current is not None and line.strip():
            f = line.split(",")
            current["transfers"].append({"ts": f[0].replace("/", "-"), "src": f[2], "dst": f[4]})
            current["accounts"].update([f[2], f[4]])
    return patterns


def patterns_in_window(patterns: list[dict], window: str) -> list[dict]:
    """True rings that happen entirely inside one window (rings that straddle the split are
    left out of the ring-level metric)."""
    if window == "train":
        return [p for p in patterns if p["last_ts"] < SPLIT_DATE]
    return [p for p in patterns if p["first_ts"] >= SPLIT_DATE]


def precision_recall(flagged: set, positives: set) -> dict:
    hits = len(flagged & positives)
    return {
        "flagged": len(flagged),
        "true_positives": hits,
        "precision": round(hits / len(flagged), 4) if flagged else 0.0,
        "recall": round(hits / len(positives), 4) if positives else 0.0,
    }


def pattern_is_detected(pattern_accounts: set, flagged_accounts: set) -> bool:
    """A true ring counts as detected when more than half of its accounts were flagged."""
    return len(pattern_accounts & flagged_accounts) > len(pattern_accounts) / 2


def ring_is_hit(ring_accounts: list, laundering_accounts: set) -> bool:
    """A flagged ring is a real find when at least half of its accounts are laundering accounts."""
    return sum(a in laundering_accounts for a in ring_accounts) >= len(ring_accounts) / 2


def true_pattern_for_ring(ring_accounts: list, patterns: list[dict]) -> str | None:
    """The generator's pattern type for a detected ring: the true ring it shares the most
    accounts with (at least 2), or None when it matches no true ring."""
    best, best_overlap = None, 1
    for pattern in patterns:
        overlap = len(pattern["accounts"].intersection(ring_accounts))
        if overlap > best_overlap:
            best, best_overlap = pattern["pattern"], overlap
    return best


def flagged_accounts(rings: list[dict]) -> set:
    return {a for r in rings if r["flagged"] for a in r["accounts"]}


def ring_metrics(rings: list[dict], laundering: set, patterns: list[dict]) -> dict:
    """How good the ranked ring list is, for one window."""
    flagged = flagged_accounts(rings)
    candidates = {a for r in rings for a in r["accounts"]}

    by_type = {}
    for pattern_type in sorted({p["pattern"] for p in patterns}):
        group = [p for p in patterns if p["pattern"] == pattern_type]
        detected = sum(pattern_is_detected(p["accounts"], flagged) for p in group)
        by_type[pattern_type] = {"true_rings": len(group), "detected": detected, "share": round(detected / len(group), 4)}
    detected_total = sum(v["detected"] for v in by_type.values())

    workload = {}
    for k in TOP_KS:
        top = rings[:k]
        workload[f"top_{k}"] = {
            "precision_majority_laundering": round(sum(ring_is_hit(r["accounts"], laundering) for r in top) / len(top), 4),
            "precision_any_laundering": round(sum(any(a in laundering for a in r["accounts"]) for r in top) / len(top), 4),
        }

    return {
        "candidate_rings": len(rings),
        "flagged_rings": sum(r["flagged"] for r in rings),
        "account_level": precision_recall(flagged, laundering),
        "ring_level": {
            "true_rings": len(patterns),
            "detected": detected_total,
            "share_detected": round(detected_total / len(patterns), 4),
            # ceiling: true rings mostly inside ANY candidate ring, flagged or not
            "share_found_as_candidate": round(sum(pattern_is_detected(p["accounts"], candidates) for p in patterns) / len(patterns), 4),
            "by_pattern": by_type,
        },
        "analyst_workload": workload,
    }


def compare_with_xgboost(rings: list[dict], xgb: pd.DataFrame) -> dict:
    """Account-level head-to-head on the test window.

    xgb has one row per test-window account: account, is_laundering, xgb_score.
    """
    laundering = set(xgb.loc[xgb["is_laundering"] == 1, "account"])
    ring_flagged = flagged_accounts(rings)

    # Account-level score from the rings: the best score of any ring the account is in.
    ring_score: dict = {}
    for ring in rings:
        for account in ring["accounts"]:
            ring_score[account] = max(ring_score.get(account, 0.0), ring["score"])
    ring_scores = xgb["account"].map(ring_score).fillna(0.0)

    # XGBoost at two operating points: its default 0.5 cut-off, and the same number of
    # flagged accounts as the ring detector ("same analyst budget").
    xgb_default = set(xgb.loc[xgb["xgb_score"] >= 0.5, "account"])
    xgb_budget = set(xgb.nlargest(len(ring_flagged), "xgb_score")["account"])

    def overlap(xgb_flagged: set) -> dict:
        return {
            "rings_catch_xgboost_misses": len((ring_flagged - xgb_flagged) & laundering),
            "xgboost_catches_rings_miss": len((xgb_flagged - ring_flagged) & laundering),
            "both_catch": len(ring_flagged & xgb_flagged & laundering),
            "neither_catches": len(laundering - ring_flagged - xgb_flagged),
        }

    return {
        "test_accounts": len(xgb),
        "laundering_accounts": len(laundering),
        "base_rate": round(len(laundering) / len(xgb), 5),
        "unsupervised_rings": {
            **precision_recall(ring_flagged, laundering),
            "pr_auc": round(float(average_precision_score(xgb["is_laundering"], ring_scores)), 4),
        },
        "xgboost_threshold_0.5": {
            **precision_recall(xgb_default, laundering),
            "pr_auc": round(float(average_precision_score(xgb["is_laundering"], xgb["xgb_score"])), 4),
        },
        "xgboost_same_budget": precision_recall(xgb_budget, laundering),
        "caught_by_one_missed_by_other": {
            "vs_xgboost_threshold_0.5": overlap(xgb_default),
            "vs_xgboost_same_budget": overlap(xgb_budget),
        },
    }


def main() -> None:
    patterns = parse_patterns()
    xgb = pd.read_parquet(SCORES_PATH)
    test_rings = load_rings("test")
    test_laundering = set(xgb.loc[xgb["is_laundering"] == 1, "account"])

    metrics = {
        "flag_top_k": FLAG_TOP_K,
        "test_window": {
            "scored_on": f"{SPLIT_DATE} onward (held out; scored once after the design was fixed)",
            **ring_metrics(test_rings, test_laundering, patterns_in_window(patterns, "test")),
            "versus_xgboost": compare_with_xgboost(test_rings, xgb),
        },
    }

    # The last days of the dataset (Sep 11 onward) hold very few transfers and most of them are
    # laundering, which makes them easier. Record how much of the result depends on those days.
    flagged = [r for r in test_rings if r["flagged"]]
    before_tail = [r for r in flagged if r["last_ts"] < TAIL_START]
    metrics["test_window"]["thin_tail_check"] = {
        "tail_starts": TAIL_START,
        "flagged_rings_entirely_before_tail": len(before_tail),
        "their_precision_majority_laundering": round(sum(ring_is_hit(r["accounts"], test_laundering) for r in before_tail) / len(before_tail), 4),
    }

    train_rings_file = Path("data/processed/rings_train.json")
    if train_rings_file.exists():
        labels = pd.read_parquet("data/processed/account_labels_train.parquet")
        train_laundering = set(labels.loc[labels["is_laundering"] == 1, "account"])
        metrics["development_window_train"] = {
            "scored_on": f"before {SPLIT_DATE} (the detector's design was chosen here, so these numbers are optimistic)",
            **ring_metrics(load_rings("train"), train_laundering, patterns_in_window(patterns, "train")),
        }

    spark_run = Path("results/spark_run.json")
    if spark_run.exists():
        metrics["spark_run"] = json.loads(spark_run.read_text())
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
