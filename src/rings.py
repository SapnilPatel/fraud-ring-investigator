"""Step 2b - unsupervised ring detection: graph groups + HDBSCAN + a risk score per ring.

Run:  python -m src.rings

NO LABELS ARE READ ANYWHERE IN THIS FILE. It only loads the feature table and the edge table.

How a ring is found:
  1. graph.py finds groups of accounts tied together by one-off transfers.
  2. HDBSCAN clusters every account's behaviour features. Its outlier score says how far an
     account sits from any dense group of similar accounts (0 = typical, 1 = very unusual).
  3. Each group gets a risk score, the plain average of four parts that are each 0 to 1:
       shape    which laundering shape the transfers make (cycle scores highest)
       unusual  mean HDBSCAN outlier score of the member accounts
       speed    how tightly the one-off transfers are packed in time
       size     number of accounts (capped at 10)
  4. Rings are ranked by that score. The top of the list is what an analyst would review.
"""
import json
from pathlib import Path

import hdbscan
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_COLUMNS
from src.graph import EDGES_PATH, build_graph, candidate_groups, describe_shape, one_off_graph, rule_based_pattern

FEATURES_PATH = Path("data/processed/account_features_test.parquet")
RINGS_PATH = Path("data/processed/rings.json")
FLAG_TOP_K = 500  # rings an analyst team reviews; set before any metric was looked at


def account_outlier_scores(features: pd.DataFrame, accounts: set) -> pd.Series:
    """HDBSCAN outlier score (GLOSH, 0 to 1) for the given accounts.

    Features are log-scaled (counts and amounts are heavy-tailed) and standardised first.
    Only the accounts that appear in candidate groups are clustered, to keep it fast.
    """
    subset = features[features["account"].isin(accounts)]
    scaled = StandardScaler().fit_transform(np.log1p(subset[FEATURE_COLUMNS].clip(lower=0)))
    clusterer = hdbscan.HDBSCAN(min_cluster_size=50, min_samples=10, core_dist_n_jobs=1).fit(scaled)
    scores = np.nan_to_num(clusterer.outlier_scores_, nan=0.0)
    return pd.Series(scores, index=subset["account"].values)


def shape_score(shape: dict) -> float:
    """Fixed scores per shape: the harder a shape is to explain innocently, the higher."""
    if shape["cycle_accounts"] >= 2:
        return 1.0
    if shape["scatter_gather"] or shape["gather_scatter"]:
        return 0.75
    if max(shape["max_fan_out"], shape["max_fan_in"]) >= 3:
        return 0.5
    if shape["pass_through_accounts"] >= 1:
        return 0.25
    return 0.0


def score_ring(ring: nx.DiGraph, outlier: pd.Series) -> dict:
    """Describe and score one candidate ring (a subgraph of one-off transfers)."""
    shape = describe_shape(ring)
    first = min(t for _, _, t in ring.edges(data="first_ts"))
    last = max(t for _, _, t in ring.edges(data="last_ts"))
    span_hours = (last - first).total_seconds() / 3600
    parts = {
        "shape": shape_score(shape),
        "unusual": float(np.mean([outlier.get(a, 0.0) for a in ring])),
        "speed": 1.0 / (1.0 + span_hours / 24.0),  # 1.0 = all in the same minute, 0.5 = over one day
        "size": min(ring.number_of_nodes(), 10) / 10.0,
    }
    return {
        "accounts": sorted(ring.nodes()),
        "n_accounts": ring.number_of_nodes(),
        "n_transfers": ring.number_of_edges(),
        "total_usd": round(float(sum(usd for _, _, usd in ring.edges(data="total_usd"))), 2),
        "first_ts": str(first),
        "last_ts": str(last),
        "span_hours": round(span_hours, 2),
        **shape,
        "rule_pattern": rule_based_pattern(shape),
        "score_parts": {k: round(v, 4) for k, v in parts.items()},
        "score": round(sum(parts.values()) / len(parts), 4),
    }


def detect_rings(edges: pd.DataFrame, features: pd.DataFrame) -> list[dict]:
    """Full unsupervised pipeline: edges + features in, ranked list of rings out."""
    one_off = one_off_graph(build_graph(edges))
    groups = candidate_groups(one_off)
    outlier = account_outlier_scores(features, set().union(*groups))
    rings = [score_ring(one_off.subgraph(group), outlier) for group in groups]
    # Ties are broken by the first account id so the ranking is the same on every run.
    rings.sort(key=lambda r: (-r["score"], r["accounts"][0]))
    for rank, ring in enumerate(rings, start=1):
        ring["ring_id"] = f"R{rank:05d}"
        ring["rank"] = rank
        ring["flagged"] = rank <= FLAG_TOP_K
    return rings


def load_rings(path: Path = RINGS_PATH) -> list[dict]:
    return json.loads(Path(path).read_text())


def main() -> None:
    rings = detect_rings(pd.read_parquet(EDGES_PATH), pd.read_parquet(FEATURES_PATH))
    RINGS_PATH.write_text(json.dumps(rings))
    flagged = [r for r in rings if r["flagged"]]
    print(f"candidate rings: {len(rings)}   flagged (top {FLAG_TOP_K}): {len(flagged)}")
    print("accounts in flagged rings:", len({a for r in flagged for a in r["accounts"]}))
    print("flagged rings by rule-based pattern:", pd.Series([r["rule_pattern"] for r in flagged]).value_counts().to_dict())
    for ring in rings[:5]:
        print(ring["ring_id"], ring["score"], ring["rule_pattern"], ring["n_accounts"], "accounts", ring["score_parts"])


if __name__ == "__main__":
    main()
