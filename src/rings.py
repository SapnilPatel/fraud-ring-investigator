"""Step 2b - unsupervised ring detection: candidate rings + HDBSCAN + a risk score per ring.

Run:  python -m src.rings          (test window)
      python -m src.rings train    (development window)

NO LABELS ARE READ ANYWHERE IN THIS FILE. It only loads the Spark edge table.

How a ring is found and ranked:
  1. graph.py builds the candidate rings: one-off transfers chained through currency hops.
  2. Each ring is described by a few numbers (size, currencies, typical amount, speed, shape).
  3. HDBSCAN clusters the rings on those numbers. Most candidates are everyday activity and
     pile into a few big clusters. A ring in a small cluster, or in no cluster at all, is
     unusual. rarity = 1 - (its cluster's size / the biggest cluster's size).
  4. risk score = average of two parts, each 0 to 1:
       material  share of the ring's transfers that are $1,000 or more
       rarity    from step 3
  5. Rings are ranked by score and the top FLAG_TOP_K are flagged for an analyst.

The design choices here (currency-hop linking, the two score parts, FLAG_TOP_K) were picked
by checking candidates against labels on the TRAIN window only. The test window was then
scored once. See the README for the full story, including the first design that failed.
"""
import json
import sys
from pathlib import Path

import hdbscan
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.graph import build_graph, candidate_rings, describe_shape, one_off_graph, rule_based_pattern

DATA_DIR = Path("data/processed")
FLAG_TOP_K = 250          # rings sent to an analyst
MATERIAL_USD = 1000.0     # a transfer of at least this much counts as material

# The numbers HDBSCAN clusters rings on. Counts are log-scaled before clustering.
RING_VECTOR = ["n_accounts", "n_currencies", "n_formats", "log_median_usd", "speed", "max_fan_out", "max_fan_in", "pass_through_accounts"]
LOG_SCALED = ["n_accounts", "max_fan_out", "max_fan_in", "pass_through_accounts"]


def describe_ring(ring: nx.DiGraph) -> dict:
    """Everything known about one candidate ring, measured from its one-off transfers."""
    transfers = [data for _, _, data in ring.edges(data=True)]
    amounts = np.array([t["total_usd"] for t in transfers])
    first, last = min(t["first_ts"] for t in transfers), max(t["first_ts"] for t in transfers)
    span_hours = (last - first).total_seconds() / 3600
    shape = describe_shape(ring)
    return {
        "accounts": sorted(ring.nodes()),
        "txn_ids": sorted(int(t["txn_id"]) for t in transfers),
        "n_accounts": ring.number_of_nodes(),
        "n_transfers": len(transfers),
        "n_currencies": len({t["currency"] for t in transfers}),
        "n_formats": len({t["payment_format"] for t in transfers}),
        "total_usd": round(float(amounts.sum()), 2),
        "median_usd": round(float(np.median(amounts)), 2),
        "log_median_usd": float(np.log10(np.median(amounts) + 1)),
        "first_ts": str(first),
        "last_ts": str(last),
        "span_hours": round(span_hours, 2),
        "speed": 1.0 / (1.0 + span_hours / 24.0),  # 1.0 = all in the same minute, 0.5 = over one day
        **shape,
        "rule_pattern": rule_based_pattern(shape),
        "material": float(np.mean(amounts >= MATERIAL_USD)),
    }


def cluster_rarity(rings: pd.DataFrame) -> np.ndarray:
    """HDBSCAN over the ring vectors -> rarity in [0, 1] for each ring.

    0 = the ring sits in the biggest cluster (the most common kind of candidate).
    1 = HDBSCAN could not place it in any cluster (noise), so it is unlike the rest.
    """
    vectors = rings[RING_VECTOR].astype(float).copy()
    vectors[LOG_SCALED] = np.log1p(vectors[LOG_SCALED])
    labels = hdbscan.HDBSCAN(min_cluster_size=30, min_samples=5).fit_predict(StandardScaler().fit_transform(vectors))
    cluster_sizes = pd.Series(labels[labels >= 0]).value_counts()
    if cluster_sizes.empty:  # too few rings to form any cluster
        return np.ones(len(rings))
    return np.array([1.0 if c == -1 else 1.0 - cluster_sizes[c] / cluster_sizes.max() for c in labels])


def detect_rings(edges: pd.DataFrame) -> list[dict]:
    """Full unsupervised pipeline: Spark edge table in, ranked list of rings out."""
    one_off = one_off_graph(build_graph(edges))
    table = pd.DataFrame([describe_ring(ring) for ring in candidate_rings(one_off)])
    # Fixed row order (by transfer ids), so clustering and tie-breaks are the same on every run.
    table["tie_break"] = table["txn_ids"].map(str)
    table = table.sort_values("tie_break").reset_index(drop=True)
    table["rarity"] = cluster_rarity(table)
    table["score"] = ((table["material"] + table["rarity"]) / 2).round(4)
    # Ties are broken by the first account id, then by the ring's transfer ids.
    table["first_account"] = table["accounts"].str[0]
    table = table.sort_values(["score", "first_account", "tie_break"], ascending=[False, True, True]).drop(columns=["first_account", "tie_break"])
    table["rank"] = range(1, len(table) + 1)
    table["ring_id"] = [f"R{rank:04d}" for rank in table["rank"]]
    table["flagged"] = table["rank"] <= FLAG_TOP_K
    return table.to_dict("records")


def rings_path(window: str = "test") -> Path:
    return DATA_DIR / f"rings_{window}.json"


def load_rings(window: str = "test") -> list[dict]:
    return json.loads(rings_path(window).read_text())


def main(window: str = "test") -> None:
    rings = detect_rings(pd.read_parquet(DATA_DIR / f"edges_{window}.parquet"))
    rings_path(window).write_text(json.dumps(rings))
    flagged = [r for r in rings if r["flagged"]]
    print(f"[{window}] candidate rings: {len(rings)}   flagged: {len(flagged)}")
    print("accounts in flagged rings:", len({a for r in flagged for a in r["accounts"]}))
    print("flagged rings by rule-based pattern:", pd.Series([r["rule_pattern"] for r in flagged]).value_counts().to_dict())
    for ring in rings[:5]:
        print(ring["ring_id"], ring["score"], ring["rule_pattern"], ring["n_accounts"], "accounts", ring["n_currencies"], "currencies")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
