"""Step 2: candidate rings, shapes and the risk score."""
import networkx as nx
import pandas as pd

from src.graph import build_graph, candidate_rings, describe_shape, one_off_graph, rule_based_pattern
from src.rings import cluster_rarity, describe_ring, detect_rings
from tests.conftest import edge


def shape_of(*pairs):
    return describe_shape(nx.DiGraph(list(pairs)))


def test_one_off_graph_drops_repeat_relationships():
    edges = pd.DataFrame([edge("A", "B", history=1), edge("B", "C", history=12)])
    assert list(one_off_graph(build_graph(edges)).edges()) == [("A", "B")]


def test_currency_hop_links_transfers_into_one_ring():
    # A -> B in dollars, B -> C in euros: B switches currency, so the two transfers form a ring.
    # X -> Y -> Z all in dollars: no currency hop, so no ring.
    edges = pd.DataFrame([
        edge("A", "B", "US Dollar"), edge("B", "C", "Euro"),
        edge("X", "Y", "US Dollar"), edge("Y", "Z", "US Dollar"),
    ])
    rings = candidate_rings(one_off_graph(build_graph(edges)))
    assert [sorted(r.nodes()) for r in rings] == [["A", "B", "C"]]


def test_shapes_are_recognised():
    assert rule_based_pattern(shape_of(("A", "B"), ("B", "C"), ("C", "A"))) == "CYCLE"
    assert rule_based_pattern(shape_of(("S", "M1"), ("S", "M2"), ("M1", "T"), ("M2", "T"))) == "SCATTER-GATHER"
    assert rule_based_pattern(shape_of(("A", "H"), ("B", "H"), ("H", "C"), ("H", "D"))) == "GATHER-SCATTER"
    assert rule_based_pattern(shape_of(("S", "A"), ("S", "B"), ("S", "C"))) == "FAN-OUT"
    assert rule_based_pattern(shape_of(("A", "T"), ("B", "T"), ("C", "T"))) == "FAN-IN"
    assert rule_based_pattern(shape_of(("A", "B"), ("B", "C"))) == "STACK"
    assert rule_based_pattern(shape_of(("A", "C"), ("B", "D"), ("A", "D"))) == "BIPARTITE"


def test_describe_ring_measures_amounts_and_speed():
    edges = pd.DataFrame([edge("A", "B", "US Dollar", usd=5000, hour=0, txn_id=7), edge("B", "C", "Euro", usd=200, hour=24, txn_id=9)])
    ring = describe_ring(one_off_graph(build_graph(edges)))
    assert ring["accounts"] == ["A", "B", "C"] and ring["txn_ids"] == [7, 9]
    assert ring["n_currencies"] == 2
    assert ring["material"] == 0.5        # one of the two transfers is $1,000 or more
    assert ring["span_hours"] == 24 and ring["speed"] == 0.5


def test_rarity_is_zero_in_the_biggest_cluster_and_one_for_noise():
    common = {"n_accounts": 3, "n_currencies": 2, "n_formats": 1, "log_median_usd": 2.0, "speed": 0.5,
              "max_fan_out": 1, "max_fan_in": 1, "pass_through_accounts": 1}
    less_common = {**common, "n_accounts": 6, "log_median_usd": 3.0, "max_fan_out": 4}
    odd = {**common, "n_accounts": 25, "n_currencies": 9, "log_median_usd": 6.0, "max_fan_out": 12}
    rarity = cluster_rarity(pd.DataFrame([common] * 60 + [less_common] * 30 + [odd]))
    assert rarity[0] == 0.0     # biggest cluster
    assert rarity[60] == 0.5    # a cluster half the size of the biggest
    assert rarity[-1] == 1.0    # fits no cluster


def test_detect_rings_ranks_material_rings_first_and_reads_no_labels():
    rows = []
    for i in range(40):  # 40 small-change rings and one large one
        rows += [edge(f"a{i}", f"b{i}", "US Dollar", usd=20, txn_id=2 * i), edge(f"b{i}", f"c{i}", "Euro", usd=20, txn_id=2 * i + 1)]
    rows += [edge("BIG1", "BIG2", "US Dollar", usd=9000, txn_id=900), edge("BIG2", "BIG3", "Yen", usd=9000, txn_id=901)]
    edges = pd.DataFrame(rows)
    assert "is_laundering" not in edges.columns
    rings = detect_rings(edges)
    assert len(rings) == 41
    assert rings[0]["accounts"] == ["BIG1", "BIG2", "BIG3"] and rings[0]["ring_id"] == "R0001"
    assert rings[0]["score"] > rings[1]["score"]
