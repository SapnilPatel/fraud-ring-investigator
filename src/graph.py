"""Step 2a - the account-to-account transfer graph and the shapes inside it.

Accounts are nodes; an edge src -> dst means src sent money to dst in the test window.
Nothing in this file reads a label.

The key idea: most pairs of accounts that transact do so again and again (rent, payroll, a
regular supplier). A pair with exactly one transfer in the whole dataset has no ongoing
relationship. Laundering needs many such one-off hops between accounts, so the candidate rings
are the groups of accounts that are tied together by one-off transfers.
"""
from pathlib import Path

import networkx as nx
import pandas as pd

EDGES_PATH = Path("data/processed/edges_test.parquet")
MIN_RING_SIZE = 3   # a ring needs at least three accounts
MAX_GROUP_SIZE = 30  # connected groups larger than this are split with Louvain


def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """Directed graph with one edge per sender -> receiver pair (attributes: n_txn,
    n_txn_history, total_usd, first_ts, last_ts)."""
    return nx.from_pandas_edgelist(edges, "src", "dst", edge_attr=True, create_using=nx.DiGraph)


def one_off_graph(graph: nx.DiGraph) -> nx.DiGraph:
    """Keep only the edges where the pair has a single transfer in the whole dataset."""
    keep = [(u, v) for u, v, n in graph.edges(data="n_txn_history") if n == 1]
    return graph.edge_subgraph(keep).copy()


def candidate_groups(one_off: nx.DiGraph, seed: int = 42) -> list[set]:
    """Groups of accounts connected through one-off transfers.

    Start from connected components (ignoring edge direction). A component bigger than
    MAX_GROUP_SIZE is usually several groups joined through a busy account, so it is split
    into communities with Louvain. Groups smaller than MIN_RING_SIZE are dropped.
    """
    groups = []
    for component in nx.connected_components(one_off.to_undirected(as_view=True)):
        if len(component) < MIN_RING_SIZE:
            continue
        if len(component) <= MAX_GROUP_SIZE:
            groups.append(set(component))
            continue
        undirected = one_off.subgraph(component).to_undirected()
        for community in nx.community.louvain_communities(undirected, seed=seed):
            if len(community) >= MIN_RING_SIZE:
                groups.append(set(community))
    return groups


def describe_shape(ring: nx.DiGraph) -> dict:
    """Measure the laundering shapes inside one ring's subgraph.

    cycle            money comes back to an account it left (A -> B -> C -> A)
    fan-out / fan-in one account sends to many / receives from many
    scatter-gather   one source reaches the same destination through 2+ different middlemen
    gather-scatter   one account collects from 2+ accounts and pays out to 2+ accounts
    pass-through     accounts that both receive and send (the hops of a chain)
    """
    out_degree, in_degree = dict(ring.out_degree()), dict(ring.in_degree())

    # A directed cycle exists exactly when some strongly connected component has 2+ accounts.
    cycle_accounts = sum(len(c) for c in nx.strongly_connected_components(ring) if len(c) > 1)

    scatter_gather = False
    for source in ring:
        middlemen_per_destination: dict = {}
        for middle in ring.successors(source):
            for destination in ring.successors(middle):
                if destination != source:
                    middlemen_per_destination[destination] = middlemen_per_destination.get(destination, 0) + 1
        if any(count >= 2 for count in middlemen_per_destination.values()):
            scatter_gather = True
            break

    return {
        "cycle_accounts": cycle_accounts,
        "max_fan_out": max(out_degree.values()),
        "max_fan_in": max(in_degree.values()),
        "scatter_gather": scatter_gather,
        "gather_scatter": any(in_degree[a] >= 2 and out_degree[a] >= 2 for a in ring),
        "pass_through_accounts": sum(1 for a in ring if in_degree[a] >= 1 and out_degree[a] >= 1),
    }


def rule_based_pattern(shape: dict) -> str:
    """Name the pattern from the shape alone, with fixed rules.

    This is the simple baseline that the LLM investigator's pattern label is compared against.
    """
    if shape["cycle_accounts"] >= 2:
        return "CYCLE"
    if shape["scatter_gather"]:
        return "SCATTER-GATHER"
    if shape["gather_scatter"]:
        return "GATHER-SCATTER"
    if shape["max_fan_out"] >= 3 and shape["max_fan_out"] >= shape["max_fan_in"]:
        return "FAN-OUT"
    if shape["max_fan_in"] >= 3:
        return "FAN-IN"
    if shape["pass_through_accounts"] >= 1:
        return "STACK"
    return "BIPARTITE"
