"""Step 2a - the account-to-account transfer graph and the candidate rings inside it.

Accounts are nodes; an edge src -> dst means src sent money to dst in the time window.
Nothing in this file reads a label.

Two ideas turn a 500,000-account graph into a short list of candidate rings:

1. One-off transfers. Most pairs of accounts that transact do so again and again (rent,
   payroll, a regular supplier). A pair with exactly one transfer in the whole dataset has no
   ongoing relationship. Laundering needs hops between accounts like that.

2. Currency hops. A normal account works in one currency. When one account's one-off
   transfers are in different currencies, those transfers are linked. Chains of linked
   transfers pull together the accounts that pass value along while switching currency.
"""
from itertools import chain, combinations

import networkx as nx
import pandas as pd

MIN_RING_SIZE = 3    # a ring needs at least three accounts
MAX_GROUP_SIZE = 30  # connected groups larger than this are split with Louvain


def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    """Directed graph with one edge per sender -> receiver pair. Edge attributes come from the
    Spark edge table: n_txn, n_txn_history, total_usd, first_ts, last_ts, txn_id, currency,
    payment_format."""
    return nx.from_pandas_edgelist(edges, "src", "dst", edge_attr=True, create_using=nx.DiGraph)


def one_off_graph(graph: nx.DiGraph) -> nx.DiGraph:
    """Keep only the edges where the pair has a single transfer in the whole dataset."""
    keep = [(u, v) for u, v, n in graph.edges(data="n_txn_history") if n == 1]
    return graph.edge_subgraph(keep).copy()


def currency_hop_links(one_off: nx.DiGraph) -> nx.Graph:
    """Graph whose NODES are one-off transfers. Two transfers are linked when they share an
    account and are in different currencies."""
    links = nx.Graph()
    for account in one_off:
        transfers = [
            (currency, (u, v))
            for u, v, currency in chain(one_off.in_edges(account, data="currency"), one_off.out_edges(account, data="currency"))
        ]
        for (currency_a, transfer_a), (currency_b, transfer_b) in combinations(transfers, 2):
            if currency_a != currency_b:
                links.add_edge(transfer_a, transfer_b)
    return links


def candidate_rings(one_off: nx.DiGraph, seed: int = 42) -> list[nx.DiGraph]:
    """Each candidate ring is a set of one-off transfers connected through currency hops,
    returned as a small directed graph of accounts.

    A group with more than MAX_GROUP_SIZE accounts is usually several rings joined through one
    busy account, so it is split into communities with Louvain. Rings with fewer than
    MIN_RING_SIZE accounts are dropped.
    """
    rings = []
    for linked_transfers in nx.connected_components(currency_hop_links(one_off)):
        group = one_off.edge_subgraph(linked_transfers)
        if group.number_of_nodes() <= MAX_GROUP_SIZE:
            pieces = [group]
        else:
            # Louvain depends on node order, so build the graph in sorted order (same result every run).
            undirected = nx.Graph()
            undirected.add_nodes_from(sorted(group.nodes()))
            undirected.add_edges_from(sorted(group.edges()))
            communities = nx.community.louvain_communities(undirected, seed=seed)
            pieces = [group.subgraph(c) for c in communities]
        rings.extend(p for p in pieces if p.number_of_nodes() >= MIN_RING_SIZE and p.number_of_edges() >= 2)
    return rings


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
