"""Step 6 - Streamlit demo: ranked rings -> pick one -> graph view + the agent's case report.

Run:  streamlit run src/app.py

Reads only the small JSON files in results/, so it works without the raw data or Spark.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parent.parent / "results"


@st.cache_data
def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def ring_graph(case: dict) -> str:
    """The ring as a Graphviz DOT string: accounts are nodes, transfers are arrows."""
    lines = ["digraph {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#eef2f7", fontname="Helvetica", fontsize=10];',
             'edge [fontname="Helvetica", fontsize=9, color="#555555"];']
    for t in case["transfers"]:
        label = f"{t['transfer_id'].split('-')[1]}: {t['amount']:,.0f} {t['currency']}"
        lines.append(f'"{t["from_account"]}" -> "{t["to_account"]}" [label="{label}"];')
    return "\n".join(lines + ["}"])


def plain(text: str) -> str:
    """Escape the characters Streamlit's markdown would read as formatting (~ strikethrough, $ math)."""
    return text.replace("~", "\\~").replace("$", "\\$")


st.set_page_config(page_title="Fraud-Ring Investigator", layout="wide")
cases, metrics = load("case_files.json"), load("metrics.json")
reports = {r["ring_id"]: r for r in (load("case_reports.json") or [])}
if cases is None:
    st.error("results/case_files.json is missing. Run the pipeline first (see the README).")
    st.stop()

st.title("Fraud-Ring Investigator")
st.caption("Unsupervised laundering-ring detection on IBM's synthetic AML transactions, with an LLM agent that writes the case report. Synthetic data, not real bank records.")

if metrics:
    test = metrics["test_window"]
    a, b, c, d = st.columns(4)
    a.metric("True rings detected (no labels)", f"{test['ring_level']['share_detected']:.0%}")
    b.metric("Flagged accounts that are laundering", f"{test['account_level']['precision']:.0%}")
    c.metric("Top-100 rings that are real", f"{test['analyst_workload']['top_100']['precision_majority_laundering']:.0%}")
    d.metric("Laundering accounts XGBoost missed", test["versus_xgboost"]["caught_by_one_missed_by_other"]["vs_xgboost_threshold_0.5"]["rings_catch_xgboost_misses"])

# Sidebar: the ranked list an analyst works through.
ranked = sorted(cases.values(), key=lambda c: c["rank"])
only_reported = st.sidebar.checkbox("Only rings with a case report", value=bool(reports))
choices = [c for c in ranked if not only_reported or c["ring_id"] in reports]
ring_id = st.sidebar.radio(
    "Flagged rings, highest risk first",
    [c["ring_id"] for c in choices],
    format_func=lambda r: f"{r}  ·  score {cases[r]['score']:.2f}  ·  {cases[r]['n_accounts']} accounts",
)
case = cases[ring_id]

st.subheader(f"Ring {ring_id}  (rank {case['rank']} of {len(ranked)} flagged)")
a, b, c, d, e = st.columns(5)
a.metric("Risk score", f"{case['score']:.2f}")
b.metric("Accounts", case["n_accounts"])
c.metric("Transfers", case["n_transfers"])
d.metric("Currencies", case["n_currencies"])
e.metric("Total moved (USD)", f"${case['total_usd']:,.0f}")
st.caption(f"Score = average of material ({case['material']:.2f}: share of transfers of $1,000 or more) and rarity ({case['rarity']:.2f}: how small its HDBSCAN cluster is). "
           f"Active {case['first_ts']} to {case['last_ts']}.")

left, right = st.columns([3, 2])
with left:
    st.markdown("**Transfer graph**")
    st.graphviz_chart(ring_graph(case), width="stretch")
    st.markdown("**Transfers**")
    st.dataframe(pd.DataFrame(case["transfers"]).drop(columns="txn_id"), hide_index=True, width="stretch")
    outliers = [{"account": a, "unusual feature": k, "where it sits": v} for a, p in case["account_profiles"].items() for k, v in p["outliers"].items()]
    if outliers:
        st.markdown("**Account features that stand out**")
        st.dataframe(pd.DataFrame(outliers), hide_index=True, width="stretch")

with right:
    st.markdown("**Case report (LLM investigator)**")
    result = reports.get(ring_id)
    if result is None:
        st.info("No case report yet for this ring. Run `python -m src.investigator run <K>` to investigate more rings.")
    elif not result["valid"]:
        st.warning(f"The agent did not file a valid report: {result.get('problems')}")
    else:
        report = result["report"]
        st.markdown(f"Pattern: **{report['pattern']}**  \nRisk level: **{report['risk_level']}**")
        st.markdown(f"**Summary.** {plain(report['summary'])}")
        st.markdown(f"**Evidence.** {plain(report['evidence'])}")
        st.markdown("Cited transfers: " + ", ".join(f"`{t}`" for t in report["evidence_transfer_ids"]))
        st.markdown(f"**Recommended action.** {plain(report['recommended_action'])}")
        st.caption(f"Written by {result['backend']} after calling: {', '.join(result['tool_calls'])}")
        truth = result.get("true_pattern")
        st.caption(f"Ground truth from the data generator: {truth or 'this ring matches no labeled laundering attempt'}. Fixed-rule label: {case['rule_pattern']}.")
