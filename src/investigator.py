"""Step 5 - LLM investigator agent: writes a case report for each flagged ring.

Run:  python -m src.investigator build          make the case files (results/case_files.json)
      python -m src.investigator run 50          investigate the top 50 flagged rings and score
                                                 the pattern labels against ground truth

The agent does not get the data pasted into its prompt. It gets three tools that look things
up in the case files, and a fourth tool it must call to file its report:

    get_ring_overview(ring_id)        size, currencies, timing, who sends to whom how often
    get_ring_transfers(ring_id)       every transfer in the ring, each with a transfer_id
    get_account_profile(account_id)   the account's Spark features and which are outliers
    submit_case_report(...)           pattern, risk level, evidence transfer_ids, report text

Two interchangeable backends: Claude (needs ANTHROPIC_API_KEY in .env) and a local model
through Ollama (free). The case files hold no labels, so the agent never sees the answer.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from src.features import FEATURE_COLUMNS
from src.rings import DATA_DIR, load_rings

CASE_FILES_PATH = Path("results/case_files.json")
REPORTS_PATH = Path("results/case_reports.json")
AGENT_EVAL_PATH = Path("results/agent_eval.json")

PATTERNS = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM", "BIPARTITE", "STACK"]
RISK_LEVELS = ["low", "medium", "high"]
MAX_STEPS = 8  # model turns allowed per ring

SYSTEM_PROMPT = """You are a fraud analyst investigating a group of bank accounts ("a ring") that an \
unsupervised detector flagged for possible money laundering. Use the tools to look at the ring's \
transfers and accounts, decide which laundering pattern the transfers form, then file a case report \
by calling submit_case_report. Always read the transfers before you decide.

The eight patterns:
- FAN-OUT: one account sends to several different accounts.
- FAN-IN: several different accounts send to one account.
- GATHER-SCATTER: several accounts send to one hub account, and that same hub then sends to several others.
- SCATTER-GATHER: one source sends to several middle accounts, which all send on to the same final account.
- CYCLE: money moves along a chain of accounts and comes back to the account it started from.
- RANDOM: money hops along a chain of accounts, one to the next, and does not come back to the start.
- BIPARTITE: a set of sender accounts pays a set of receiver accounts directly; nobody both receives and sends.
- STACK: like BIPARTITE with an extra layer: senders pay middle accounts, and the middle accounts pay a third set.

Rules for the report:
- evidence_transfer_ids must be transfer_id values returned by get_ring_transfers for this ring. Cite the \
transfers that show the pattern.
- The summary, evidence and recommended_action are read by a human analyst: plain sentences, specific \
account ids and amounts, no speculation beyond the data."""

REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "enum": PATTERNS},
        "risk_level": {"type": "string", "enum": RISK_LEVELS},
        "evidence_transfer_ids": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string", "description": "2-3 sentences: what this ring did."},
        "evidence": {"type": "string", "description": "Why the cited transfers show the pattern."},
        "recommended_action": {"type": "string", "description": "What the analyst should do next."},
    },
    "required": ["pattern", "risk_level", "evidence_transfer_ids", "summary", "evidence", "recommended_action"],
    "additionalProperties": False,
}


def _lookup_schema(argument: str) -> dict:
    return {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument], "additionalProperties": False}


TOOLS = [
    {"name": "get_ring_overview", "description": "Summary of one ring: accounts, currencies, timing, risk score, and how many accounts each account sends to and receives from inside the ring.", "input_schema": _lookup_schema("ring_id")},
    {"name": "get_ring_transfers", "description": "Every transfer inside the ring, in time order, each with a transfer_id to cite as evidence.", "input_schema": _lookup_schema("ring_id")},
    {"name": "get_account_profile", "description": "One account's overall behaviour in this period and which of its features are unusual compared with all accounts.", "input_schema": _lookup_schema("account_id")},
    {"name": "submit_case_report", "description": "File the final case report. Call this exactly once, after reading the transfers.", "input_schema": REPORT_SCHEMA},
]


# ----------------------------------------------------------------------------- case files

def build_case_files(window: str = "test") -> dict:
    """Bundle everything the agent and the demo app need for the flagged rings into one small
    JSON file: ring facts, the ring's transfers, and a profile of each account. No labels."""
    rings = [r for r in load_rings(window) if r["flagged"]]
    wanted_txns = {t for r in rings for t in r["txn_ids"]}
    columns = ["txn_id", "ts", "from_account", "to_account", "amount_paid", "payment_currency", "amount_usd", "payment_format"]
    txns = pd.read_parquet(DATA_DIR / "transactions.parquet", columns=columns)
    txns = txns[txns["txn_id"].isin(wanted_txns)].set_index("txn_id")

    features = pd.read_parquet(DATA_DIR / f"account_features_{window}.parquet").set_index("account")
    percentiles = features[FEATURE_COLUMNS].rank(pct=True)  # where each account sits among all accounts

    cases = {}
    for ring in rings:
        rows = txns.loc[ring["txn_ids"]].sort_values("ts")
        transfers = [
            {
                "transfer_id": f"{ring['ring_id']}-T{i:02d}",
                "txn_id": int(txn_id),
                "time": str(row.ts),
                "from_account": row.from_account,
                "to_account": row.to_account,
                "amount": round(row.amount_paid, 2),
                "currency": row.payment_currency,
                "amount_usd": round(row.amount_usd, 2),
                "payment_format": row.payment_format,
            }
            for i, (txn_id, row) in enumerate(rows.iterrows(), start=1)
        ]
        accounts = {}
        for account in ring["accounts"]:
            pct = percentiles.loc[account]
            accounts[account] = {
                "features": {k: round(float(v), 3) for k, v in features.loc[account, FEATURE_COLUMNS].items()},
                # features where this account is in the top 5% of all accounts
                "outliers": {k: f"top {max(1, round((1 - p) * 100))}%" for k, p in pct.items() if p >= 0.95 and features.at[account, k] > 0},
            }
        keep = ["ring_id", "rank", "score", "material", "rarity", "n_accounts", "n_transfers", "n_currencies", "n_formats",
                "total_usd", "median_usd", "first_ts", "last_ts", "span_hours", "rule_pattern", "accounts"]
        cases[ring["ring_id"]] = {**{k: ring[k] for k in keep}, "transfers": transfers, "account_profiles": accounts}
    CASE_FILES_PATH.write_text(json.dumps(cases, indent=1))
    return cases


def load_case_files() -> dict:
    return json.loads(CASE_FILES_PATH.read_text())


# ----------------------------------------------------------------------------- tools

def run_tool(name: str, arguments: dict, cases: dict) -> dict:
    """Execute one of the three lookup tools against the case files."""
    if name in ("get_ring_overview", "get_ring_transfers"):
        case = cases.get(arguments.get("ring_id", ""))
        if case is None:
            return {"error": f"unknown ring_id {arguments.get('ring_id')!r}"}
        if name == "get_ring_transfers":
            return {"transfers": [{k: v for k, v in t.items() if k != "txn_id"} for t in case["transfers"]]}
        sends_to, receives_from = {}, {}
        for t in case["transfers"]:
            sends_to.setdefault(t["from_account"], set()).add(t["to_account"])
            receives_from.setdefault(t["to_account"], set()).add(t["from_account"])
        return {
            **{k: case[k] for k in ("ring_id", "score", "n_accounts", "n_transfers", "n_currencies", "total_usd", "first_ts", "last_ts", "span_hours")},
            "accounts": [
                {"account_id": a, "sends_to_n_accounts": len(sends_to.get(a, ())), "receives_from_n_accounts": len(receives_from.get(a, ()))}
                for a in case["accounts"]
            ],
        }
    if name == "get_account_profile":
        for case in cases.values():
            profile = case["account_profiles"].get(arguments.get("account_id", ""))
            if profile is not None:
                return profile
        return {"error": f"unknown account_id {arguments.get('account_id')!r}"}
    return {"error": f"unknown tool {name!r}"}


def validate_report(report: dict, case: dict) -> list[str]:
    """Check a filed report. Returns a list of problems; an empty list means it is valid."""
    problems = []
    if report.get("pattern") not in PATTERNS:
        problems.append(f"pattern must be one of {PATTERNS}")
    if report.get("risk_level") not in RISK_LEVELS:
        problems.append(f"risk_level must be one of {RISK_LEVELS}")
    evidence = report.get("evidence_transfer_ids")
    real_ids = {t["transfer_id"] for t in case["transfers"]}
    if not isinstance(evidence, list) or not evidence:
        problems.append("evidence_transfer_ids must be a non-empty list")
    else:
        made_up = [e for e in evidence if e not in real_ids]
        if made_up:
            problems.append(f"these evidence_transfer_ids are not transfers of this ring: {made_up}")
    for field in ("summary", "evidence", "recommended_action"):
        if not isinstance(report.get(field), str) or not report[field].strip():
            problems.append(f"{field} must be non-empty text")
    return problems


# ----------------------------------------------------------------------------- backends
# Each backend keeps its own message history in its own API format and exposes three methods:
#   start(system, user)     begin a conversation
#   step()                  ask the model for its next move -> list of (call_id, tool_name, arguments)
#   add_results(results)    give the model the tool results: list of (call_id, tool_name, result_text)
#   nudge(text)             add a plain user message

class ClaudeBackend:
    def __init__(self, model: str = "claude-opus-5-5"):
        import anthropic

        self.name = f"claude:{model}"
        self.model = model
        self.client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY, or an `ant auth login` sign-in
        # strict=True makes the API guarantee the report matches REPORT_SCHEMA
        self.tools = [{**tool, "strict": True} if tool["name"] == "submit_case_report" else tool for tool in TOOLS]

    def start(self, system: str, user: str) -> None:
        self.system = system
        self.messages = [{"role": "user", "content": user}]

    def step(self) -> list[tuple]:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system,
            tools=self.tools,
            messages=self.messages,
            output_config={"effort": "medium"},
            # if the model's safety filter declines a request, retry it on a fallback model
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("the model declined this request")
        self.messages.append({"role": "assistant", "content": response.content})
        return [(block.id, block.name, block.input) for block in response.content if block.type == "tool_use"]

    def add_results(self, results: list[tuple]) -> None:
        self.messages.append(
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": text} for call_id, _, text in results]}
        )

    def nudge(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class OllamaBackend:
    """Local model through Ollama. Small local models are unreliable at filling in a long
    tool call, so this backend gives the model only the three lookup tools. Once the model
    stops asking for new lookups, it is asked for the report using Ollama's structured output
    (the reply is constrained to REPORT_SCHEMA), which is handed back as a submit_case_report call."""

    def __init__(self, model: str = "llama3.2:3b-instruct-q4_K_M", host: str = "http://localhost:11434"):
        self.name = f"ollama:{model}"
        self.model = model
        self.url = f"{host}/api/chat"
        self.tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in TOOLS
            if t["name"] != "submit_case_report"
        ]

    def _chat(self, **extra) -> dict:
        body = {"model": self.model, "messages": self.messages, "stream": False, "options": {"temperature": 0, "num_ctx": 8192}, **extra}
        response = requests.post(self.url, json=body, timeout=600)
        response.raise_for_status()
        return response.json()["message"]

    def start(self, system: str, user: str) -> None:
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.lookups_seen = set()

    def step(self) -> list[tuple]:
        message = self._chat(tools=self.tools)
        calls = [(call["function"]["name"], call["function"]["arguments"]) for call in message.get("tool_calls") or []]
        new_lookups = [c for c in calls if json.dumps(c, sort_keys=True) not in self.lookups_seen]
        if new_lookups:
            self.lookups_seen.update(json.dumps(c, sort_keys=True) for c in new_lookups)
            self.messages.append(message)
            return [(str(i), name, arguments) for i, (name, arguments) in enumerate(new_lookups)]
        # No new lookups: ask for the report, constrained to the schema.
        self.messages.append({"role": "user", "content": "Now file the case report as JSON. Cite transfer_id values exactly as get_ring_transfers returned them."})
        report = self._chat(format=REPORT_SCHEMA)
        self.messages.append(report)
        return [("report", "submit_case_report", json.loads(report["content"]))]

    def add_results(self, results: list[tuple]) -> None:
        for call_id, tool_name, text in results:
            if call_id == "report":  # a rejected report: explain why as a user message
                self.messages.append({"role": "user", "content": f"The report was rejected: {text}"})
            else:
                self.messages.append({"role": "tool", "tool_name": tool_name, "content": text})

    def nudge(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


def make_backend():
    """Claude when an API key is available (or INVESTIGATOR_BACKEND=claude), otherwise Ollama."""
    load_dotenv()
    choice = os.environ.get("INVESTIGATOR_BACKEND") or ("claude" if os.environ.get("ANTHROPIC_API_KEY") else "ollama")
    if choice == "claude":
        return ClaudeBackend(os.environ.get("CLAUDE_MODEL", "claude-opus-5-5"))
    return OllamaBackend(os.environ.get("OLLAMA_MODEL", "llama3.2:3b-instruct-q4_K_M"))


# ----------------------------------------------------------------------------- the agent loop

def investigate(ring_id: str, backend, cases: dict) -> dict:
    """Run the agent on one ring. Returns the report plus a record of what the agent did."""
    case = cases[ring_id]
    backend.start(SYSTEM_PROMPT, f"Investigate ring {ring_id} and file a case report.")
    tool_calls_made, problems = [], ["the agent never called submit_case_report"]

    for _ in range(MAX_STEPS):
        calls = backend.step()
        if not calls:
            backend.nudge("Use the tools. When you have read the transfers, call submit_case_report.")
            continue
        results = []
        for call_id, name, arguments in calls:
            tool_calls_made.append(name)
            if name == "submit_case_report":
                problems = validate_report(arguments, case)
                if not problems:
                    return {"ring_id": ring_id, "valid": True, "report": arguments, "tool_calls": tool_calls_made, "backend": backend.name}
                # Tell the agent what was wrong so it can fix the report and file again.
                results.append((call_id, name, json.dumps({"rejected": problems})))
            else:
                results.append((call_id, name, json.dumps(run_tool(name, arguments, cases))))
        backend.add_results(results)

    return {"ring_id": ring_id, "valid": False, "problems": problems, "report": None, "tool_calls": tool_calls_made, "backend": backend.name}


# ----------------------------------------------------------------------------- evaluation

def score_pattern_labels(results: list[dict], truth: dict, cases: dict) -> dict:
    """Compare the agent's pattern label with the generator's true pattern.

    truth maps ring_id -> true pattern type, or None when the ring matches no true ring.
    Only rings with a true pattern are scored. An invalid or missing report counts as wrong.
    The fixed-rule label from graph.py is scored on the same rings as a baseline.
    """
    scored = [r for r in results if truth.get(r["ring_id"])]
    agent_correct = sum(bool(r["report"]) and r["report"]["pattern"] == truth[r["ring_id"]] for r in scored)
    rule_correct = sum(cases[r["ring_id"]]["rule_pattern"] == truth[r["ring_id"]] for r in scored)
    used_data_tools = sum("get_ring_transfers" in r["tool_calls"] for r in results)
    return {
        "rings_investigated": len(results),
        "valid_reports": sum(r["valid"] for r in results),
        "reports_that_read_the_transfers": used_data_tools,
        "rings_with_a_true_pattern": len(scored),
        "agent_pattern_correct": agent_correct,
        "agent_pattern_accuracy": round(agent_correct / len(scored), 4) if scored else None,
        "rule_baseline_correct": rule_correct,
        "rule_baseline_accuracy": round(rule_correct / len(scored), 4) if scored else None,
    }


def run(top_k: int) -> None:
    from src.evaluate import parse_patterns, true_pattern_for_ring  # labels are only touched here

    cases = load_case_files()
    backend = make_backend()
    ring_ids = sorted(cases, key=lambda r: cases[r]["rank"])[:top_k]
    patterns = parse_patterns()
    truth = {r: true_pattern_for_ring(cases[r]["accounts"], patterns) for r in ring_ids}

    results = []
    for i, ring_id in enumerate(ring_ids, start=1):
        try:
            result = investigate(ring_id, backend, cases)
        except Exception as error:  # one failed ring should not stop the batch
            result = {"ring_id": ring_id, "valid": False, "problems": [str(error)], "report": None, "tool_calls": [], "backend": backend.name}
        result["true_pattern"] = truth[ring_id]
        results.append(result)
        label = result["report"]["pattern"] if result["report"] else "NO VALID REPORT"
        print(f"[{i}/{len(ring_ids)}] {ring_id}: agent={label}  truth={truth[ring_id]}  rule={cases[ring_id]['rule_pattern']}", flush=True)

    summary = {"backend": backend.name, **score_pattern_labels(results, truth, cases)}
    REPORTS_PATH.write_text(json.dumps(results, indent=1))
    AGENT_EVAL_PATH.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    if command == "build":
        print(f"wrote {len(build_case_files())} case files to {CASE_FILES_PATH}")
    else:
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
