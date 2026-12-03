"""Step 5: the agent's tools, report checks and scoring, using a scripted fake model."""
from src.investigator import PATTERNS, REPORT_SCHEMA, investigate, run_tool, score_pattern_labels, validate_report

CASES = {
    "R0001": {
        "ring_id": "R0001", "rank": 1, "score": 0.9, "n_accounts": 3, "n_transfers": 2, "n_currencies": 2,
        "total_usd": 9000.0, "first_ts": "2022-09-07 00:00:00", "last_ts": "2022-09-07 05:00:00", "span_hours": 5.0,
        "rule_pattern": "FAN-OUT", "accounts": ["A", "B", "C"],
        "transfers": [
            {"transfer_id": "R0001-T01", "txn_id": 11, "time": "2022-09-07 00:00:00", "from_account": "A", "to_account": "B", "amount": 4000.0, "currency": "US Dollar", "amount_usd": 4000.0, "payment_format": "ACH"},
            {"transfer_id": "R0001-T02", "txn_id": 12, "time": "2022-09-07 05:00:00", "from_account": "A", "to_account": "C", "amount": 4200.0, "currency": "Euro", "amount_usd": 5000.0, "payment_format": "ACH"},
        ],
        "account_profiles": {"A": {"features": {"n_txn": 9}, "outliers": {"n_currencies": "top 2%"}}},
    }
}
GOOD_REPORT = {"pattern": "FAN-OUT", "risk_level": "high", "evidence_transfer_ids": ["R0001-T01", "R0001-T02"],
               "summary": "A paid B and C.", "evidence": "Two one-off transfers from A.", "recommended_action": "Review A."}


class ScriptedBackend:
    """Stands in for the LLM: replays a fixed list of tool calls, one list per turn."""
    name = "scripted"

    def __init__(self, turns):
        self.turns, self.results_seen = list(turns), []

    def start(self, system, user): pass
    def step(self): return self.turns.pop(0) if self.turns else []
    def add_results(self, results): self.results_seen.append(results)
    def nudge(self, text): pass


def test_tools_return_ring_data_without_internal_ids():
    transfers = run_tool("get_ring_transfers", {"ring_id": "R0001"}, CASES)["transfers"]
    assert [t["transfer_id"] for t in transfers] == ["R0001-T01", "R0001-T02"] and "txn_id" not in transfers[0]
    overview = run_tool("get_ring_overview", {"ring_id": "R0001"}, CASES)
    assert overview["accounts"][0] == {"account_id": "A", "sends_to_n_accounts": 2, "receives_from_n_accounts": 0}
    assert run_tool("get_account_profile", {"account_id": "A"}, CASES)["outliers"] == {"n_currencies": "top 2%"}
    assert "error" in run_tool("get_ring_overview", {"ring_id": "R9999"}, CASES)


def test_report_schema_lists_every_pattern():
    assert REPORT_SCHEMA["properties"]["pattern"]["enum"] == PATTERNS and len(PATTERNS) == 8


def test_valid_report_passes():
    assert validate_report(GOOD_REPORT, CASES["R0001"]) == []


def test_report_with_made_up_evidence_or_bad_fields_is_rejected():
    problems = validate_report({**GOOD_REPORT, "evidence_transfer_ids": ["R0001-T01", "R0001-T99"]}, CASES["R0001"])
    assert len(problems) == 1 and "R0001-T99" in problems[0]
    assert len(validate_report({"pattern": "PONZI", "risk_level": "extreme", "evidence_transfer_ids": [], "summary": " "}, CASES["R0001"])) == 6


def test_agent_loop_runs_tools_then_accepts_the_report():
    backend = ScriptedBackend([[("1", "get_ring_transfers", {"ring_id": "R0001"})], [("2", "submit_case_report", GOOD_REPORT)]])
    result = investigate("R0001", backend, CASES)
    assert result["valid"] and result["report"]["pattern"] == "FAN-OUT"
    assert result["tool_calls"] == ["get_ring_transfers", "submit_case_report"]
    assert "R0001-T01" in backend.results_seen[0][0][2]  # the tool result was passed back to the model


def test_agent_gets_a_second_chance_after_a_rejected_report():
    bad = {**GOOD_REPORT, "evidence_transfer_ids": ["T-1"]}
    backend = ScriptedBackend([[("1", "submit_case_report", bad)], [("2", "submit_case_report", GOOD_REPORT)]])
    assert investigate("R0001", backend, CASES)["valid"]
    assert "rejected" in backend.results_seen[0][0][2]


def test_agent_that_never_reports_is_marked_invalid():
    result = investigate("R0001", ScriptedBackend([]), CASES)
    assert not result["valid"] and result["report"] is None


def test_pattern_accuracy_counts_invalid_reports_as_wrong():
    results = [
        {"ring_id": "R0001", "valid": True, "report": GOOD_REPORT, "tool_calls": ["get_ring_transfers"]},
        {"ring_id": "R0002", "valid": False, "report": None, "tool_calls": []},
        {"ring_id": "R0003", "valid": True, "report": {**GOOD_REPORT, "pattern": "CYCLE"}, "tool_calls": ["get_ring_transfers"]},
    ]
    cases = {"R0001": {"rule_pattern": "FAN-OUT"}, "R0002": {"rule_pattern": "CYCLE"}, "R0003": {"rule_pattern": "STACK"}}
    truth = {"R0001": "FAN-OUT", "R0002": "CYCLE", "R0003": None}  # R0003 matches no true ring, so it is not scored
    summary = score_pattern_labels(results, truth, cases)
    assert summary["rings_with_a_true_pattern"] == 2
    assert summary["agent_pattern_accuracy"] == 0.5 and summary["rule_baseline_accuracy"] == 1.0
