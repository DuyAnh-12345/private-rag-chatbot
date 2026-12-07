import json

import pytest

from evaluate import load_cases, run_cases, save_results, score_case, summarize_results
from rag import NO_ANSWER


CASES = [
    {
        "id": "manager",
        "question": "Who manages Atlas?",
        "should_refuse": False,
        "accepted_answers": ["Linh Tran"],
        "expected_sources": ["atlas.txt"],
    },
    {
        "id": "budget",
        "question": "What is the budget?",
        "should_refuse": True,
    },
]


def test_load_cases_validates_jsonl(tmp_path):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(case) for case in CASES), encoding="utf-8")
    assert load_cases(path) == CASES

    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        load_cases(path)

    path.write_text("\n".join(json.dumps(CASES[0]) for _ in range(2)), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_cases(path)


def test_score_case_checks_answer_source_and_refusal():
    assert score_case(CASES[0], "The manager is Linh Tran.", [("atlas.txt", 0, "text")]) == (
        True, True, None,
    )
    assert score_case(CASES[0], "Linh Tran", [("other.txt", 0, "text")]) == (
        True, False, None,
    )
    assert score_case(CASES[1], NO_ANSWER, []) == (True, None, True)
    assert score_case(CASES[1], NO_ANSWER, [("atlas.txt", 0, "text")]) == (
        False, None, False,
    )


def test_run_cases_compares_strategies_and_saves_results(tmp_path):
    calls = []

    def fake_answer(question, history, client, store, retrieval_strategy):
        calls.append((question, retrieval_strategy))
        if question == CASES[1]["question"]:
            return NO_ANSWER, []
        if retrieval_strategy == "mmr":
            return "Linh Tran", [("wrong.txt", 0, "text")]
        return "Linh Tran", [("atlas.txt", 0, "text")]

    results = run_cases(CASES, None, None, answer_function=fake_answer)
    assert len(results) == 4
    assert {strategy for _, strategy in calls} == {"similarity", "mmr"}
    summary = summarize_results(results)
    assert summary["similarity"]["answer_accuracy"] == 1
    assert summary["similarity"]["source_match_rate"] == 1
    assert summary["similarity"]["refusal_accuracy"] == 1
    assert summary["mmr"]["source_match_rate"] == 0
    csv_path, summary_path = save_results(results, summary, tmp_path)
    assert csv_path.exists()
    assert json.loads(summary_path.read_text(encoding="utf-8")) == summary


def test_run_cases_records_errors_as_failures():
    def failing_answer(question, history, client, store, retrieval_strategy):
        raise RuntimeError("model unavailable")

    results = run_cases(CASES, None, None, strategies=("similarity",), answer_function=failing_answer)
    summary = summarize_results(results)["similarity"]
    assert summary["errors"] == 2
    assert summary["answer_accuracy"] == 0
    assert summary["refusal_accuracy"] == 0
    assert summary["median_latency_seconds"] is None
