import csv

import pytest

from benchmark import prepare_review, read_csv, summarize_review, timed_task


def test_prepare_review_filters_strategy_and_preserves_evidence(tmp_path):
    results_path = tmp_path / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "strategy", "case_id", "question", "should_refuse", "response",
            "actual_sources", "retrieved_excerpts", "latency_seconds",
        ))
        writer.writeheader()
        for strategy in ("similarity", "mmr"):
            writer.writerow({
                "strategy": strategy, "case_id": "manager", "question": "Who manages Atlas?",
                "should_refuse": "False", "response": "Linh Tran", "actual_sources": "['atlas.txt']",
                "retrieved_excerpts": "Project manager: Linh Tran", "latency_seconds": "0.2",
            })

    review_path = prepare_review(results_path, "mmr")
    rows = read_csv(review_path)
    assert len(rows) == 1
    assert rows[0]["retrieved_excerpts"] == "Project manager: Linh Tran"
    assert rows[0]["human_correct"] == ""
    with pytest.raises(FileExistsError):
        prepare_review(results_path, "mmr")


def test_review_summary_requires_judgment_and_paired_times():
    rows = [
        {"case_id": "one", "should_refuse": "False", "human_correct": "yes",
         "citation_supported": "yes", "manual_seconds": "60", "app_seconds": "20"},
        {"case_id": "two", "should_refuse": "False", "human_correct": "yes",
         "citation_supported": "no", "manual_seconds": "", "app_seconds": ""},
        {"case_id": "three", "should_refuse": "True", "human_correct": "yes",
         "citation_supported": "", "manual_seconds": "", "app_seconds": ""},
    ]
    summary = summarize_review(rows)
    assert summary["human_answer_accuracy"] == 1
    assert summary["grounded_accuracy"] == pytest.approx(2 / 3)
    assert summary["citation_support_rate"] == 0.5
    assert summary["refusal_accuracy"] == 1
    assert summary["timed_pairs"] == 1
    assert summary["time_saved_percent"] == pytest.approx(100 * 40 / 60)

    rows[0]["app_seconds"] = ""
    with pytest.raises(ValueError, match="both times"):
        summarize_review(rows)
    rows[0]["app_seconds"] = "20"
    rows[1]["human_correct"] = ""
    with pytest.raises(ValueError, match="human_correct"):
        summarize_review(rows)


def test_timer_records_elapsed_time_without_overwriting(tmp_path):
    review_path = tmp_path / "review.csv"
    with review_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=(
            "case_id", "question", "should_refuse", "response", "actual_sources",
            "retrieved_excerpts", "model_latency_seconds", "human_correct",
            "citation_supported", "manual_seconds", "app_seconds",
        ))
        writer.writeheader()
        writer.writerow({"case_id": "one", "question": "Who manages Atlas?", "should_refuse": "False"})

    ticks = iter((10.0, 22.5))
    elapsed = timed_task(review_path, "one", "manual", input_function=lambda _: "", timer=lambda: next(ticks))
    assert elapsed == 12.5
    assert read_csv(review_path)[0]["manual_seconds"] == "12.500"
    with pytest.raises(ValueError, match="already recorded"):
        timed_task(review_path, "one", "manual")
