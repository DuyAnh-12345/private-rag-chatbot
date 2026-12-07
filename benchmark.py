import argparse
import csv
import json
import statistics
import time
from pathlib import Path


REVIEW_FIELDS = (
    "case_id", "question", "should_refuse", "response", "actual_sources",
    "retrieved_excerpts", "model_latency_seconds", "human_correct",
    "citation_supported", "manual_seconds", "app_seconds",
)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def prepare_review(results_path, strategy, output_path=None):
    results_path = Path(results_path)
    rows = [row for row in read_csv(results_path) if row["strategy"] == strategy]
    if not rows:
        raise ValueError(f"No results for strategy: {strategy}")
    output_path = Path(output_path) if output_path else results_path.with_name(
        f"{results_path.stem}-{strategy}-review.csv"
    )
    if output_path.exists():
        raise FileExistsError(f"Review file already exists: {output_path}")
    review_rows = [
        {
            "case_id": row["case_id"],
            "question": row["question"],
            "should_refuse": row["should_refuse"],
            "response": row["response"],
            "actual_sources": row["actual_sources"],
            "retrieved_excerpts": row.get("retrieved_excerpts", ""),
            "model_latency_seconds": row["latency_seconds"],
            "human_correct": "",
            "citation_supported": "",
            "manual_seconds": "",
            "app_seconds": "",
        }
        for row in rows
    ]
    write_csv(output_path, review_rows)
    return output_path


def timed_task(review_path, case_id, method, input_function=input, timer=time.perf_counter):
    if method not in {"manual", "app"}:
        raise ValueError("Method must be manual or app")
    review_path = Path(review_path)
    rows = read_csv(review_path)
    matches = [row for row in rows if row["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one row for case: {case_id}")
    row = matches[0]
    field = f"{method}_seconds"
    if row[field].strip():
        raise ValueError(f"{field} is already recorded for {case_id}")
    print(f"Question: {row['question']}")
    print("Find the answer and verify it against the document before stopping.")
    input_function("Press Enter to start: ")
    started = timer()
    input_function("Press Enter after you have a verified answer: ")
    elapsed = timer() - started
    row[field] = f"{elapsed:.3f}"
    write_csv(review_path, rows)
    return elapsed


def summarize_review(rows):
    if not rows:
        raise ValueError("Review file has no cases")
    if len({row["case_id"] for row in rows}) != len(rows):
        raise ValueError("Review file contains duplicate case IDs")
    for row in rows:
        if row["should_refuse"] not in {"True", "False"}:
            raise ValueError(f"Invalid should_refuse for {row['case_id']}")
        if row["human_correct"].strip().lower() not in {"yes", "no"}:
            raise ValueError(f"Mark human_correct yes/no for every case; missing: {row['case_id']}")
        if row["should_refuse"] == "False" and row["citation_supported"].strip().lower() not in {"yes", "no"}:
            raise ValueError(f"Mark citation_supported yes/no for {row['case_id']}")

    answerable = [row for row in rows if row["should_refuse"] == "False"]
    refusals = [row for row in rows if row["should_refuse"] == "True"]
    correct = lambda row: row["human_correct"].strip().lower() == "yes"
    supported = lambda row: row["citation_supported"].strip().lower() == "yes"
    paired = []
    for row in rows:
        manual_text = row["manual_seconds"].strip()
        app_text = row["app_seconds"].strip()
        if bool(manual_text) != bool(app_text):
            raise ValueError(f"Record both times or neither for {row['case_id']}")
        if manual_text:
            try:
                manual_seconds = float(manual_text)
                app_seconds = float(app_text)
            except ValueError as exc:
                raise ValueError(f"Invalid time for {row['case_id']}") from exc
            if not 0 < manual_seconds < float("inf") or not 0 < app_seconds < float("inf"):
                raise ValueError(f"Times must be positive and finite for {row['case_id']}")
            paired.append((manual_seconds, app_seconds))

    manual_total = sum(manual for manual, _ in paired)
    app_total = sum(app for _, app in paired)
    return {
        "reviewed_cases": len(rows),
        "human_answer_accuracy": sum(correct(row) for row in rows) / len(rows),
        "grounded_accuracy": sum(
            correct(row) and (row["should_refuse"] == "True" or supported(row))
            for row in rows
        ) / len(rows),
        "citation_support_rate": sum(supported(row) for row in answerable) / len(answerable) if answerable else None,
        "refusal_accuracy": sum(correct(row) for row in refusals) / len(refusals) if refusals else None,
        "timed_pairs": len(paired),
        "median_manual_seconds": statistics.median(manual for manual, _ in paired) if paired else None,
        "median_app_seconds": statistics.median(app for _, app in paired) if paired else None,
        "time_saved_percent": 100 * (manual_total - app_total) / manual_total if paired else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Human-review and timed RAG benchmark")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create a review CSV from evaluation results")
    prepare.add_argument("--results", required=True)
    prepare.add_argument("--strategy", choices=("similarity", "mmr"), required=True)
    prepare.add_argument("--output")
    timing = commands.add_parser("time", help="Time one manual or app task")
    timing.add_argument("--review", required=True)
    timing.add_argument("--case", required=True)
    timing.add_argument("--method", choices=("manual", "app"), required=True)
    report = commands.add_parser("report", help="Summarize a fully reviewed CSV")
    report.add_argument("--review", required=True)
    args = parser.parse_args()

    if args.command == "prepare":
        print(prepare_review(args.results, args.strategy, args.output))
    elif args.command == "time":
        print(f"Elapsed: {timed_task(args.review, args.case, args.method):.3f} seconds")
    else:
        print(json.dumps(summarize_review(read_csv(args.review)), indent=2))


if __name__ == "__main__":
    main()
