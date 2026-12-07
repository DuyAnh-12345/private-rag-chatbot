import argparse
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from rag import NO_ANSWER, answer, check_ollama, collection


STRATEGIES = ("similarity", "mmr")


def load_cases(path):
    cases = []
    seen_ids = set()
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number}: invalid JSON") from exc
            if not isinstance(case, dict):
                raise ValueError(f"Line {line_number}: each case must be a JSON object")
            case_id = case.get("id")
            if not isinstance(case_id, str) or not case_id.strip() or case_id in seen_ids:
                raise ValueError(f"Line {line_number}: id must be unique and nonempty")
            if not isinstance(case.get("question"), str) or not case["question"].strip():
                raise ValueError(f"Line {line_number}: question must be nonempty")
            if type(case.get("should_refuse")) is not bool:
                raise ValueError(f"Line {line_number}: should_refuse must be true or false")
            if not case["should_refuse"]:
                for field in ("accepted_answers", "expected_sources"):
                    values = case.get(field)
                    if not isinstance(values, list) or not values or not all(
                        isinstance(value, str) and value.strip() for value in values
                    ):
                        raise ValueError(f"Line {line_number}: {field} must be a nonempty list of strings")
            history = case.get("history", [])
            if not isinstance(history, list) or not all(
                isinstance(message, dict)
                and message.get("role") in {"user", "assistant"}
                and isinstance(message.get("content"), str)
                for message in history
            ):
                raise ValueError(f"Line {line_number}: invalid history")
            seen_ids.add(case_id)
            cases.append(case)
    if not cases:
        raise ValueError("The evaluation file contains no cases")
    return cases


def score_case(case, response, sources):
    source_names = [source[0] for source in sources]
    if case["should_refuse"]:
        refusal_correct = response.strip() == NO_ANSWER and not source_names
        return refusal_correct, None, refusal_correct

    normalized_response = " ".join(response.casefold().split())
    answer_correct = any(
        " ".join(expected.casefold().split()) in normalized_response
        for expected in case["accepted_answers"]
    )
    source_correct = bool(set(case["expected_sources"]) & set(source_names))
    return answer_correct, source_correct, None


def run_cases(cases, client, store, strategies=STRATEGIES, answer_function=answer):
    results = []
    for strategy in strategies:
        for case in cases:
            started = time.perf_counter()
            response = ""
            sources = []
            error = ""
            try:
                response, sources = answer_function(
                    case["question"], case.get("history"), client, store,
                    retrieval_strategy=strategy,
                )
            except Exception as exc:
                error = str(exc)
            latency = time.perf_counter() - started
            answer_correct, source_correct, refusal_correct = score_case(case, response, sources)
            results.append({
                "strategy": strategy,
                "case_id": case["id"],
                "question": case["question"],
                "should_refuse": case["should_refuse"],
                "accepted_answers": case.get("accepted_answers", []),
                "expected_sources": case.get("expected_sources", []),
                "response": response,
                "actual_sources": [source[0] for source in sources],
                "retrieved_excerpts": [
                    {"filename": name, "page": page, "excerpt": excerpt}
                    for name, page, excerpt in sources
                ],
                "answer_correct": answer_correct and not error,
                "source_correct": source_correct if not error else False,
                "refusal_correct": refusal_correct and not error if case["should_refuse"] else None,
                "latency_seconds": round(latency, 3),
                "error": error,
            })
    return results


def summarize_results(results):
    summary = {}
    for strategy in dict.fromkeys(result["strategy"] for result in results):
        rows = [result for result in results if result["strategy"] == strategy]
        answerable = [row for row in rows if not row["should_refuse"]]
        refusals = [row for row in rows if row["should_refuse"]]
        successful = [row["latency_seconds"] for row in rows if not row["error"]]
        summary[strategy] = {
            "cases": len(rows),
            "errors": sum(bool(row["error"]) for row in rows),
            "answer_accuracy": sum(row["answer_correct"] for row in rows) / len(rows),
            "source_match_rate": (
                sum(row["source_correct"] for row in answerable) / len(answerable)
                if answerable else None
            ),
            "refusal_accuracy": (
                sum(row["refusal_correct"] for row in refusals) / len(refusals)
                if refusals else None
            ),
            "median_latency_seconds": statistics.median(successful) if successful else None,
        }
    return summary


def save_results(results, summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    csv_path = output_dir / f"{run_id}-results.csv"
    summary_path = output_dir / f"{run_id}-summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        for result in results:
            writer.writerow(result)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path, summary_path


def main():
    parser = argparse.ArgumentParser(description="Evaluate the indexed RAG chatbot")
    parser.add_argument("--cases", required=True, help="JSONL file of annotated questions")
    parser.add_argument("--strategy", choices=(*STRATEGIES, "both"), default="both")
    parser.add_argument("--output-dir", default="data/evaluations")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    strategies = STRATEGIES if args.strategy == "both" else (args.strategy,)
    results = run_cases(cases, check_ollama(), collection(), strategies)
    summary = summarize_results(results)
    csv_path, summary_path = save_results(results, summary, args.output_dir)
    print(json.dumps(summary, indent=2))
    print(f"Detailed results: {csv_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
