from pathlib import Path

from evaluate import load_cases


def test_practice_dataset_has_sources_and_refusals():
    eval_dir = Path(__file__).resolve().parents[1] / "evals"
    cases = load_cases(eval_dir / "evaluation_cases.jsonl")

    assert len(cases) == 36
    assert sum(case["should_refuse"] for case in cases) == 8
    assert {source for case in cases for source in case.get("expected_sources", [])} == {
        "orion_release.md", "harbor_onboarding.txt", "pine_support.csv", "cedar_policy.html",
    }
    for case in cases:
        for source in case.get("expected_sources", []):
            assert (eval_dir / source).is_file()
