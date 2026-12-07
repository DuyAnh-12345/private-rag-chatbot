import pytest

from retrieval import mmr_select


def candidate(chunk_id, embedding, distance=0.1):
    return {
        "id": chunk_id,
        "document": f"Text {chunk_id}",
        "metadata": {"source": "notes.txt"},
        "distance": distance,
        "embedding": embedding,
    }


def test_mmr_balances_relevance_and_diversity():
    candidates = [
        candidate("best", [1, 0]),
        candidate("duplicate", [1, 0], 0.01),
        candidate("different", [0.6, 0.8], 0.4),
    ]

    assert [item["id"] for item in mmr_select([1, 0], candidates, 2)] == ["best", "different"]
    assert [item["id"] for item in mmr_select([1, 0], candidates, 2, lambda_mult=1)] == ["best", "duplicate"]
    assert candidates[1]["embedding"] == [1, 0]


def test_zero_vectors_and_empty_inputs():
    candidates = [candidate("zero", [0, 0]), candidate("match", [1, 0])]

    assert [item["id"] for item in mmr_select([0, 0], candidates, 3)] == ["match", "zero"]
    assert mmr_select([1, 0], [], 2) == []
    assert mmr_select([1, 0], candidates, 0) == []


def test_ties_are_deterministic_across_input_order():
    first = candidate("z", [1, 0])
    second = candidate("a", [1, 0])

    for candidates in ([first, second], [second, first]):
        assert [item["id"] for item in mmr_select([1, 0], candidates, 2)] == ["a", "z"]


def test_invalid_lambda_and_embedding_dimensions():
    with pytest.raises(ValueError, match="lambda_mult"):
        mmr_select([1], [candidate("a", [1])], 1, lambda_mult=1.1)
    with pytest.raises(ValueError, match="dimension"):
        mmr_select([1], [candidate("a", [1, 0])], 1)
