"""Pure-Python maximum marginal relevance selection for Chroma candidates."""

from math import sqrt


def _cosine(left, right):
    if len(left) != len(right):
        raise ValueError("Embeddings must have the same dimension")
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def mmr_select(query_embedding, candidates, top_k, lambda_mult=0.5):
    """Return up to top_k candidate dictionaries in MMR order.

    Each candidate has ``id``, ``document``, ``metadata``, ``distance``, and
    ``embedding``. Cosine similarity determines relevance and redundancy;
    Chroma distance is retained but not scored because its metric can vary.
    Equal scores are resolved by candidate id, then original input order.
    """
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1")
    if top_k <= 0 or not candidates:
        return []

    query = tuple(query_embedding)
    vectors = [tuple(candidate["embedding"]) for candidate in candidates]
    relevance = [_cosine(query, vector) for vector in vectors]
    remaining = set(range(len(candidates)))
    selected = []

    while remaining and len(selected) < top_k:
        def ranking(index):
            if selected:
                redundancy = max(_cosine(vectors[index], vectors[chosen]) for chosen in selected)
                score = lambda_mult * relevance[index] - (1 - lambda_mult) * redundancy
            else:
                score = relevance[index]
            return -score, str(candidates[index]["id"]), index

        best = min(remaining, key=ranking)
        selected.append(best)
        remaining.remove(best)

    return [candidates[index] for index in selected]
