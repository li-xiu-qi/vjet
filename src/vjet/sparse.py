"""Sparse embedding weight aggregation and scoring utilities (stdlib only)."""

from collections.abc import Collection, Mapping, Sequence


def aggregate_sparse(
    token_ids: Sequence[Sequence[int]],
    weights: Sequence[Sequence[float]],
    unused_ids: Collection[int] = (),
) -> list[dict[int, float]]:
    """Aggregate per-document token weights by maximum, skipping unused/non-positive ids.

    Raises ValueError on outer/inner length mismatches or any NaN weight.
    """
    if len(token_ids) != len(weights):
        raise ValueError("token_ids and weights must have the same outer length")

    unused = set(unused_ids)
    results: list[dict[int, float]] = []
    for ids_row, weights_row in zip(token_ids, weights):
        if len(ids_row) != len(weights_row):
            raise ValueError("token_ids and weights rows must have the same inner length")

        aggregated: dict[int, float] = {}
        for token_id, w in zip(ids_row, weights_row):
            if w != w:
                raise ValueError("weights must not contain NaN")
            if token_id in unused or w <= 0:
                continue
            if token_id not in aggregated or w > aggregated[token_id]:
                aggregated[token_id] = w
        results.append({k: aggregated[k] for k in sorted(aggregated)})
    return results


def map_token_ids(
    sparse_weights: Sequence[Mapping[int, float]],
    vocab: Mapping[int, str],
) -> list[dict[str, float]]:
    """Map token id keys to vocabulary strings, keeping positive weights in vocab."""
    mapped: list[dict[str, float]] = []
    for weights in sparse_weights:
        row: dict[str, float] = {}
        for token_id in sorted(weights):
            w = weights[token_id]
            if token_id in vocab and w > 0:
                row[vocab[token_id]] = w
        mapped.append(row)
    return mapped


def sparse_dot(query: Mapping[int, float], doc: Mapping[int, float]) -> float:
    """Compute the dot product of two sparse vectors over their shared keys."""
    total = 0.0
    for k, q in query.items():
        if k in doc:
            total += q * doc[k]
    return total
