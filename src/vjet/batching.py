"""Sequence-length sorting, token-budget batching, and order restoration helpers."""

from collections.abc import Sequence

__all__ = ["length_sorted_indices", "token_budget_batches", "restore_order"]


def _validate_lengths(lengths: Sequence[int]) -> list[int]:
    values = list(lengths)
    for length in values:
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError(f"lengths must be positive integers, got {length!r}")
    return values


def _is_permutation_of_range(values: Sequence[int], n: int) -> bool:
    if len(values) != n:
        return False
    seen = [False] * n
    for value in values:
        if not isinstance(value, int) or isinstance(value, bool):
            return False
        if value < 0 or value >= n or seen[value]:
            return False
        seen[value] = True
    return True


def length_sorted_indices(lengths: Sequence[int], descending: bool = True) -> list[int]:
    """Return zero-based indices stably sorted by length (longest first by default)."""
    values = _validate_lengths(lengths)
    return sorted(range(len(values)), key=values.__getitem__, reverse=descending)


def token_budget_batches(
    lengths: Sequence[int],
    max_tokens: int,
    max_size: int,
    order: Sequence[int] | None = None,
) -> list[list[int]]:
    """Greedily pack indices in the given order under token and batch-size budgets."""
    values = _validate_lengths(lengths)
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        raise ValueError(f"max_tokens must be a positive integer, got {max_tokens!r}")
    if not isinstance(max_size, int) or isinstance(max_size, bool) or max_size < 1:
        raise ValueError(f"max_size must be a positive integer, got {max_size!r}")

    n = len(values)
    if any(length > max_tokens for length in values):
        raise ValueError("every length must be <= max_tokens")

    if order is None:
        indices = list(range(n))
    else:
        indices = list(order)
        if not _is_permutation_of_range(indices, n):
            raise ValueError("order must be a permutation of range(len(lengths))")

    batches: list[list[int]] = []
    current: list[int] = []
    current_tokens = 0
    for index in indices:
        length = values[index]
        if current and (current_tokens + length > max_tokens or len(current) + 1 > max_size):
            batches.append(current)
            current = []
            current_tokens = 0
        current.append(index)
        current_tokens += length

    if current:
        batches.append(current)
    return batches


def restore_order(items: Sequence, indices: Sequence[int]) -> list:
    """Return a new list ``out`` with ``out[indices[j]] = items[j]`` for every ``j``."""
    n = len(items)
    if len(indices) != n or not _is_permutation_of_range(indices, n):
        raise ValueError("indices must be a permutation of range(len(items))")
    out: list = [None] * n
    for item, index in zip(items, indices):
        out[index] = item
    return out
