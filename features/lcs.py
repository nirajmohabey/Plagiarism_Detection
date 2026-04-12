from __future__ import annotations

from typing import List, Sequence


def lcs_length(a: Sequence[int], b: Sequence[int]) -> int:
    """Longest common subsequence length — dynamic programming, O(len(a)*len(b))."""
    if not a or not b:
        return 0
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev, curr = curr, prev
    return prev[m]


def normalized_lcs_score(a: Sequence[int], b: Sequence[int], mode: str = "max_length") -> float:
    """Map LCS to [0, 1]. mode=max_length uses |LCS|/max(|a|,|b|)."""
    if not a or not b:
        return 0.0
    a = [int(x) for x in a]
    b = [int(x) for x in b]
    lc = lcs_length(a, b)
    if mode == "max_length":
        denom = max(len(a), len(b))
    elif mode == "min_length":
        denom = min(len(a), len(b))
    elif mode == "product_sqrt":
        denom = max(1, int((len(a) * len(b)) ** 0.5))
    else:
        raise ValueError(f"Unknown normalize mode: {mode}")
    return float(lc / denom) if denom else 0.0
