"""Edit distances.

* ``levenshtein``            - classic unit-cost distance (used by the baseline).
* ``weighted_damerau``       - optimal-string-alignment distance with insertion,
  deletion, substitution and adjacent transposition.  Costs are lowered for the
  mistakes typists actually make: neighbouring QWERTY keys, vowel-for-vowel
  swaps, doubled letters and transpositions.  It also returns the edit script
  so the UI can explain *which* error was fixed.
"""
from __future__ import annotations

from functools import lru_cache

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_ADJ: dict[str, set] = {}
for r, row in enumerate(_ROWS):
    for c, ch in enumerate(row):
        near = set()
        for rr in (r - 1, r, r + 1):
            if 0 <= rr < len(_ROWS):
                for cc in (c - 1, c, c + 1):
                    if 0 <= cc < len(_ROWS[rr]):
                        near.add(_ROWS[rr][cc])
        _ADJ[ch] = near - {ch}
_VOWELS = set("aeiou")

COST_TRANSPOSE = 0.8
COST_SUB_ADJACENT = 0.8
COST_SUB_VOWEL = 0.8
COST_DOUBLE_LETTER = 0.7   # inserting/deleting a repeated letter (occured/occurred)
COST_DEFAULT = 1.0


@lru_cache(maxsize=100_000)
def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _sub_cost(x: str, y: str) -> float:
    if x == y:
        return 0.0
    if y in _ADJ.get(x, ()):
        return COST_SUB_ADJACENT
    if x in _VOWELS and y in _VOWELS:
        return COST_SUB_VOWEL
    return COST_DEFAULT


@lru_cache(maxsize=200_000)
def weighted_damerau(typo: str, target: str) -> tuple[float, tuple[str, ...]]:
    """Return (cost, edit script) for turning ``typo`` into ``target``."""
    n, m = len(typo), len(target)
    INF = float("inf")
    d = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list] = [[None] * (m + 1) for _ in range(n + 1)]
    d[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, op = INF, None
            if i > 0:  # typo has an extra letter -> delete it
                dup = (i > 1 and typo[i - 1] == typo[i - 2]) or (j > 0 and typo[i - 1] == target[j - 1])
                c = d[i - 1][j] + (COST_DOUBLE_LETTER if dup else COST_DEFAULT)
                if c < best:
                    best, op = c, ("del", i - 1, j, f"remove extra '{typo[i-1]}'")
            if j > 0:  # typo is missing a letter -> insert it
                dup = (j > 1 and target[j - 1] == target[j - 2]) or (i > 0 and target[j - 1] == typo[i - 1])
                c = d[i][j - 1] + (COST_DOUBLE_LETTER if dup else COST_DEFAULT)
                if c < best:
                    best, op = c, ("ins", i, j - 1, f"insert missing '{target[j-1]}'")
            if i > 0 and j > 0:
                sc = _sub_cost(typo[i - 1], target[j - 1])
                c = d[i - 1][j - 1] + sc
                if c < best:
                    best, op = c, ("sub" if sc else "eq", i - 1, j - 1,
                                   f"replace '{typo[i-1]}' with '{target[j-1]}'" if sc else "")
            if i > 1 and j > 1 and typo[i - 1] == target[j - 2] and typo[i - 2] == target[j - 1] \
                    and typo[i - 1] != typo[i - 2]:
                c = d[i - 2][j - 2] + COST_TRANSPOSE
                if c < best:
                    best, op = c, ("trans", i - 2, j - 2, f"swap '{typo[i-2]}{typo[i-1]}'")
            d[i][j], back[i][j] = best, op
    ops, i, j = [], n, m
    while i or j:
        kind, pi, pj, text = back[i][j]
        if kind != "eq":
            ops.append(text)
        i, j = pi, pj
    return round(d[n][m], 3), tuple(reversed(ops))


def edit_types(ops: tuple[str, ...]) -> list[str]:
    names = {"remove": "insertion error", "insert": "deletion error",
             "replace": "substitution error", "swap": "transposition error"}
    return [names[o.split()[0]] for o in ops]
