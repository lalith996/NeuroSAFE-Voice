"""Dependency-free transcript normalization and word-error counts."""
from __future__ import annotations

import re
import unicodedata


def normalize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("'", "")
    return re.findall(r"[a-z0-9]+", text)


def edit_counts(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    """Return substitutions, deletions, insertions with deterministic tie breaking."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref_word in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp_word in enumerate(hypothesis, 1):
            diagonal = previous[j - 1]
            if ref_word == hyp_word:
                best = diagonal
            else:
                best = (diagonal[0] + 1, diagonal[1] + 1, diagonal[2], diagonal[3])
            delete = previous[j]
            delete = (delete[0] + 1, delete[1], delete[2] + 1, delete[3])
            insert = current[j - 1]
            insert = (insert[0] + 1, insert[1], insert[2], insert[3] + 1)
            # Prefer substitution to deletion to insertion when costs tie.
            current.append(min((best, delete, insert), key=lambda item: item[0]))
        previous = current
    _, substitutions, deletions, insertions = previous[-1]
    return substitutions, deletions, insertions
