"""Seeded training samplers and prompt-overlap filters, without ML dependencies.

Training and the exposure audit share these classes, so the audit replays the
same clip order that each adapter was trained on.
"""
from __future__ import annotations

import random
from collections import defaultdict

from text_metrics import edit_counts, normalize

NEAR_DUPLICATE_RATE = 0.2


def prompt_key(text: str) -> str:
    return " ".join(normalize(text))


def eligible_train_rows(rows: list[dict], fold: int, max_seconds: float) -> list[dict]:
    return [r for r in rows if r[f"fold_{fold}_role"] == "train" and not r["audio_review_flag"]
            and 0.3 <= float(r["duration_seconds"]) <= max_seconds]


def is_near_duplicate(a: list[str], b: list[str]) -> bool:
    """Match equal text, or multiword text within a 20% word edit distance."""
    if a == b:
        return True
    longest = max(len(a), len(b))
    if min(len(a), len(b)) < 4 or abs(len(a) - len(b)) > NEAR_DUPLICATE_RATE * longest:
        return False
    return sum(edit_counts(a, b)) <= NEAR_DUPLICATE_RATE * longest


def prompt_disjoint_rows(train: list[dict], held_out: list[str]) -> list[dict]:
    blocked = [normalize(text) for text in held_out]
    texts = {r["target_text"]: normalize(r["target_text"]) for r in train}
    allowed = {text for text, words in texts.items()
               if not any(is_near_duplicate(words, other) for other in blocked)}
    return [r for r in train if r["target_text"] in allowed]


class BalancedSampler:
    def __init__(self, rows, seed):
        self.rng = random.Random(seed)
        self.groups = defaultdict(list)
        self.cursors = {}
        for row in rows:
            self.groups[(row["condition"], float(row["duration_seconds"]) > 6, row["speaker"])].append(row)
        for group in self.groups.values():
            self.rng.shuffle(group)
        self.speakers = {
            (condition, is_long): sorted({speaker for c, length, speaker in self.groups
                                          if c == condition and length == is_long})
            for condition in ("dysarthric", "control") for is_long in (False, True)
        }

    def next(self):
        condition = "dysarthric" if self.rng.random() < 0.75 else "control"
        is_long = self.rng.random() < 0.30
        speakers = self.speakers[(condition, is_long)]
        if not speakers:
            raise ValueError(f"No examples for {condition}, long={is_long}")
        speaker = self.rng.choice(speakers)
        group_key = condition, is_long, speaker
        group = self.groups[group_key]
        cursor = self.cursors.get(group_key, 0)
        if cursor >= len(group):
            self.rng.shuffle(group)
            cursor = 0
        self.cursors[group_key] = cursor + 1
        return group[cursor]


class MultiwordSampler:
    def __init__(self, rows, seed):
        self.rng = random.Random(seed)
        self.groups = defaultdict(list)
        self.cursor = {}
        for row in rows:
            self.groups[(row["condition"], len(normalize(row["target_text"])) >= 4,
                         row["speaker"])].append(row)
        for group in self.groups.values():
            self.rng.shuffle(group)
        self.speakers = {(condition, multiword): sorted({speaker for c, m, speaker in self.groups
                                                        if c == condition and m == multiword})
                         for condition in ("dysarthric", "control") for multiword in (False, True)}

    def next(self):
        condition = "dysarthric" if self.rng.random() < 0.75 else "control"
        multiword = self.rng.random() < 0.60
        speakers = self.speakers[(condition, multiword)]
        if not speakers:
            raise ValueError(f"No {condition} multiword={multiword} samples")
        speaker = self.rng.choice(speakers)
        group_key = condition, multiword, speaker
        group = self.groups[group_key]
        cursor = self.cursor.get(group_key, 0)
        if cursor == len(group):
            self.rng.shuffle(group)
            cursor = 0
        self.cursor[group_key] = cursor + 1
        return group[cursor]
