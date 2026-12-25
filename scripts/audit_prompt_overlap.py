"""Measure how far TORGO prompt overlap and repetition loops shape reported WER.

Replays the seeded samplers to recover which prompts each selected adapter was
trained on, then compares zero-shot and adapted output on the same frozen clips.
Needs only the committed CSV/JSON files: no audio, model weights, or GPU.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from asr_sampling import (BalancedSampler, MultiwordSampler, eligible_train_rows,
                          prompt_disjoint_rows, prompt_key)
from text_metrics import edit_counts, normalize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/results"
OUTPUT = RESULTS / "prompt_overlap_audit"
# These must match the constants used by the two training scripts.
FULL_SEED, FULL_STEPS, TARGETED_SEED, TARGETED_STEPS, TRAIN_SECONDS = 2032, 900, 2041, 600, 12
STAGES = ("zero_shot", "full_prompt_lora")


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def key(row):
    return row["speaker"], row["session"], row["utterance_id"]


def replay(sampler, steps, expected_unique, best_step):
    """Return prompt counts up to the selected step, after checking the logged clip count."""
    drawn = [sampler.next() for _ in range(steps)]
    unique = len({key(r) for r in drawn})
    if unique != expected_unique:
        raise ValueError(f"Replay drew {unique} unique clips, training logged {expected_unique}")
    return Counter(prompt_key(r["target_text"]) for r in drawn[:best_step])


def score(rows):
    words = sum(r["reference_words"] for r in rows)
    result = {"clips": len(rows), "reference_words": words}
    for stage in STAGES:
        result[stage] = {
            "wer": sum(r[f"{stage}_errors"] for r in rows) / words if words else None,
            "capped_wer": sum(r[f"{stage}_capped"] for r in rows) / words if words else None,
            "exact_clips": sum(r[f"{stage}_errors"] == 0 for r in rows),
            "over_100pct_clips": sum(r[f"{stage}_errors"] > r["reference_words"] for r in rows)}
    return result


def delta_interval(rows, suffix, seed=2050, draws=4000):
    """Adapted minus zero-shot WER with a speaker-then-clip bootstrap."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["speaker"]].append((r[f"full_prompt_lora_{suffix}"] - r[f"zero_shot_{suffix}"],
                                     r["reference_words"]))
    arrays = [np.array(groups[s]) for s in sorted(groups)]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        total = np.zeros(2)
        for index in rng.integers(0, len(arrays), len(arrays)):
            group = arrays[index]
            total += group[rng.integers(0, len(group), len(group))].sum(axis=0)
        estimates.append(total[0] / total[1])
    observed = np.concatenate(arrays).sum(axis=0)
    return {"delta": float(observed[0] / observed[1]),
            "ci95": [float(x) for x in np.quantile(estimates, [0.025, 0.975])]}


def minimum_abstention(base_risk, target):
    """Least share of clips any selector must withhold for 0/1 risk <= target."""
    return max(0.0, (base_risk - target) / (1 - target))


def main():
    source = read(ROOT / "data/exports/torgo_asr_targets.csv")
    splits = read(ROOT / "data/processed/torgo_long_asr_splits.csv")
    fresh = read(ROOT / "data/processed/torgo_fresh_multiword_test_40.csv")
    clips, fresh_rows, folds = [], [], {}
    for fold in range(4):
        train = eligible_train_rows(source, fold, TRAIN_SECONDS)
        pool = {prompt_key(r["target_text"]) for r in train}
        history = load(RESULTS / f"whisper_full_prompt_fold{fold}/training_history.json")
        exposure = replay(BalancedSampler(train, FULL_SEED + fold), FULL_STEPS,
                          history["unique_training_clips_sampled"], history["best_step"])
        selection = load(RESULTS / f"whisper_targeted_fold{fold}/selection.json")
        targeted = exposure + replay(MultiwordSampler(train, TARGETED_SEED + fold), TARGETED_STEPS,
                                     selection["sampled_unique_training_clips"], selection["best_step"])
        zero = {key(r): r for r in read(RESULTS / f"whisper_long_fold{fold}/before_lora_predictions.csv")}
        lora = {key(r): r for r in read(RESULTS / f"whisper_full_prompt_fold{fold}/test_predictions.csv")}
        if zero.keys() != lora.keys():
            raise ValueError(f"Fold {fold} predictions are not paired")
        held_out = [r["working_target"] for r in splits
                    if int(r["fold"]) == fold and r["role"] in ("validation", "test")]
        for r in fresh:
            if int(r["fold"]) == fold:
                prompt = prompt_key(r["scoring_target"])
                held_out.append(r["scoring_target"])
                fresh_rows.append({"in_pool": prompt in pool, "exposures": targeted[prompt]})
        for clip, row in sorted(lora.items()):
            reference = normalize(row["reference"])
            if normalize(zero[clip]["reference"]) != reference:
                raise ValueError(f"Reference changed for {clip}")
            prompt = prompt_key(row["reference"])
            item = {"fold": fold, "speaker": clip[0], "session": clip[1], "utterance_id": clip[2],
                    "reference_words": len(reference), "prompt_in_train_pool": int(prompt in pool),
                    "training_exposures": exposure[prompt]}
            for stage, predictions in zip(STAGES, (zero, lora)):
                errors = sum(edit_counts(reference, normalize(predictions[clip]["hypothesis"])))
                item[f"{stage}_errors"] = errors
                item[f"{stage}_capped"] = min(errors, len(reference))
            clips.append(item)
        disjoint = prompt_disjoint_rows(train, held_out)
        folds[str(fold)] = {
            "replayed_unique_clips": history["unique_training_clips_sampled"],
            "train_clips": len(train), "prompt_disjoint_train_clips": len(disjoint),
            "prompt_disjoint_multiword_clips": sum(len(normalize(r["target_text"])) >= 4 for r in disjoint),
            "train_multiword_clips": sum(len(normalize(r["target_text"])) >= 4 for r in train)}
    seen = [r for r in clips if r["training_exposures"]]
    unseen = [r for r in clips if not r["training_exposures"]]
    without_m04 = [r for r in clips if r["speaker"] != "M04"]
    groups = {"all": clips, "prompt_seen_in_training": seen, "prompt_not_seen": unseen,
              "all_except_M04": without_m04}
    wrong = {s: np.mean([r["full_prompt_lora_errors"] > 0 for r in clips if s in ("all", r["speaker"])])
             for s in ["all", *sorted({r["speaker"] for r in clips})]}
    summary = {
        "scope": "187 frozen long clips; prompt references; post hoc audit of committed predictions",
        "prompt_overlap": {"test_clips": len(clips),
                           "prompt_in_train_pool": sum(r["prompt_in_train_pool"] for r in clips),
                           "prompt_seen_before_selected_step": len(seen),
                           "fresh_test_clips": len(fresh_rows),
                           "fresh_prompt_in_train_pool": sum(r["in_pool"] for r in fresh_rows),
                           "fresh_prompt_seen_before_selected_step": sum(r["exposures"] > 0 for r in fresh_rows)},
        "folds": folds,
        "wer": {name: {**score(rows), "delta_wer": delta_interval(rows, "errors"),
                       "delta_capped_wer": delta_interval(rows, "capped")} for name, rows in groups.items()},
        "clip_error_and_minimum_abstention": {
            s: {"clip_error_rate": float(p), "minimum_abstention_at_5pct_risk": minimum_abstention(float(p), .05)}
            for s, p in wrong.items()},
        "definitions": {"capped_wer": "each clip's errors are limited to its reference length",
                        "delta": "full-prompt LoRA minus zero-shot; negative is better",
                        "clip_error_rate": "share of LoRA transcripts with any word error"}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "utterances.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(clips[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(clips)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
