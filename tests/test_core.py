"""Fast checks that need no audio, model weights, or ML packages."""
import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from asr_sampling import eligible_train_rows, is_near_duplicate, prompt_disjoint_rows  # noqa: E402
from assistant_core import AssistantCore  # noqa: E402
from audit_prompt_overlap import minimum_abstention, read, replay  # noqa: E402
from text_metrics import edit_counts, normalize  # noqa: E402


class TextMetrics(unittest.TestCase):
    def test_edit_counts(self):
        self.assertEqual(edit_counts(["a", "b"], ["a", "b"]), (0, 0, 0))
        self.assertEqual(edit_counts(["a", "b"], ["a", "x"]), (1, 0, 0))
        self.assertEqual(edit_counts(["a", "b"], ["a"]), (0, 1, 0))
        self.assertEqual(edit_counts(["a"], ["a", "a", "a"]), (0, 0, 2))

    def test_normalize(self):
        self.assertEqual(normalize("Don't STOP, Café!"), ["dont", "stop", "cafe"])


class PromptDisjoint(unittest.TestCase):
    def test_near_duplicates(self):
        base = "he slowly takes a short walk".split()
        self.assertTrue(is_near_duplicate(base, "he slowly takes a long walk".split()))
        self.assertFalse(is_near_duplicate(base, "she had your dark suit in".split()))
        # Minimal pairs are distinct isolated-word targets, not duplicates.
        self.assertFalse(is_near_duplicate(["sip"], ["ship"]))

    def test_real_folds_share_no_prompt(self):
        source = read(ROOT / "data/exports/torgo_asr_targets.csv")
        splits = read(ROOT / "data/processed/torgo_long_asr_splits.csv")
        for fold in range(4):
            held_out = [r["working_target"] for r in splits
                        if int(r["fold"]) == fold and r["role"] in ("validation", "test")]
            kept = prompt_disjoint_rows(eligible_train_rows(source, fold, 12), held_out)
            self.assertGreater(len(kept), 1000)
            self.assertFalse({tuple(normalize(r["target_text"])) for r in kept}
                             & {tuple(normalize(t)) for t in held_out})


class Audit(unittest.TestCase):
    def test_replay_rejects_drift(self):
        class Constant:
            def next(self):
                return {"speaker": "S", "session": "1", "utterance_id": "1", "target_text": "go"}
        self.assertEqual(replay(Constant(), 5, 1, 3), {"go": 3})
        with self.assertRaises(ValueError):
            replay(Constant(), 5, 2, 3)

    def test_minimum_abstention(self):
        self.assertEqual(minimum_abstention(0.01, 0.05), 0)
        self.assertAlmostEqual(minimum_abstention(0.24, 0.05), 0.2)
        self.assertEqual(minimum_abstention(1.0, 0.05), 1)


class AssistantSafety(unittest.TestCase):
    def test_high_risk_needs_explicit_control(self):
        core = AssistantCore({"asha": "Asha"})
        self.assertEqual(core.handle("Call Asha", 1.0)["status"], "confirmation_required")
        self.assertEqual(core.handle("confirm", 1.0)["status"], "use_confirmation_control")
        self.assertEqual(core.receipts, [])
        self.assertFalse(core.confirm_pending(True)["receipt"]["real_side_effect"])

    def test_unknown_confidence_never_executes(self):
        with (ROOT / "data/fixtures/assistant_intents.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                core = AssistantCore({"asha": "Asha", "mum": "Asha", "sam": "Sam"})
                core.handle(row["text"])
                self.assertEqual(core.receipts, [], row["text"])

    def test_unrecognized_speech_clears_pending_action(self):
        core = AssistantCore({"asha": "Asha"})
        core.handle("Call Asha")
        core.handle("something unclear")
        self.assertEqual(core.confirm_pending(True)["status"], "nothing_to_confirm")


class CommittedResults(unittest.TestCase):
    def test_audit_overlap_counts(self):
        summary = json.loads((ROOT / "data/results/prompt_overlap_audit/summary.json").read_text())
        self.assertEqual(summary["prompt_overlap"]["prompt_in_train_pool"], 181)
        self.assertEqual(summary["wer"]["all"]["full_prompt_lora"]["wer"], 624 / 1567)


if __name__ == "__main__":
    unittest.main()
