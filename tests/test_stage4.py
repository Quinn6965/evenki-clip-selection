"""Hand checks for the single held-out comparison. No real held-out files are used."""

from types import SimpleNamespace
import unittest

from evenki import stage4
from evenki.sequence import score_predictions


def example_fit(edits, speaker_edits=50):
    """One hundred reference phones make the gate boundaries transparent."""
    speaker = {"reference_phones": 100, "per": speaker_edits / 100,
               "substitutions": speaker_edits, "deletions": 0, "insertions": 0}
    return {"reference_phones": 100, "per": edits / 100, "per_speaker": {"A": speaker},
            "substitutions": edits, "deletions": 0, "insertions": 0}


class HeldOutTests(unittest.TestCase):
    def test_frozen_roster_and_shared_starters(self):
        jobs = stage4.checkpoint_list()
        self.assertEqual(len(jobs), 57)
        for seed in (399, 400, 401):
            for model in ("linear", "cnn", "xlsr"):
                self.assertEqual(jobs[f"{model}_{seed}"], (model, seed, None, None))
        for seed in (403, 404, 405):
            self.assertEqual(jobs[f"{seed}_shared_3m"], ("xlsr", seed, "shared", 3))
            for policy in ("random", "balanced", "hybrid", "diversity", "uncertainty"):
                for minutes in (5, 10, 20):
                    self.assertEqual(jobs[f"{seed}_{policy}_{minutes}m"], ("xlsr", seed, policy, minutes))

    def test_gate_boundaries_and_strict_wins(self):
        xlsr = [example_fit(n) for n in (29, 30, 31)]
        linear = [example_fit(n) for n in (29, 31, 32)]
        gate = stage4.full_pool_gate(xlsr, linear)
        self.assertEqual(gate["wins_over_linear"], 2)
        self.assertTrue(gate["passed"])
        self.assertFalse(stage4.full_pool_gate(xlsr, xlsr)["passed"])
        xlsr[0] = example_fit(29, 51)
        self.assertFalse(stage4.full_pool_gate(xlsr, linear)["passed"])
        xlsr[0] = example_fit(30)
        self.assertFalse(stage4.full_pool_gate(xlsr, linear)["passed"])

    def test_unsupported_classes_and_omit_one_speaker(self):
        excerpts = [
            SimpleNamespace(span_id="1", speaker_id="A", phones=("f", "f", "a:")),
            SimpleNamespace(span_id="2", speaker_id="B", phones=("a",)),
        ]
        report = score_predictions(excerpts, [("f", "p", "a"), ()])
        fit = stage4.fit_metrics(report["predictions"])
        self.assertEqual(fit["per"], 3 / 4)
        self.assertEqual(fit["long_a_to_short_a"], 1)
        self.assertEqual(fit["uncommon"]["macro_recall"], 1 / 2)
        self.assertEqual(fit["uncommon"]["classes_scored"], 1)
        self.assertEqual(fit["per_phone"]["p"]["false_positives"], 1)
        self.assertIsNone(fit["per_phone"]["p"]["recall"])
        subset = fit["without_speaker"]["A"]
        self.assertEqual(subset, fit["per_speaker"]["B"])
        self.assertEqual(subset["per"], 1)
        self.assertIsNone(subset["uncommon"]["macro_recall"])
        self.assertIsNone(stage4.paired_difference([subset] * 3, [subset] * 3))

    def test_pair_before_computing_sample_sd_in_points(self):
        hybrid = [{"uncommon": {"macro_recall": x}} for x in (0.25, 0.75, 0.5)]
        balanced = [{"uncommon": {"macro_recall": x}} for x in (0.5, 0.5, 0.5)]
        difference = stage4.paired_difference(hybrid, balanced)
        self.assertEqual(difference["by_seed"], [-25, 25, 0])
        self.assertEqual(difference["mean"], 0)
        self.assertEqual(difference["sample_sd"], 25)
