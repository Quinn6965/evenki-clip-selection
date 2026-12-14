"""Small controls for the Stage 2 decisions, independent of fitted checkpoints."""

from collections import Counter
from types import SimpleNamespace
import unittest

from evenki.stage2 import (
    balanced_draw, per_stats, pilot_decision, qualification, subset_scores, uncommon_support,
)


def counts(rate, total=100000):
    return {"per": rate, "reference_phones": total, "substitutions": round(rate * total),
            "deletions": 0, "insertions": 0}


def fits(rates, speaker_rate=0.5):
    records = []
    for rate in rates:
        records.append({
            "pooled": counts(rate), "uncommon": {"macro_recall": 0.1},
            "per_speaker": {"A": counts(speaker_rate), "B": counts(0.2)},
        })
    return records


class QualificationTests(unittest.TestCase):
    def test_lower_quartile_includes_ties_and_requires_two_speakers(self):
        # Five supported classes. The cutoff is the second smallest count (six).
        dev = [
            SimpleNamespace(speaker_id="A", phones=list("aaabbbcccddddeeeefffffgg")),
            SimpleNamespace(speaker_id="B", phones=list("aabbbcccdddeeeegg")),
        ]
        self.assertEqual(uncommon_support(dev), {"a": 5, "b": 6, "c": 6})

    def test_balanced_prefixes_do_not_depend_on_input_order(self):
        speakers = {}
        for speaker in ("A", "B", "C"):
            for i in range(6):
                speakers[f"{speaker}_{i}"] = speaker
        selected = balanced_draw(speakers, 15, 402)
        reverse = dict(reversed(list(speakers.items())))
        self.assertEqual(selected[:7], balanced_draw(reverse, 7, 402))
        self.assertEqual(len(set(selected)), 15)
        for size in range(1, 16):
            counts = Counter(speakers[clip] for clip in selected[:size])
            values = [counts[speaker] for speaker in ("A", "B", "C")]
            self.assertLessEqual(max(values) - min(values), 1)

    def test_qualifying_tie_and_strict_paired_wins(self):
        results = {
            "linear": fits([0.30, 0.31, 0.32]),
            "cnn": fits([0.30, 0.30, 0.30]),
            "xlsr": fits([0.30, 0.30, 0.30]),
        }
        decision = qualification(results)
        self.assertEqual(decision["selected"], "cnn")
        self.assertEqual(decision["models"]["xlsr"]["wins_over_linear"], 2)
        results["xlsr"] = fits([0.27, 0.28, 0.29])
        decision = qualification(results)
        self.assertEqual(decision["selected"], "xlsr")
        self.assertAlmostEqual(decision["xlsr_minus_cnn"]["per"]["sample_sd"], 0.01)
        results["linear"] = fits([0.27, 0.28, 0.40])
        self.assertIsNone(qualification(results)["selected"])

    def test_mean_and_worst_speaker_each_can_fail(self):
        results = {
            "linear": fits([0.9, 0.8, 0.7]),
            "cnn": fits([0.30, 0.30, 0.30001]),
            "xlsr": fits([0.24, 0.25, 0.26], speaker_rate=0.50001),
        }
        self.assertIsNone(qualification(results)["selected"])

    def test_exact_thirty_percent_survives_float_roundoff(self):
        # The three individually rounded binary fractions average to 0.30000000000000004.
        rows = [counts(edits / 5560, 5560) for edits in (1606, 1615, 1783)]
        self.assertEqual(per_stats(rows)["mean"], 0.30)

    def test_subset_pools_edits_and_averages_phone_recalls(self):
        rows = [
            {"reference": ["p", "p", "p"], "prediction": ["p"], "reference_phones": 3,
             "substitutions": 0, "deletions": 2, "insertions": 0},
            {"reference": ["f"], "prediction": ["f"], "reference_phones": 1,
             "substitutions": 0, "deletions": 0, "insertions": 0},
        ]
        result = subset_scores(rows)
        self.assertEqual(result["per"], 0.5)
        self.assertAlmostEqual(result["macro_recall"], 2 / 3)

    def test_pilot_needs_improvement_and_two_distinct_speakers(self):
        three = {"best_dev_per": 0.8}
        ten = {"best_dev_per": 0.7,
               "per_speaker": {"A": {"uncommon_matches": 4}, "B": {"uncommon_matches": 0}}}
        self.assertFalse(pilot_decision(three, ten)["passed"])
        ten["per_speaker"]["B"]["uncommon_matches"] = 1
        self.assertTrue(pilot_decision(three, ten)["passed"])
        ten["best_dev_per"] = 0.8
        self.assertFalse(pilot_decision(three, ten)["passed"])
