"""Check Stage 3 ranking with synthetic audio, model outputs and clip pools."""

import math
import random
import unittest

import numpy as np
import torch

from evenki.ranking import (
    active_mask, control_orders, diversity_gain, percentiles, select_batch, uncertainty,
)
from evenki.stage2 import balanced_draw
from evenki.stage3 import paired_contrast, schedule


class RankingTests(unittest.TestCase):
    def test_rms_threshold_and_frame_boundaries(self):
        # A single impulse in 400 samples has RMS |amplitude| / 20.
        # The two magnitudes straddle the -45 dBFS threshold of about 0.00562.
        waveform = torch.zeros(80_000)
        waveform[400] = -0.114
        waveform[1000] = 0.110
        waveform[79_919] = 0.114
        expected = torch.zeros(498, dtype=torch.bool)
        expected[[1, 2, 497]] = True
        torch.testing.assert_close(active_mask(waveform), expected)

    def test_active_mean_weights_phone_entropy_by_nonblank_mass(self):
        # First frame predicts blank but contributes 0.2 * log(2).
        # Second frame's conditional phone probabilities are 3/4 and 1/4.
        logits = torch.full((3, 42), -1000.0)
        logits[0, :3] = torch.log(torch.tensor([0.8, 0.1, 0.1]))
        logits[1, :3] = torch.log(torch.tensor([0.2, 0.6, 0.2]))
        logits[2, 0] = 0.0
        score, mass, fraction = uncertainty(logits, torch.tensor([True, True, False]))
        entropy = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        self.assertAlmostEqual(score, (0.2 * math.log(2) + 0.8 * entropy) / 2, places=6)
        self.assertAlmostEqual(mass, 0.5, places=6)
        self.assertEqual(fraction, 0.5)

    def test_nearly_certain_blank_preserves_small_nonblank_mass(self):
        logits = torch.zeros(1, 42)
        logits[0, 0] = 25.0
        score, mass, fraction = uncertainty(logits, torch.tensor([True]))
        expected = 41 / (math.exp(25) + 41)
        self.assertAlmostEqual(mass / expected, 1.0, places=5)
        self.assertAlmostEqual(score / expected, math.log(41), places=5)
        self.assertEqual(fraction, 0.0)

    def test_uncertainty_requires_aligned_active_frames_and_finite_logits(self):
        logits = torch.zeros(2, 42)
        with self.assertRaises(ValueError):
            uncertainty(logits, torch.tensor([True]))
        with self.assertRaises(ValueError):
            uncertainty(logits, torch.tensor([False, False]))
        logits[0, 1] = float("nan")
        with self.assertRaises(ValueError):
            uncertainty(logits, torch.tensor([True, True]))

    def test_average_ranks_include_ties_and_constant_pools(self):
        ranks = percentiles(np.array([7.0, 2.0, 7.0, 100.0, 3.0]))
        np.testing.assert_allclose(ranks, [0.625, 0, 0.625, 1, 0.25])
        np.testing.assert_array_equal(percentiles(np.array([5.0, 5.0])), [0, 0])
        np.testing.assert_array_equal(percentiles(np.array([5.0])), [0])

    def test_diversity_is_the_gain_in_square_root_coverage(self):
        fractions = np.array([[1, 0], [0, 1], [0.5, 0.5]])
        gains = diversity_gain(np.array([0.0, 3.0]), fractions)
        expected = [math.sqrt(2) - 1, math.sqrt(5) - 2, math.sqrt(1.5) + math.sqrt(4.5) - 3]
        np.testing.assert_allclose(gains, expected)

    def test_diversity_updates_coverage_after_each_pick(self):
        fractions = {"a": np.array([1., 0.]), "b": np.array([1., 0.]), "c": np.array([0., 1.])}
        picks = select_batch("diversity", ["c", "b", "a"], 3, fractions, np.zeros(2), None)
        self.assertEqual([row["clip_id"] for row in picks], ["a", "c", "b"])
        self.assertIsNone(picks[0]["uncertainty"])
        self.assertEqual(picks[1]["diversity_pct"], 1.0)
        self.assertAlmostEqual(picks[2]["diversity"], math.sqrt(3) - math.sqrt(2))

    def test_uncertainty_reranks_tied_candidates_after_removal(self):
        scores = {"a": (0.6, 0.3, 0.1), "b": (0.6, 0.4, 0.2), "c": (0.1, 0.1, 0.0)}
        picks = select_batch("uncertainty", ["c", "b", "a"], 2, None, None, scores)
        self.assertEqual([row["clip_id"] for row in picks], ["a", "b"])
        self.assertEqual([row["uncertainty_pct"] for row in picks], [0.75, 1.0])
        self.assertIsNone(picks[0]["diversity"])
        self.assertEqual(picks[0]["mass"], 0.3)
        self.assertEqual(picks[0]["nonblank_fraction"], 0.1)

    def test_hybrid_recomputes_both_ranks_and_breaks_ties_by_id(self):
        # Initially all gains tie. After a, b leads on diversity and c on uncertainty.
        fractions = {"a": np.array([1., 0.]), "b": np.array([0., 1.]), "c": np.array([1., 0.])}
        scores = {"a": (0.9, 0.6, 0.2), "b": (0.1, 0.1, 0.0), "c": (0.2, 0.2, 0.0)}
        picks = select_batch("hybrid", ["c", "b", "a"], 2, fractions, np.zeros(2), scores)
        self.assertEqual([row["clip_id"] for row in picks], ["a", "b"])
        self.assertFalse(picks[1]["constant_uncertainty"])
        self.assertEqual(picks[1]["diversity_pct"], 1.0)
        self.assertEqual(picks[1]["uncertainty_pct"], 0.0)
        self.assertEqual(picks[1]["score"], 0.5)

    def test_constant_uncertainty_uses_full_diversity_score(self):
        fractions = {"a": np.array([0., 1.]), "b": np.array([1., 0.])}
        scores = {"a": (0.2, 0.1, 0.0), "b": (0.2, 0.1, 0.0)}
        picks = select_batch("hybrid", ["a", "b"], 1, fractions, np.array([0., 1.]), scores)
        self.assertEqual(picks[0]["clip_id"], "b")
        self.assertTrue(picks[0]["constant_uncertainty"])
        self.assertEqual(picks[0]["score"], 1.0)

    def test_controls_share_starter_and_follow_seeded_orders(self):
        speakers = {}
        for speaker in ("C", "B", "A"):
            for i in range(90):
                speakers[f"{speaker}_{i}"] = speaker
        orders = control_orders(speakers, 403)
        balanced = balanced_draw(speakers, 240, 403)
        starter = balanced[:36]
        remaining = sorted(set(speakers) - set(starter))
        self.assertEqual(orders["balanced"], balanced)
        self.assertEqual(orders["random"], starter + random.Random(1403).sample(remaining, 204))

    def test_replay_budget_and_component_fits(self):
        targeted = schedule("targeted")
        self.assertEqual(schedule("pilot"), [("hybrid", 5, True)])
        self.assertEqual(targeted[-4:], [
            ("diversity", 5, False), ("diversity", 10, True),
            ("uncertainty", 5, True), ("uncertainty", 10, True),
        ])
        for mode, expected in (("targeted", 39), ("full", 48)):
            rounds = schedule(mode)
            fits = [(policy, minutes) for policy, minutes, train in rounds if train]
            self.assertEqual(3 * (1 + len(fits)), expected)
            self.assertEqual(len(set(fits)), len(fits))
            self.assertEqual(sum(minutes == 10 for policy, minutes in fits), 5)

    def test_ten_minute_difference_is_paired_in_percentage_points(self):
        rounds = {}
        for seed, hybrid, balanced in [(403, .25, .5), (404, .5, .5), (405, 1, .75)]:
            for policy, value in [("hybrid", hybrid), ("balanced", balanced)]:
                measure = {"macro_recall": value}
                rounds[f"{seed}_{policy}_10m"] = {"development": {"uncommon": measure}}
        result = paired_contrast(rounds)
        self.assertEqual(result["by_seed"], [-25, 0, 25])
        self.assertEqual(result["mean"], 0)
        self.assertEqual(result["sample_sd"], 25)
