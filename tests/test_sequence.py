"""Verify CTC collapse and sequence scoring against hand-worked examples."""

import json
import unittest

import torch

from evenki import BLANK_ID, PHONE_TO_ID, SYMBOLS
from evenki.data import Excerpt
from evenki.sequence import (
    Edit, align_phones, collapse_ctc, greedy_decode, score_predictions, uncommon_recall,
)


def excerpt(span_id, speaker_id, phones):
    """Supply provenance fields and a short hand-written scoring reference."""
    return Excerpt(
        span_id=span_id,
        clip_id="recording@0",
        recording_id="recording",
        speaker_id=speaker_id,
        split="dev",
        start_sample=0,
        end_sample=800,
        phones=phones,
        word_ids=(f"word_{span_id}",),
        phone_ids=tuple(f"phone_{span_id}_{index}" for index in range(len(phones))),
    )


class SequenceTests(unittest.TestCase):
    def test_ctc_collapse_repeats_before_removing_blank(self):
        phone_a = PHONE_TO_ID["a"]
        self.assertEqual(collapse_ctc([phone_a, phone_a, BLANK_ID, phone_a]), (phone_a, phone_a))
        self.assertEqual(collapse_ctc([BLANK_ID, BLANK_ID]), ())

    def test_greedy_decode_uses_only_valid_frames_and_preserves_tokens(self):
        phone_a = PHONE_TO_ID["a"]
        affricate = PHONE_TO_ID["tS"]
        long_a = PHONE_TO_ID["a:"]
        paths = torch.tensor([
            [phone_a, phone_a, BLANK_ID, phone_a, affricate],
            [BLANK_ID, BLANK_ID, BLANK_ID, long_a, phone_a],
            [affricate, long_a, long_a, BLANK_ID, BLANK_ID],
        ])
        logits = torch.full((*paths.shape, len(SYMBOLS) + 1), -5.0)
        logits.scatter_(-1, paths.unsqueeze(-1), 5.0)
        self.assertEqual(greedy_decode(logits, torch.tensor([4, 3, 5])),
                         [("a", "a"), (), ("tS", "a:")])
        for lengths in (torch.tensor([5, 6, 2]), torch.tensor([1, 2]), torch.ones(3)):
            with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                greedy_decode(logits, lengths)

    def test_decode_rejects_nonfinite_scores_only_in_valid_frames(self):
        # The second frame is ignored until it falls inside the excerpt.
        logits = torch.zeros(1, 2, len(SYMBOLS) + 1)
        logits[0, 0, PHONE_TO_ID["a"]] = 1.0
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                logits[0, 1, PHONE_TO_ID["a"]] = value
                self.assertEqual(greedy_decode(logits, torch.tensor([1])), [("a",)])
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    greedy_decode(logits, torch.tensor([2]))

    def test_alignment_with_a_deletion_and_an_insertion(self):
        reference = ("a", "m", "i:", "tS", "n")
        prediction = ("a", "i:", "tS", "n", "s")
        self.assertEqual(align_phones(reference, prediction), (
            Edit("match", "a", "a"),
            Edit("deletion", "m", None),
            Edit("match", "i:", "i:"),
            Edit("match", "tS", "tS"),
            Edit("match", "n", "n"),
            Edit("insertion", None, "s"),
        ))

    def test_alignment_ties_are_resolved_from_the_beginning(self):
        # Either 'a' can match. Prefer the first match over the first deletion.
        self.assertEqual(align_phones(("a", "a"), ("a",)), (
            Edit("match", "a", "a"), Edit("deletion", "a", None),
        ))
        # Swapping the two phones takes two edits via substitutions or gaps.
        self.assertEqual(align_phones(("a", "m"), ("m", "a")), (
            Edit("substitution", "a", "m"), Edit("substitution", "m", "a"),
        ))
        # Here substitution costs three, so prefer delete over an equally good insert.
        self.assertEqual(align_phones(("a", "m", "a"), ("m", "a", "m")), (
            Edit("deletion", "a", None), Edit("match", "m", "m"),
            Edit("match", "a", "a"), Edit("insertion", None, "m"),
        ))

    def test_pooling_uses_reference_phone_counts_and_keeps_empty_predictions(self):
        excerpts = [
            excerpt("span_1", "speaker_1", ("a",)),
            excerpt("span_2", "speaker_2", ("a", "m", "i:", "tS", "n")),
            excerpt("span_3", "speaker_2", ("tS",)),
        ]
        predictions = [(), ("a", "i:", "tS", "n", "s"), ("a",)]
        report = score_predictions(excerpts, predictions)
        self.assertEqual(report["pooled"], {
            "substitutions": 1, "deletions": 2, "insertions": 1,
            "reference_phones": 7, "per": 4 / 7,
        })
        self.assertEqual(report["per_speaker"]["speaker_1"], {
            "substitutions": 0, "deletions": 1, "insertions": 0,
            "reference_phones": 1, "per": 1.0,
        })
        self.assertEqual(report["per_speaker"]["speaker_2"], {
            "substitutions": 1, "deletions": 1, "insertions": 1,
            "reference_phones": 6, "per": 0.5,
        })
        self.assertEqual(report["predictions"][0], {
            "span_id": "span_1", "speaker_id": "speaker_1", "reference": ["a"], "prediction": [],
            "substitutions": 0, "deletions": 1, "insertions": 0, "reference_phones": 1, "per": 1.0,
        })
        self.assertEqual(report["predictions"][1]["prediction"], ["a", "i:", "tS", "n", "s"])
        self.assertEqual(json.loads(json.dumps(report)), report)

    def test_scoring_rejects_unpaired_or_repeated_excerpts(self):
        reference = excerpt("span", "speaker", ("a",))
        with self.assertRaisesRegex(ValueError, "one prediction"):
            score_predictions([reference], [])
        with self.assertRaisesRegex(ValueError, "Repeated scoring span ID"):
            score_predictions([reference, reference], [("a",), ("a",)])

    def test_macro_recall_weights_classes_equally(self):
        # Three p references give one match, one substitution and one deletion.
        # The extra s_j is an insertion. The common a earns no uncommon credit.
        rows = [
            {"reference": ["p", "p", "a"], "prediction": ["p", "e", "a"]},
            {"reference": ["p"], "prediction": []},
            {"reference": ["s_j"], "prediction": ["s_j", "s_j"]},
        ]
        score = uncommon_recall(rows)
        self.assertEqual(score["classes_scored"], 2)
        self.assertEqual(score["matches"], 2)
        self.assertAlmostEqual(score["macro_recall"], (1 / 3 + 1) / 2)
        self.assertEqual(score["per_phone"]["p"]["references"], 3)
        self.assertEqual(score["per_phone"]["s_j"]["false_positives"], 1)
        self.assertEqual(score["per_phone"]["e"]["false_positives"], 1)
        self.assertIsNone(score["per_phone"]["e"]["recall"])

    def test_uncommon_miss_and_absent_class_are_different(self):
        miss = uncommon_recall([{"reference": ["@:"], "prediction": ["@"]}])
        self.assertEqual(miss["macro_recall"], 0.0)
        absent = uncommon_recall([{"reference": ["a"], "prediction": ["a"]}])
        self.assertEqual(absent["classes_scored"], 0)
        self.assertIsNone(absent["macro_recall"])


if __name__ == "__main__":
    unittest.main()
