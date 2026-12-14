# Check the excerpt rules with hand-worked word, phone, and clip timings.

import unittest
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evenki.data import ExcerptManifest
from evenki.prepare import Phone, Word, build_spans, prepare, prepare_test, write_references


RECORDING = "rec"
SPEAKER = "speaker"


# Give each valid word one phone covering the full word by default.
def make_word(word_id, start_ms, end_ms, *, symbol="a", utterance_id="u1"):
    phone = Phone(f"{word_id}_p", symbol, "xsampa", utterance_id, start_ms, end_ms)
    return Word(word_id, start_ms, end_ms, [phone])


# Each clip occupies exactly 80,000 samples at 16 kHz.
def make_clip(start_seconds, *, split="train", eligible=True):
    clip_id = f"{RECORDING}@{start_seconds}"
    start_sample = start_seconds * 16_000
    return {
        "clip_id": clip_id,
        "recording_id": RECORDING,
        "speaker_id": SPEAKER,
        "split": split,
        "start_sample": start_sample,
        "end_sample": start_sample + 80_000,
        "speech_fraction": 0.5 if eligible else 0.01,
        "eligible": eligible,
    }


# Exercise the same grouping and writing functions as the public command.
class BuildSpansTests(unittest.TestCase):
    # Supply public clip metadata and inspect the reference rows and exclusions.
    def build(self, words, *clips):
        clip_index = {clip["clip_id"]: clip for clip in clips}
        excluded = Counter()
        spans = build_spans(RECORDING, words, clip_index, excluded)
        return spans, excluded

    # A 250 ms gap joins. A 251 ms gap or a new utterance starts a new span.
    def test_gap_threshold_and_utterances_preserve_token_order(self):
        words = [
            Word("w1", 0, 100, [
                Phone("p1", "a:", "xsampa", "u1", 0, 50),
                Phone("p2", "tS", "xsampa", "u1", 50, 100),
            ]),
            make_word("w2", 350, 450),
            make_word("w3", 701, 801),
            make_word("w4", 801, 901, utterance_id="u2"),
        ]

        spans, excluded = self.build(words, make_clip(0))

        self.assertEqual(
            [row["word_ids"] for row in spans], [["w1", "w2"], ["w3"], ["w4"]]
        )
        self.assertEqual(spans[0]["phones"], ["a:", "tS", "a"])
        self.assertEqual(spans[0]["phone_ids"], ["p1", "p2", "w2_p"])
        self.assertEqual((spans[0]["start_sample"], spans[0]["end_sample"]), (0, 7200))
        self.assertFalse(excluded)

    # A word touching a clip cut belongs to one clip. A straddling word is rejected.
    def test_half_open_clip_edges(self):
        words = [
            make_word("before_cut", 4900, 5000),
            make_word("after_cut", 5000, 5100),
            make_word("crosses_cut", 9900, 10100),
            make_word("after_crossing", 10100, 10200),
        ]

        spans, excluded = self.build(words, make_clip(0), make_clip(5), make_clip(10))

        self.assertEqual(
            [(row["clip_id"], row["word_ids"]) for row in spans],
            [
                ("rec@0", ["before_cut"]),
                ("rec@5", ["after_cut"]),
                ("rec@10", ["after_crossing"]),
            ],
        )
        self.assertEqual(spans[0]["end_sample"], 80_000)
        self.assertEqual(spans[1]["start_sample"], 80_000)
        self.assertEqual(sum(excluded.values()), 1)

    # A pause, flag, missing phone list, or incomplete phone sequence breaks a span.
    def test_invalid_words_break_otherwise_joinable_spans(self):
        words = [
            make_word("w1", 0, 100),
            Word("pause", 100, 150, [Phone("pause_p", "<p:>", "pause", "", 100, 150)]),
            make_word("w2", 150, 250),
            Word("flagged", 250, 300, [Phone("flagged_p", "<<ui>>", "label", "u1", 250, 300)]),
            make_word("w3", 300, 400),
            Word("unlabeled", 400, 450),
            make_word("w4", 450, 550),
            Word("partial", 550, 600, [Phone("partial_p", "a", "xsampa", "u1", 560, 600)]),
            make_word("w5", 600, 700),
            Word("outside", 700, 750, [Phone("outside_p", "a", "xsampa", "u1", 700, 760)]),
            make_word("w6", 750, 850),
        ]

        spans, excluded = self.build(words, make_clip(0))

        self.assertEqual(
            [row["word_ids"] for row in spans],
            [["w1"], ["w2"], ["w3"], ["w4"], ["w5"], ["w6"]],
        )
        self.assertEqual(sum(excluded.values()), 5)

    # Each inner word overlaps the outer word, even though the inner words are disjoint.
    def test_rejects_all_words_in_nested_overlaps(self):
        words = [
            make_word("before", 0, 50),
            make_word("outer", 80, 700),
            make_word("inner1", 100, 150),
            make_word("inner2", 300, 350),
            make_word("after", 700, 750),
        ]

        spans, excluded = self.build(words, make_clip(0))

        self.assertEqual([row["word_ids"] for row in spans], [["before"], ["after"]])
        self.assertEqual(sum(excluded.values()), 3)

    # Activity gates acquisition but does not remove development references.
    def test_quiet_clip_remains_in_development(self):
        words = [make_word("w1", 0, 100)]

        train, train_excluded = self.build(words, make_clip(0, eligible=False))
        dev, dev_excluded = self.build(
            words, make_clip(0, split="dev", eligible=False)
        )

        self.assertEqual(train, [])
        self.assertEqual(sum(train_excluded.values()), 1)
        self.assertEqual([row["word_ids"] for row in dev], [["w1"]])
        self.assertFalse(dev_excluded)

    # Seek a selected clip directly, including an eligible clip with no words.
    def test_train_index_addresses_exact_rows(self):
        clips = [make_clip(0), make_clip(5), make_clip(10), make_clip(15, eligible=False)]
        words = [make_word("w1", 0, 100), make_word("w2", 10_000, 10_100)]
        spans, _ = self.build(words, *clips)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_references(directory, "train", spans, clips)
            index = json.loads((directory / "train_index.json").read_bytes())
            self.assertEqual(set(index), {"rec@0", "rec@5", "rec@10"})
            with (directory / "train.jsonl").open("rb") as stream:
                for clip_id, expected in [("rec@10", spans[1:]), ("rec@5", []), ("rec@0", spans[:1])]:
                    start, end = index[clip_id]
                    stream.seek(start)
                    actual = [json.loads(row) for row in stream.read(end - start).splitlines()]
                    self.assertEqual(actual, expected)

    def test_separate_test_manifest_includes_quiet_clips(self):
        # One short word per split. Only training has an active clip.
        recordings, clips, speakers = {}, {}, {}
        words, archived, phones = [], [], []
        for split in ("train", "dev", "test"):
            speaker = f"{split}_speaker"
            speakers[split] = [speaker]
            recordings[split] = {
                "split": split, "speaker_id": speaker, "sample_rate": 16_000, "frames": 80_000,
            }
            clip = make_clip(0, split=split, eligible=split == "train")
            clip.update(recording_id=split, speaker_id=speaker, clip_id=f"{split}@0")
            clips[clip["clip_id"]] = clip
            words.append({
                "Language_ID": "even1259", "File_ID": split, "Speaker_ID": speaker,
                "wd_ID": split, "wd": "a", "start": "0", "end": "0.1",
            })
            phone_id = f"even1259_{split}"
            archived.append({
                "recording_id": split, "speaker_id": speaker, "split": split, "phone": "a",
                "phone_id": phone_id, "start_s": "0", "end_s": "0.1",
            })
            phones.append({
                "ph_ID": phone_id, "ph": "a", "Token_Type": "xsampa", "u_ID": "u",
                "wd_ID": split, "start": "0", "end": "0.1",
            })

        root = Path(self.enterContext(TemporaryDirectory()))
        original, held_out = root / "original", root / "held_out"
        tables = [words, archived, phones]
        archive = recordings, clips, {"speakers_by_split": speakers}
        with patch("evenki.prepare.verify_archive", return_value=archive):
            with patch("evenki.prepare.csv_rows", side_effect=tables + tables):
                prepare(root / "source", original)
                audit = prepare_test(root / "source", held_out)

        self.assertEqual(set(audit["splits"]), {"test"})
        self.assertEqual(audit["splits"]["test"]["available_clips"], 1)
        self.assertEqual(audit["splits"]["test"]["retained_words"], 1)
        self.assertEqual((original / "clips.csv").read_bytes(), (held_out / "clips.csv").read_bytes())
        self.assertFalse((original / "references/test.jsonl").exists())
        self.assertEqual([p.name for p in (held_out / "references").iterdir()], ["test.jsonl"])
        test_manifest = ExcerptManifest(held_out)
        self.assertEqual([row.clip_id for row in test_manifest.test_excerpts()], ["test@0"])
        with self.assertRaises(ValueError):
            test_manifest.development_excerpts()
        with self.assertRaises(ValueError):
            test_manifest.training_excerpts(["train@0"])
        with self.assertRaises(ValueError):
            ExcerptManifest(original).test_excerpts()
        # A development row copied into a test file must still fail the catalog split check.
        (held_out / "references/test.jsonl").write_bytes((original / "references/dev.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            test_manifest.test_excerpts()
