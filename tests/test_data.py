# Check selected references, training-pool scaling, and variable-length CTC batches.

import csv
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from evenki import BLANK_ID, PHONE_TO_ID
from evenki.audio import load_recording, log_mel
from evenki.data import ExcerptManifest, collate_examples, load_examples


CLIP_SAMPLES = 80_000


def clip(recording, split, start_seconds, *, eligible=True):
    """Create a public catalog row for one five-second clip."""
    start = start_seconds * 16_000
    return {
        "clip_id": f"{recording}@{start_seconds}",
        "recording_id": recording,
        "speaker_id": f"{split}_speaker",
        "split": split,
        "start_sample": start,
        "end_sample": start + CLIP_SAMPLES,
        "speech_fraction": 0.5 if eligible else 0.01,
        "eligible": eligible,
    }


def reference(clip_row, word, start, end, phones):
    """Encode one reference with explicit UTF-8 byte boundaries."""
    row = {key: clip_row[key] for key in ("clip_id", "recording_id", "speaker_id", "split")}
    row.update(
        span_id=f"{row['clip_id']}/{word}", utterance_id="u1",
        start_sample=start, end_sample=end, phones=phones, word_ids=[word],
        phone_ids=[f"{word}_p{number}" for number in range(len(phones))],
    )
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def write_wav(path, samples):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(np.asarray(samples, dtype="<i2").tobytes())


class ExcerptDataTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.directory = Path(folder)
        self.references = self.directory / "references"
        self.references.mkdir()
        self.audio_dir = self.directory / "audio"
        self.audio_dir.mkdir()
        train_first = clip("train_rec", "train", 0)
        train_second = clip("train_rec", "train", 5)
        train_empty = clip("train_rec", "train", 10)
        train_last = clip("train_rec", "train", 15)
        train_quiet = clip("train_rec", "train", 20, eligible=False)
        dev = clip("dev_rec", "dev", 0, eligible=False)
        test = clip("test_rec", "test", 0)

        header = {
            "version": "ctc_v1",
            "vocabulary": {"blank_id": BLANK_ID, "phone_ids": PHONE_TO_ID},
            "rules": {"sample_rate": 16_000, "clip_ms": 5_000},
            "inputs": {"speakers_by_split": {split: [f"{split}_speaker"]
                                             for split in ("train", "dev", "test")}},
        }
        (self.directory / "manifest.json").write_text(json.dumps(header), encoding="utf-8")
        with (self.directory / "clips.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(train_first))
            writer.writeheader()
            writer.writerows([train_first, train_second, train_empty, train_last,
                              train_quiet, dev, test])

        # Put invalid UTF-8 between two selected clips. Reading the full file as
        # JSONL would fail before reaching the later selected clip.
        first = reference(train_first, "wást", 160, 720, ["a:", "tS"])
        first += reference(train_first, "w2", 1_600, 2_640, ["a"])
        invalid = b"\xff deliberately unselected\n"
        last = reference(train_last, "w3", 240_016, 240_816, ["i:"])
        invalid_end = len(first) + len(invalid)
        (self.references / "train.jsonl").write_bytes(first + invalid + last)
        offsets = {
            train_first["clip_id"]: [0, len(first)],
            train_second["clip_id"]: [len(first), invalid_end],
            train_empty["clip_id"]: [invalid_end, invalid_end],
            train_last["clip_id"]: [invalid_end, invalid_end + len(last)],
        }
        (self.references / "train_index.json").write_text(json.dumps(offsets), encoding="utf-8")
        (self.references / "dev.jsonl").write_bytes(reference(dev, "w4", 32, 720, ["n_j"]))
        self.manifest = ExcerptManifest(self.directory)

    def write_audio(self):
        """Place different signals in each clip so selecting the wrong pool changes the scale."""
        index = np.arange(CLIP_SAMPLES)
        clips = [(index * (73 + 26 * clip_number)) % 4096 - 2048
                 for clip_number in range(4)]
        write_wav(self.audio_dir / "train_rec.wav", np.concatenate([*clips, index * 0]))
        write_wav(self.audio_dir / "dev_rec.wav", index % 17 - 8)
        # The test WAV is absent. Neither normalization nor development loading needs it.
        return clips

    def test_training_selection_seeks_only_requested_clip_ranges(self):
        self.assertEqual(self.manifest.eligible_train_clip_ids,
                         ("train_rec@0", "train_rec@10", "train_rec@15", "train_rec@5"))
        self.assertEqual(self.manifest.training_excerpts(["train_rec@10"]), [])
        self.assertEqual(self.manifest.training_excerpts([]), [])
        rows = self.manifest.training_excerpts(["train_rec@15", "train_rec@10", "train_rec@0"])
        self.assertEqual([row.span_id for row in rows],
                         ["train_rec@15/w3", "train_rec@0/wást", "train_rec@0/w2"])
        self.assertEqual([row.phones for row in rows], [("i:",), ("a:", "tS"), ("a",)])
        self.assertTrue(all(row.split == "train" for row in rows))

        for selection in (["train_rec@20"], ["dev_rec@0"], ["test_rec@0"], ["missing@0"],
                          ["train_rec@0", "train_rec@0"]):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                self.manifest.training_excerpts(selection)

    def test_catalog_cannot_move_a_held_out_speaker_into_training(self):
        catalog = self.directory / "clips.csv"
        original = catalog.read_text(encoding="utf-8")
        for split in ("dev", "test"):
            with self.subTest(split=split):
                modified = original.replace(f",{split}_speaker,{split},", f",{split}_speaker,train,")
                self.assertNotEqual(original, modified)
                catalog.write_text(modified, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "speaker|split"):
                    ExcerptManifest(self.directory)

    def test_public_audio_needs_no_references_and_includes_empty_clips(self):
        signals = self.write_audio()
        self.references.rename(self.directory / "hidden")
        manifest = ExcerptManifest(self.directory)
        self.assertEqual(len(manifest.eligible_train_clips), 4)
        requested = ["train_rec@10", "train_rec@5"]
        cuts = list(manifest.training_waveforms(requested, self.audio_dir))
        self.assertEqual([clip.clip_id for clip, waveform in cuts], requested)
        self.assertEqual(cuts[0][0].speech_fraction, 0.5)
        np.testing.assert_array_equal(cuts[0][1].numpy(), signals[2] / 32768)
        for invalid in ("train_rec@20", "dev_rec@0", "test_rec@0"):
            with self.assertRaises(ValueError):
                list(manifest.training_waveforms([invalid], self.audio_dir))

    def test_normalization_uses_all_eligible_training_frames_and_no_other_split(self):
        training_clips = self.write_audio()
        # Directly stack each known waveform's full-clip features as the statistics oracle.
        frames = torch.cat([
            log_mel(torch.tensor(samples, dtype=torch.float32) / 32_768)
            for samples in training_clips
        ]).double()
        with patch("evenki.data.load_recording", wraps=load_recording) as reader:
            initial = self.manifest.fit_normalization(self.audio_dir)
        reader.assert_called_once_with(self.audio_dir / "train_rec.wav")
        self.assertEqual(initial.frame_count, 4 * 498)
        torch.testing.assert_close(initial.mean, frames.mean(dim=0).float())
        torch.testing.assert_close(initial.std, frames.std(dim=0, correction=0).clamp_min(1e-5).float())

        # Quiet development excerpts use the fixed training-scale transform.
        rows = self.manifest.development_excerpts()
        self.assertEqual([(row.clip_id, row.phones) for row in rows], [("dev_rec@0", ("n_j",))])
        [example] = load_examples(rows, self.audio_dir, initial)
        dev = load_recording(self.audio_dir / "dev_rec.wav")
        expected = (log_mel(dev[32:720]) - initial.mean) / initial.std
        torch.testing.assert_close(example.features, expected)

        write_wav(self.audio_dir / "dev_rec.wav", np.zeros(CLIP_SAMPLES))
        (self.references / "dev.jsonl").write_bytes(b"\xff changed development reference\n")
        repeated = self.manifest.fit_normalization(self.audio_dir)
        torch.testing.assert_close(initial.mean, repeated.mean, atol=0, rtol=0)
        torch.testing.assert_close(initial.std, repeated.std, atol=0, rtol=0)
        self.assertEqual(initial.frame_count, repeated.frame_count)

    def test_constant_band_uses_the_scale_floor(self):
        write_wav(self.audio_dir / "train_rec.wav", np.zeros(5 * CLIP_SAMPLES))
        normalization = self.manifest.fit_normalization(self.audio_dir)
        torch.testing.assert_close(normalization.std, torch.full((40,), 1e-5), atol=0, rtol=0)
        silence = log_mel(torch.zeros(CLIP_SAMPLES))
        torch.testing.assert_close(normalization.apply(silence), torch.zeros_like(silence),
                                   atol=0, rtol=0)

    def test_mixed_length_batch_preserves_values_lengths_and_phone_tokens(self):
        self.write_audio()
        normalization = self.manifest.fit_normalization(self.audio_dir)
        rows = self.manifest.training_excerpts(["train_rec@0"])
        with patch("evenki.data.load_recording", wraps=load_recording) as reader:
            short, long = load_examples(rows, self.audio_dir, normalization)
        reader.assert_called_once_with(self.audio_dir / "train_rec.wav")

        single = collate_examples([short])
        mixed = collate_examples([long, short])
        self.assertEqual(tuple(mixed.features.shape), (2, 5, 40))
        self.assertEqual(tuple(single.features.shape), (1, 2, 40))
        self.assertEqual(mixed.excerpts, (rows[1], rows[0]))
        torch.testing.assert_close(mixed.features[0], long.features, atol=0, rtol=0)
        torch.testing.assert_close(mixed.features[1, :2], single.features[0], atol=0, rtol=0)
        torch.testing.assert_close(mixed.features[1, 2:], torch.zeros(3, 40), atol=0, rtol=0)
        torch.testing.assert_close(mixed.frame_lengths, torch.tensor([5, 2]))
        torch.testing.assert_close(mixed.target_lengths, torch.tensor([1, 2]))
        torch.testing.assert_close(mixed.targets,
                                   torch.tensor([PHONE_TO_ID[p] for p in ("a", "a:", "tS")]))


if __name__ == "__main__":
    unittest.main()
