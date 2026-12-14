"""Exercise training, checkpoint selection, and WAV-only transcription."""

import json
import subprocess
import sys
import unittest
import wave
from pathlib import Path
from shutil import copy2, copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from evenki import PHONE_TO_ID, SAMPLE_RATE, SYMBOLS
from evenki.audio import MAX_SAMPLES, WINDOW_SAMPLES
from evenki.checkpoint import checkpoint_payload, load_checkpoint
from evenki.model import XLSRCTC
from evenki.prepare import sha256, write_json, write_manifest
from evenki.train import _manifest_inputs, _wav_fingerprints
from evenki.xlsr import xlsr_frontend_settings


PROJECT = Path(__file__).resolve().parents[1]


def _command(directory, module, *arguments):
    # Run the module as a user would and capture stdout separately from errors.
    return subprocess.run(
        [sys.executable, "-B", "-m", module, *map(str, arguments)],
        cwd=directory, capture_output=True, text=True, timeout=60,
    )


def _write_silence(path, samples, rate=SAMPLE_RATE):
    # Silence gives an exactly zero feature after fitting on silent clips.
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, samples, "NONE", "not compressed"))
        output.writeframes(bytes(2 * samples))


def _clip(split, start_seconds):
    # Match the public catalog schema with one synthetic recording per split.
    start = start_seconds * SAMPLE_RATE
    return {
        "clip_id": f"{split}@{start_seconds}",
        "recording_id": split,
        "speaker_id": f"{split}_speaker",
        "split": split,
        "start_sample": start,
        "end_sample": start + MAX_SAMPLES,
        "speech_fraction": 0.5 if split == "train" else 0.0,
        "eligible": split == "train",
    }


def _span(clip, name, offset, phones):
    # A one-window reference exposes whether repeated targets are excluded from loss.
    start = clip["start_sample"] + offset
    return {
        **{key: clip[key] for key in ("clip_id", "recording_id", "speaker_id", "split")},
        "span_id": f"{clip['clip_id']}/{name}",
        "utterance_id": name,
        "start_sample": start,
        "end_sample": start + WINDOW_SAMPLES,
        "phones": phones,
        "word_ids": [name],
        "phone_ids": [f"{name}_p{index}" for index in range(len(phones))],
    }


class CommandTests(unittest.TestCase):
    def test_xlsr_checkpoint_requires_the_training_encoder(self):
        with TemporaryDirectory() as temporary:
            weights = Path(temporary) / "encoder.pth"
            weights.write_bytes(b"training encoder fixture")
            checkpoint = Path(temporary) / "best.pt"
            original = XLSRCTC()
            settings = xlsr_frontend_settings(sha256(weights))
            torch.save(checkpoint_payload(original, None, xlsr_frontend=settings), checkpoint)

            with self.assertRaisesRegex(ValueError, "--xlsr-weights"):
                load_checkpoint(checkpoint)
            with patch("evenki.checkpoint.load_encoder") as load_encoder:
                restored, encoder = load_checkpoint(checkpoint, xlsr_weights=weights)
                load_encoder.assert_called_once_with(weights)
                self.assertIs(encoder, load_encoder.return_value)
                torch.testing.assert_close(restored.projection.weight, original.projection.weight)
                weights.write_bytes(b"different encoder fixture")
                with self.assertRaisesRegex(ValueError, "weight hash"):
                    load_checkpoint(checkpoint, xlsr_weights=weights)
                load_encoder.assert_called_once_with(weights)

    @classmethod
    def setUpClass(cls):
        # Save one real two-epoch run for all output and CLI assertions.
        cls.directory = Path(cls.enterClassContext(TemporaryDirectory()))
        manifest, audio = cls.directory / "manifest", cls.directory / "audio"
        manifest.mkdir()
        audio.mkdir()

        first, empty, unselected = [_clip("train", start) for start in (0, 5, 10)]
        dev = _clip("dev", 0)
        clips = {clip["clip_id"]: clip for clip in (first, empty, unselected, dev)}
        spans = {
            "train": [
                _span(first, "train_one", 0, ["a"]),
                _span(first, "train_repeat", 800, ["tS", "tS"]),
                _span(unselected, "unselected_repeat", 0, ["o:", "o:"]),
            ],
            "dev": [
                _span(dev, "dev_one", 0, ["tS"]),
                _span(dev, "dev_repeat", 800, ["a:", "a:"]),
            ],
        }
        wav_samples = {"train": 3 * MAX_SAMPLES, "dev": MAX_SAMPLES}
        for recording, samples in wav_samples.items():
            _write_silence(audio / f"{recording}.wav", samples)
        frontend_spec = PROJECT / "archive/data/v1/frontend.json"
        provenance = {
            "frontend": json.loads(frontend_spec.read_text(encoding="utf-8")),
            "speakers_by_split": {
                "train": ["train_speaker"], "dev": ["dev_speaker"], "test": [],
            },
            "wav_sha256": {
                recording: sha256(audio / f"{recording}.wav") for recording in wav_samples
            },
        }
        write_manifest(manifest, clips, spans, {}, provenance)

        # The empty selected clip still counts toward the ten-second budget.
        selection = cls.directory / "selection.txt"
        cls.selected = [empty["clip_id"], first["clip_id"]]
        selection.write_text("\n".join(cls.selected) + "\n", encoding="utf-8")
        cls.run_dir = cls.directory / "run"
        cls.train_arguments = (
            "--manifest", manifest, "--audio-dir", audio, "--train-clips", selection,
            "--seed", 398, "--model", "linear", "--epochs", 2, "--run-dir", cls.run_dir,
        )
        run = _command(PROJECT, "evenki.train", *cls.train_arguments)
        if run.returncode != 0:
            raise AssertionError(f"Training CLI exited {run.returncode}\n{run.stdout}\n{run.stderr}")

        # Place the Python package beside only the two data inputs for inference.
        cls.inference = cls.directory / "inference"
        package = cls.inference / "evenki"
        package.mkdir(parents=True)
        for source in (PROJECT / "evenki").glob("*.py"):
            copy2(source, package / source.name)
        copy2(cls.run_dir / "best.pt", cls.inference / "recognizer.pt")
        _write_silence(cls.inference / "excerpt.wav", 2 * WINDOW_SAMPLES, 2 * SAMPLE_RATE)

    def _read_output(self, name):
        # Read the actual JSON files emitted by training.
        return json.loads((self.run_dir / name).read_text(encoding="utf-8"))

    def test_training_records_ties_losses_and_full_development_scores(self):
        # Two short updates on silence preserve the greedy sequence across both epochs.
        config, history = self._read_output("config.json"), self._read_output("history.json")
        development, summary = self._read_output("development.json"), self._read_output("summary.json")
        self.assertEqual(config["selected_clip_ids"], self.selected)
        self.assertEqual(config["annotation_seconds"], 10)
        self.assertEqual(config["manifest_version"], "ctc_v1")
        fingerprints = config["input_fingerprints"]
        self.assertEqual(fingerprints["used_wav_sha256"], {
            split: sha256(self.directory / "audio" / f"{split}.wav") for split in ("train", "dev")
        })
        self.assertEqual(fingerprints["train_clips_sha256"], sha256(self.directory / "selection.txt"))
        self.assertEqual(len(fingerprints["selected_references_sha256"]), 64)
        settings = config["settings"]
        self.assertEqual(settings["optimizer"], "AdamW")
        self.assertEqual(settings["batch_size"], 8)
        self.assertEqual(settings["learning_rate"], 0.0003)
        self.assertEqual(settings["weight_decay"], 0.01)
        self.assertEqual([row["epoch"] for row in history], [1, 2])
        self.assertEqual(history[0]["dev_per"], history[1]["dev_per"])
        self.assertNotEqual(history[0]["train_loss"], history[1]["train_loss"])
        for row in history:
            self.assertEqual(row["optimizer_updates"], 1)
            self.assertGreater(row["training_seconds"], 0)
            self.assertGreater(row["validation_seconds"], 0)
            self.assertEqual([row[key] for key in (
                "train_feasible", "train_infeasible", "dev_feasible", "dev_infeasible",
            )], [1, 1, 1, 1])
        self.assertEqual(summary["best_epoch"], 1)
        self.assertEqual(development["epoch"], 1)
        self.assertGreater(summary["runtime_seconds"], 0)
        self.assertTrue(0 < summary["feature_seconds"] <= summary["data_setup_seconds"])

        # In one frame the CTC loss for the only feasible dev target is -log p(tS).
        checkpoint = torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["epoch"], 1)
        bias = checkpoint["model"]["state_dict"]["head.bias"]
        expected_loss = -bias.log_softmax(dim=0)[PHONE_TO_ID["tS"]].item()
        self.assertAlmostEqual(history[0]["dev_loss"], expected_loss, places=6)

        # One-frame predictions can match at most one token in each reference.
        rows = development["predictions"]
        self.assertEqual([row["span_id"] for row in rows], ["dev@0/dev_one", "dev@0/dev_repeat"])
        self.assertTrue(all(len(row["prediction"]) <= 1 for row in rows))
        matched = sum(bool(row["prediction"]) and row["prediction"][0] in row["reference"] for row in rows)
        pooled = development["pooled"]
        self.assertEqual(pooled["reference_phones"], 3)
        self.assertEqual(pooled["per"], (3 - matched) / 3)
        self.assertEqual(summary["best_dev_per"], pooled["per"])

    def test_fresh_run_directory_preserves_existing_outputs(self):
        # A repeated command needs a new directory and leaves prior bytes intact.
        before = {path.name: sha256(path) for path in self.run_dir.iterdir() if path.is_file()}
        result = _command(PROJECT, "evenki.train", *self.train_arguments)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr.lower(), "exist|fresh")
        after = {path.name: sha256(path) for path in self.run_dir.iterdir() if path.is_file()}
        self.assertEqual(before, after)

    def test_training_requires_manifest_frontend_and_wav_pins(self):
        # Remove pins from the synthetic fixture, leaving its verified copy intact.
        manifest = copytree(self.directory / "manifest", self.directory / "missing_pins")
        header_path = manifest / "manifest.json"
        header = json.loads(header_path.read_bytes())
        clip_hash = header["output_sha256"].pop("clips.csv")
        write_json(header_path, header)
        with self.assertRaisesRegex(ValueError, "clips.csv"):
            _manifest_inputs(manifest)

        header["output_sha256"]["clips.csv"] = clip_hash
        del header["inputs"]["frontend"]["hop_samples"]
        write_json(header_path, header)
        with self.assertRaisesRegex(ValueError, "hop_samples"):
            _manifest_inputs(manifest)

        with self.assertRaisesRegex(ValueError, "train.wav"):
            _wav_fingerprints(self.directory / "audio", {"train"}, {})

    def test_transcription_uses_only_wav_and_checkpoint(self):
        # The 32 kHz input resamples to the same one-window silence used in development.
        self.assertEqual(
            {path.name for path in self.inference.iterdir() if path.is_file()},
            {"excerpt.wav", "recognizer.pt"},
        )
        result = _command(
            self.inference, "evenki.transcribe", "--wav", "excerpt.wav",
            "--checkpoint", "recognizer.pt",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertIsInstance(output, list)
        self.assertTrue(all(phone in SYMBOLS for phone in output))
        self.assertEqual(output, self._read_output("development.json")["predictions"][0]["prediction"])

    def test_transcription_rejects_audio_shorter_than_one_window(self):
        # A short PCM WAV gets a length error on stderr instead of a JSON prediction.
        short_wav = self.directory / "short.wav"
        _write_silence(short_wav, WINDOW_SAMPLES - 1)
        result = _command(
            self.inference, "evenki.transcribe", "--wav", short_wav,
            "--checkpoint", "recognizer.pt",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(str(WINDOW_SAMPLES), result.stderr)


if __name__ == "__main__":
    unittest.main()
