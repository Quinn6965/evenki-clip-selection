# Verify PCM sample values, excerpt boundaries, and the archived Evenki Mel recipe.

import csv
import json
import math
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from evenki.audio import load_recording, log_mel, slice_excerpt


PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT / "archive/data"


# Create exact PCM bytes at 16 kHz so the hand-worked sample values need no resampling.
def write_pcm(path, payload, width, channels=1):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(16_000)
        wav.writeframes(payload)


# Locate an archived five-second array through its public clip ID.
def archived_features(clip_id):
    with (ARCHIVE / "v1/clips.csv").open(encoding="utf-8-sig", newline="") as stream:
        clip = next(row for row in csv.DictReader(stream) if row["clip_id"] == clip_id)
    path = ARCHIVE / "v1/features" / clip["feature_file"]
    return np.load(path, mmap_mode="r")[int(clip["feature_row"])]


class AudioTests(unittest.TestCase):
    # All integer widths should represent the same amplitudes relative to full scale.
    def test_pcm_widths(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "amplitudes.wav"
            for width in (1, 2, 3, 4):
                with self.subTest(width=width):
                    scale = 1 << (8 * width - 1)
                    values = [-scale, 0, scale // 2]
                    if width == 1:
                        payload = bytes(value + 128 for value in values)
                    else:
                        payload = b"".join(value.to_bytes(width, "little", signed=True)
                                           for value in values)
                    write_pcm(path, payload * 160, width)
                    actual = load_recording(path)
                    expected = torch.tensor([-1.0, 0.0, 0.5]).repeat(160)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Left channel 2*i, right channel 0 gives mean sample i before scaling.
    def test_stereo_ramp_and_half_open_cut(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ramp.wav"
            left = 2 * np.arange(900)
            stereo = np.column_stack((left, np.zeros_like(left))).astype("<i2")
            write_pcm(path, stereo.tobytes(), width=2, channels=2)
            recording = load_recording(path)
        cut = slice_excerpt(recording, 13, 414)
        expected = torch.arange(13, 414, dtype=torch.float32) / 32_768
        torch.testing.assert_close(cut, expected, rtol=0, atol=0)

    # Truncation by whole samples must fail even if the remaining bytes are decodable.
    def test_rejects_invalid_wav(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "corrupt.wav"
            write_pcm(path, bytes(1_600), width=2)
            valid = path.read_bytes()
            for payload in (valid[:-128], b"not a waveform"):
                path.write_bytes(payload)
                with self.assertRaises((ValueError, EOFError, wave.Error)):
                    load_recording(path)

    # With no padding, sample 560 completes the second window. Silence reaches the log floor.
    def test_window_count_and_floor(self):
        for length, frames in [(400, 1), (559, 1), (560, 2), (80_000, 498)]:
            with self.subTest(length=length):
                features = log_mel(torch.zeros(length))
                expected = torch.full((frames, 40), math.log(1e-10))
                torch.testing.assert_close(features, expected, rtol=0, atol=2e-6)
                self.assertTrue(features.is_contiguous())

    # Explicit errors keep invalid manifest bounds from silently wrapping or clipping.
    def test_rejects_invalid_lengths_and_bounds(self):
        recording = torch.zeros(80_100)
        for start, end in [(-1, 400), (0, 399), (800, 400), (0, 80_001), (400, 80_101)]:
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                slice_excerpt(recording, start, end)
        for length in (399, 80_001):
            with self.subTest(length=length), self.assertRaises(ValueError):
                log_mel(torch.zeros(length))

    # Replay the archived 44.1 kHz reference through decoding, resampling and all 40 bands.
    def test_reference_clip(self):
        recording_id = "doreco_even1259_2011_Hantayskoye_Ozero_Turskaya_Minna_Dmitriyevna_LR1"
        recording = load_recording(ARCHIVE / "audio" / f"{recording_id}.wav")
        features = log_mel(slice_excerpt(recording, 0, 80_000))
        self.assertEqual(features.shape, (498, 40))
        np.testing.assert_allclose(features.numpy(), archived_features(recording_id + "@0"),
                                   atol=2e-5, rtol=1e-5)

    # This word happens to start on hop 245, so its 24 frames also have archived values.
    def test_manifest_word(self):
        with (PROJECT / "data/ctc_v1/references/train.jsonl").open(encoding="utf-8") as rows:
            span = next(row for row in map(json.loads, rows)
                        if row["word_ids"] == ["even1259_w000002"])
        self.assertEqual((span["start_sample"], span["end_sample"]), (39_200, 43_360))
        recording = load_recording(ARCHIVE / "audio" / f"{span['recording_id']}.wav")
        excerpt = slice_excerpt(recording, span["start_sample"], span["end_sample"])
        self.assertEqual(excerpt.numel(), 4_160)
        features = log_mel(excerpt)
        self.assertEqual(features.shape, (24, 40))
        np.testing.assert_allclose(features.numpy(), archived_features(span["clip_id"])[245:269],
                                   atol=2e-5, rtol=1e-5)
