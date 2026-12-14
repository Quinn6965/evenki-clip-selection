"""Load frozen excerpts, fit training-audio scaling, and assemble CTC batches."""

import csv
import json
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from . import BLANK_ID, CLIP_MS, PHONE_TO_ID, SAMPLE_RATE
from .audio import MAX_SAMPLES, MEL_BANDS, WINDOW_SAMPLES, load_recording, log_mel, slice_excerpt
from .prepare import PROJECT
from .xlsr import extract_xlsr


MIN_BAND_STD = 1e-5  # Match the archive's floor for a constant or very quiet band.


@dataclass(frozen=True)
class Clip:
    """Public bounds and acoustic metadata for one whole five-second clip."""

    clip_id: str
    recording_id: str
    speaker_id: str
    split: str
    start_sample: int
    end_sample: int
    eligible: bool
    speech_fraction: float | None


@dataclass(frozen=True)
class Excerpt:
    """One labeled span on the 16 kHz clock, with its original annotations."""

    span_id: str
    clip_id: str
    recording_id: str
    speaker_id: str
    split: str
    start_sample: int
    end_sample: int
    phones: tuple[str, ...]
    word_ids: tuple[str, ...]
    phone_ids: tuple[str, ...]  # Source annotation IDs, separate from CTC class IDs.


@dataclass(frozen=True)
class MelNormalization:
    """Per-band population statistics shared by training, development, and inference."""

    mean: torch.Tensor
    std: torch.Tensor
    frame_count: int

    def __post_init__(self):
        for statistic in (self.mean, self.std):
            if statistic.shape != (MEL_BANDS,) or not torch.isfinite(statistic).all():
                raise ValueError(f"Expected {MEL_BANDS} finite values per Mel statistic")
        if self.frame_count < 1 or (self.std <= 0).any():
            raise ValueError("Mel normalization needs a positive frame count and band scales")

    def apply(self, features: torch.Tensor) -> torch.Tensor:
        """Standardize a frame-by-band tensor with the fixed training statistics."""
        if features.ndim != 2 or features.shape[1] != MEL_BANDS:
            raise ValueError(f"Expected features with shape [frames, {MEL_BANDS}]")
        return (features - self.mean) / self.std


class ExcerptManifest:
    """Read public clip metadata and reveal reference rows through explicit methods."""

    def __init__(self, manifest_dir: str | Path):
        directory = Path(manifest_dir)
        manifest = json.loads((directory / "manifest.json").read_bytes())
        rules = manifest.get("rules", {})
        if (
            manifest.get("version") != "ctc_v1" or rules.get("sample_rate") != SAMPLE_RATE
            or rules.get("clip_ms") != CLIP_MS
        ):
            raise ValueError(f"Unsupported Evenki manifest version or audio clock in {directory}")
        if manifest.get("vocabulary") != {"blank_id": BLANK_ID, "phone_ids": PHONE_TO_ID}:
            raise ValueError(f"Vocabulary in {directory} does not match the Evenki CTC inventory")
        reference_splits = rules.get("reference_splits", ["train", "dev"])
        if reference_splits not in (["train", "dev"], ["test"]):
            raise ValueError("Test references must be separate from training and development")
        self._test_only = reference_splits == ["test"]

        speakers_by_split = manifest.get("inputs", {}).get("speakers_by_split", {})
        speaker_splits = {}
        for split in ("train", "dev", "test"):
            for speaker in speakers_by_split.get(split, ()):
                if speaker in speaker_splits:
                    raise ValueError(f"Repeated speaker {speaker!r} in frozen split assignments")
                speaker_splits[speaker] = split

        self._references = directory / "references"
        self._clips = _read_clips(directory / "clips.csv", speaker_splits)
        eligible = (clip for clip in self._clips.values() if clip.split == "train" and clip.eligible)
        self._eligible_train_clips = tuple(sorted(eligible, key=lambda clip: clip.clip_id))

    @property
    def eligible_train_clips(self) -> tuple[Clip, ...]:
        """Public training pool in clip-ID order, independent of the references."""
        return self._eligible_train_clips

    @property
    def eligible_train_clip_ids(self) -> tuple[str, ...]:
        """Sorted public IDs for seeded selection, including clips with no references."""
        return tuple(clip.clip_id for clip in self._eligible_train_clips)

    @property
    def train_clip_speakers(self) -> dict[str, str]:
        """Public selection metadata. No annotation counts or excerpt boundaries."""
        return {clip.clip_id: clip.speaker_id for clip in self._eligible_train_clips}

    @property
    def eligible_train_recording_ids(self) -> tuple[str, ...]:
        # These are the recordings used to fit the training-pool normalization.
        return tuple(sorted({clip.recording_id for clip in self._eligible_train_clips}))

    def _selected_train_clips(self, clip_ids: Sequence[str]) -> list[Clip]:
        """Check eligibility before opening any audio or references."""
        if isinstance(clip_ids, str):
            raise ValueError("Pass a sequence of selected training clip IDs")
        clip_ids = tuple(clip_ids)
        if len(set(clip_ids)) != len(clip_ids):
            raise ValueError("Repeated training clip ID in the selection")
        clips = []
        for clip_id in clip_ids:
            clip = self._clips.get(clip_id)
            if clip is None or clip.split != "train" or not clip.eligible:
                raise ValueError(f"Not an eligible training clip: {clip_id!r}")
            clips.append(clip)
        return clips

    def training_waveforms(
        self, clip_ids: Sequence[str], audio_dir: str | Path = PROJECT / "archive/data/audio",
    ) -> Iterator[tuple[Clip, torch.Tensor]]:
        """Yield whole clips grouped by recording, without opening the label index."""
        clips = self._selected_train_clips(clip_ids)
        for position, waveform in _waveforms_by_recording(clips, audio_dir):
            yield clips[position], waveform

    def training_excerpts(self, clip_ids: Sequence[str]) -> list[Excerpt]:
        """Seek only selected clips' UTF-8 ranges, in the supplied clip order."""
        if self._test_only:
            raise ValueError("Training requires the original train/dev manifest")
        clips = self._selected_train_clips(clip_ids)
        if not clips:
            return []

        index = json.loads((self._references / "train_index.json").read_bytes())
        path = self._references / "train.jsonl"
        size = path.stat().st_size
        excerpts = []
        # Unbuffered reads keep bytes outside the requested ranges unread.
        with path.open("rb", buffering=0) as stream:
            for clip in clips:
                clip_id = clip.clip_id
                bounds = index.get(clip_id)
                if (
                    not isinstance(bounds, list) or len(bounds) != 2
                    or any(type(bound) is not int for bound in bounds)
                    or not 0 <= bounds[0] <= bounds[1] <= size
                ):
                    raise ValueError(f"Invalid training reference range for clip {clip_id!r}")
                start, end = bounds
                if start == end:  # The eligible clip costs its full budget but has no targets.
                    continue
                stream.seek(start)
                payload = stream.read(end - start)
                if len(payload) != end - start or not payload.endswith(b"\n"):
                    raise ValueError(f"Incomplete training reference range for clip {clip_id!r}")
                for line in payload.splitlines():
                    excerpts.append(self._parse_reference(line, "train", clip_id))
        return excerpts

    def development_excerpts(self) -> list[Excerpt]:
        """Load the frozen development references, including those in quiet clips."""
        if self._test_only:
            raise ValueError("Development requires the original train/dev manifest")
        with (self._references / "dev.jsonl").open("rb") as stream:
            return [self._parse_reference(line, "dev") for line in stream]

    def test_excerpts(self) -> list[Excerpt]:
        """Load held-out references only from the separate Stage 4 manifest."""
        if not self._test_only:
            raise ValueError("Use the separate test manifest for held-out evaluation")
        with (self._references / "test.jsonl").open("rb") as stream:
            return [self._parse_reference(line, "test") for line in stream]

    def _parse_reference(self, line: bytes, split: str, selected_id: str | None = None) -> Excerpt:
        try:
            row = json.loads(line)
            clip_id = row["clip_id"]
            if selected_id is not None and clip_id != selected_id:
                raise ValueError(f"indexed row belongs to clip {clip_id!r}")
            clip = self._clips[clip_id]
            if (
                clip.split != split or row["split"] != split
                or row["recording_id"] != clip.recording_id or row["speaker_id"] != clip.speaker_id
            ):
                raise ValueError(f"speaker, recording, or split mismatch for clip {clip_id!r}")
            start, end = row["start_sample"], row["end_sample"]
            if (
                type(start) is not int or type(end) is not int
                or not clip.start_sample <= start < end <= clip.end_sample
                or end - start < WINDOW_SAMPLES
            ):
                raise ValueError(f"invalid sample bounds for span {row['span_id']!r}")
            phones = row["phones"]
            if (
                not isinstance(phones, list) or not phones
                or any(phone not in PHONE_TO_ID for phone in phones)
            ):
                raise ValueError(f"invalid X-SAMPA tokens for span {row['span_id']!r}")
            return Excerpt(
                row["span_id"], clip_id, clip.recording_id, clip.speaker_id, split,
                start, end, tuple(phones), tuple(row["word_ids"]), tuple(row["phone_ids"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            location = selected_id if selected_id is not None else f"{split}.jsonl"
            raise ValueError(f"Invalid {split} reference in {location}: {error}") from error

    def fit_normalization(self, audio_dir: str | Path) -> MelNormalization:
        """Fit one scaler from all eligible five-second training clips using audio alone."""
        if not self._eligible_train_clips:
            raise ValueError("Cannot fit Mel normalization without eligible training clips")

        frame_count = 0
        frame_sum = torch.zeros(MEL_BANDS, dtype=torch.float64)
        squared_sum = torch.zeros_like(frame_sum)
        for _, waveform in _waveforms_by_recording(self._eligible_train_clips, audio_dir):
            values = log_mel(waveform).double()
            frame_count += values.shape[0]
            frame_sum += values.sum(dim=0)
            squared_sum += values.square().sum(dim=0)

        # The population variance is E[x^2] - E[x]^2. Accumulate in float64
        # and floor the variance before taking its square root.
        mean = frame_sum / frame_count
        variance = squared_sum / frame_count - mean.square()
        std = variance.clamp_min(MIN_BAND_STD ** 2).sqrt()
        return MelNormalization(mean.float(), std.float(), frame_count)


def _read_clips(path: Path, speaker_splits: dict[str, str]) -> dict[str, Clip]:
    clips = {}
    recording_speakers = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            clip_id = row["clip_id"]
            recording, speaker, split = row["recording_id"], row["speaker_id"], row["split"]
            start, end = int(row["start_sample"]), int(row["end_sample"])
            eligible = row["eligible"]
            fraction = None
            if "speech_fraction" in row:
                fraction = float(row["speech_fraction"])
                if not 0 <= fraction <= 1:
                    raise ValueError(f"Invalid activity fraction for clip {clip_id!r}")
            if (
                not clip_id or clip_id in clips or not recording or not speaker
                or Path(recording).name != recording or recording in {".", ".."}
                or split not in {"train", "dev", "test"} or eligible not in {"True", "False"}
                or start < 0 or end - start != MAX_SAMPLES
            ):
                raise ValueError(f"Invalid public clip metadata for {clip_id!r} in {path}")
            if (
                speaker_splits.get(speaker) != split
                or recording_speakers.setdefault(recording, speaker) != speaker
            ):
                raise ValueError(f"Frozen speaker or recording split mismatch in clip {clip_id!r}")
            clips[clip_id] = Clip(
                clip_id, recording, speaker, split, start, end, eligible == "True", fraction,
            )
    return clips


def _waveforms_by_recording(
    intervals: Sequence[Clip | Excerpt], audio_dir: str | Path,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Yield original positions and waveform cuts, reusing each resampled recording."""
    by_recording = defaultdict(list)
    for position, interval in enumerate(intervals):
        by_recording[interval.recording_id].append((position, interval))

    directory = Path(audio_dir)
    for recording_id, entries in by_recording.items():
        recording = load_recording(directory / f"{recording_id}.wav")
        for position, interval in entries:
            try:
                audio = slice_excerpt(recording, interval.start_sample, interval.end_sample)
            except ValueError as error:
                message = f"Cannot cut audio for clip {interval.clip_id!r}: {error}"
                raise ValueError(message) from error
            yield position, audio


@dataclass(frozen=True)
class Example:
    excerpt: Excerpt
    features: torch.Tensor
    target: torch.Tensor
    ctc_frames: int | None = None  # Only XLS-R stores features on a different grid.


def load_examples(
    excerpts: Sequence[Excerpt], audio_dir: str | Path, normalization: MelNormalization | None,
    *, xlsr_encoder: torch.nn.Module | None = None,
) -> list[Example]:
    """Materialize log-Mels or frozen XLS-R vectors in caller order."""
    if (normalization is None) == (xlsr_encoder is None):
        raise ValueError("Supply either log-Mel normalization or a frozen XLS-R encoder")
    by_position = {}
    for position, waveform in _waveforms_by_recording(excerpts, audio_dir):
        excerpt = excerpts[position]
        target = torch.tensor([PHONE_TO_ID[phone] for phone in excerpt.phones], dtype=torch.long)
        try:
            if xlsr_encoder is None:
                features = normalization.apply(log_mel(waveform))
                example = Example(excerpt, features, target)
            else:
                features, ctc_frames = extract_xlsr(xlsr_encoder, waveform)
                example = Example(excerpt, features, target, ctc_frames)
        except ValueError as error:
            raise ValueError(f"Cannot extract features for excerpt {excerpt.span_id!r}: {error}") from error
        by_position[position] = example
    return [by_position[position] for position in range(len(excerpts))]


@dataclass(frozen=True)
class Batch:
    """Batch-first features, concatenated CTC targets, and the unpadded lengths."""

    features: torch.Tensor
    frame_lengths: torch.Tensor
    targets: torch.Tensor
    target_lengths: torch.Tensor
    excerpts: tuple[Excerpt, ...]


def collate_examples(examples: Sequence[Example]) -> Batch:
    """Pad native features and carry each excerpt's length on the CTC grid."""
    if not examples:
        raise ValueError("Cannot collate an empty batch of excerpts")
    features = [example.features for example in examples]
    targets = [example.target for example in examples]
    frame_lengths = []
    for example in examples:
        length = example.ctc_frames
        if length is None:
            length = example.features.shape[0]
        frame_lengths.append(length)
    return Batch(
        features=pad_sequence(features, batch_first=True),
        frame_lengths=torch.tensor(frame_lengths, dtype=torch.long),
        targets=torch.cat(targets),
        target_lengths=torch.tensor([target.numel() for target in targets], dtype=torch.long),
        excerpts=tuple(example.excerpt for example in examples),
    )
