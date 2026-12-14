# Build the Evenki clip catalog and separate Stage 1 or Stage 4 references.
# The archive supplies the inputs. Only the selected output directory is published.

import argparse
import csv
import hashlib
import io
import json
import platform
import tempfile
import wave
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import BLANK_ID, CLIP_MS, PHONE_TO_ID, SAMPLE_RATE, SYMBOLS


PROJECT = Path(__file__).resolve().parents[1]
MAX_GAP_MS = 250
SAMPLES_PER_MS = SAMPLE_RATE // 1_000
REFERENCE_SPLITS = ("train", "dev")


# These fingerprints pin the archived inputs used by the excerpt builder.
ARCHIVE_MANIFEST_SHA256 = {
    "source_audit.json": "4e383106f58f36b01df11ce955dfe8f3daf8ed48de47a9030ea87c00c14cfd0e",
    "recordings.csv": "8f0c06168a095c378bc1513bf5253360deda6e9875341f800a46faf7dc0c7844",
    "phones.csv": "a7a1dc26cd1013d974623b5108dd8c3c49fb678813af79226d99e1d2d10fe303",
    "splits.json": "283d3c2328a6152f9a8d6da11e51bc81bbafb7a3c8c01da469ed9f3a6f28eff8",
    "clips.csv": "f9ef2cb2cb64f1fe8266df9a3fa57a7d86c1e8fdbffed406ae3447f9fee53ec0",
    "frontend.json": "3d51bbd5163eb8b5c01a6869e446c675fc1c13c835b58c9b2f78652e5ae961be",
}
ARCHIVE_SPLIT_SIZES = {"train": 14, "dev": 4, "test": 5}


# Hash bytes directly so line endings and archive packaging are verified too.
def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# Stream the known CSV member of a ZIP without extracting it to disk.
def csv_rows(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            with archive.open(path.stem) as binary:
                with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
                    yield from csv.DictReader(stream)
    else:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


# Stop before publishing anything if an archive input differs from the pin.
def _verify_hash(path, expected):
    observed = sha256(path)
    if observed != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, found {observed}"
        )


# A recording and all its clips inherit a single frozen speaker assignment.
def _speaker_splits(splits):
    sizes = {split: len(speakers) for split, speakers in splits.items()}
    if sizes != ARCHIVE_SPLIT_SIZES:
        raise ValueError(f"Unexpected frozen speaker split sizes: {sizes}")
    membership = {}
    for split, speakers in splits.items():
        for speaker in speakers:
            if not speaker or speaker in membership:
                raise ValueError(f"Empty or repeated speaker in the frozen split: {speaker!r}")
            membership[speaker] = split
    return membership


# Compare decoded WAV header fields to the archive's audited native clock.
def _verify_wav(path, row):
    _verify_hash(path, row["sha256"])
    keys = ("frames", "sample_rate", "channels", "sample_width_bytes")
    expected = tuple(int(row[key]) for key in keys)
    with wave.open(str(path), "rb") as stream:
        observed = (
            stream.getnframes(), stream.getframerate(), stream.getnchannels(),
            stream.getsampwidth(),
        )
        if stream.getcomptype() != "NONE" or min(observed) < 1 or observed != expected:
            raise ValueError(f"WAV header does not match the archived metadata: {path}")
    frames, rate, _, _ = observed
    if float(row["duration_s"]) != frames / rate:
        raise ValueError(f"WAV duration does not match the archived metadata: {path}")


# Keep full recording rows for the source joins and validate the audio independently.
def _verify_recordings(data, membership, source_audit):
    recordings = {}
    pcm_hashes = set()
    for row in csv_rows(data / "v1" / "recordings.csv"):
        recording = row["recording_id"]
        speaker = row["speaker_id"]
        if not recording or recording in recordings or membership.get(speaker) != row["split"]:
            raise ValueError(f"Duplicate recording or inconsistent frozen split: {recording!r}")
        if row["pcm_sha256"] in pcm_hashes:
            raise ValueError(f"Duplicate PCM payload in recording {recording}")
        pcm_hashes.add(row["pcm_sha256"])
        filename = f"{recording}.wav"
        if row["wav_path"] != f"data/audio/{filename}":
            raise ValueError(f"Unexpected archived WAV path for recording {recording}")
        _verify_wav(data / "audio" / filename, row)
        recordings[recording] = row

    recording_counts = Counter(row["split"] for row in recordings.values())
    actual_speakers = {row["speaker_id"] for row in recordings.values()}
    if (
        len(recordings) != source_audit["recordings"]
        or recording_counts != source_audit["recording_counts"]
        or actual_speakers != set(membership)
    ):
        raise ValueError("Recordings do not cover the audited splits and speakers")
    return recordings


# Verify a complete five-second grid on the native clock and export audio-only metadata.
def _read_public_clips(path, recordings, frontend):
    seconds = frontend["clip_seconds"]
    rate = frontend["sample_rate"]
    minimum_activity = frontend["minimum_active_fraction"]
    expected = set()
    for recording, row in recordings.items():
        native_clip_frames = int(row["sample_rate"]) * seconds
        clip_count = int(row["frames"]) // native_clip_frames
        expected.update(f"{recording}@{index * seconds}" for index in range(clip_count))

    clips = {}
    for row in csv_rows(path):
        clip_id = row["clip_id"]
        recording = row["recording_id"]
        start = int(row["start_s"])
        end = int(row["end_s"])
        record = recordings.get(recording)
        if (
            clip_id not in expected or clip_id in clips or clip_id != f"{recording}@{start}"
            or end != start + seconds or record is None
            or row["speaker_id"] != record["speaker_id"] or row["split"] != record["split"]
        ):
            raise ValueError(f"Unexpected clip ID, bounds, or split: {clip_id!r}")

        fraction = float(row["speech_fraction"])
        eligible = fraction >= minimum_activity
        if not 0.0 <= fraction <= 1.0 or row["eligible"] != str(eligible):
            raise ValueError(f"Invalid activity or eligibility for clip {clip_id!r}")
        clips[clip_id] = {
            "clip_id": clip_id,
            "recording_id": recording,
            "speaker_id": row["speaker_id"],
            "split": row["split"],
            "start_sample": start * rate,
            "end_sample": end * rate,
            "speech_fraction": fraction,
            "eligible": eligible,
        }

    missing = expected - clips.keys()
    if missing:
        raise ValueError(f"{len(missing)} expected archive clips are missing, including {min(missing)!r}")
    return clips


# Verify the pinned archive and collect evidence for the versioned output.
def verify_archive(data):
    version = data / "v1"
    for filename, digest in ARCHIVE_MANIFEST_SHA256.items():
        _verify_hash(version / filename, digest)

    audit = json.loads((version / "source_audit.json").read_text(encoding="utf-8"))
    for filename, digest in audit["table_sha256"].items():
        _verify_hash(data / "source" / filename, digest)

    splits = json.loads((version / "splits.json").read_text(encoding="utf-8"))
    frontend = json.loads((version / "frontend.json").read_text(encoding="utf-8"))
    membership = _speaker_splits(splits)
    recordings = _verify_recordings(data, membership, audit)
    clips = _read_public_clips(version / "clips.csv", recordings, frontend)
    provenance = {
        "language": audit["language"],
        "revision": audit["revision"],
        "corpus_citation": audit["corpus_citation"],
        "annotation_license": audit["annotation_license"],
        "audio_license": audit["audio_license"],
        "source_sha256": audit["table_sha256"],
        "archive_manifest_sha256": ARCHIVE_MANIFEST_SHA256.copy(),
        "wav_sha256": {recording: row["sha256"] for recording, row in recordings.items()},
        "split_sha256": ARCHIVE_MANIFEST_SHA256["splits.json"],
        "frontend": frontend,
        "speakers_by_split": splits,
    }
    return recordings, clips, provenance


# Source rows retain their identifiers so every published target can be traced.
@dataclass(frozen=True)
class Phone:
    phone_id: str
    symbol: str
    kind: str
    utterance_id: str
    start_ms: int
    end_ms: int


# Phones are attached to words by source ID before we examine temporal order.
@dataclass
class Word:
    word_id: str
    start_ms: int
    end_ms: int
    phones: list[Phone] = field(default_factory=list)
    form: str = ""


# Parse the source clock exactly. Rounding an off-grid timestamp could move a cut.
def milliseconds(seconds: str) -> int:
    try:
        value = Decimal(seconds) * 1_000
    except InvalidOperation as error:
        raise ValueError(f"Invalid timestamp {seconds!r}") from error
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ValueError(f"Expected nonnegative whole milliseconds, got {seconds!r} s")
    return int(value)


# Build speaker-specific word timelines before phones are attached. Keep all
# Evenki word IDs to distinguish held-out parents from broken foreign keys.
def load_words(data, recordings, exclusions):
    by_recording = defaultdict(list)
    by_word = {}
    known_word_ids = set()
    outside_wav = []
    # The caller chooses either train/dev or the five reserved speakers.
    source_counts = {split: Counter() for split in exclusions}
    for row in csv_rows(data / "source/words.csv.zip"):
        if row["Language_ID"] != "even1259":
            continue
        word_id = row["wd_ID"]
        if not word_id or word_id in known_word_ids:
            raise ValueError(f"Missing or duplicate Evenki word ID {word_id!r}")
        known_word_ids.add(word_id)
        recording_id = row["File_ID"]
        record = recordings[recording_id]
        split = record["split"]
        if split not in source_counts:
            continue
        source_counts[split]["words"] += 1
        if not row["Speaker_ID"]:
            exclusions[split]["speakerless"] += 1
            continue
        if row["Speaker_ID"] != record["speaker_id"]:
            raise ValueError(f"Unexpected speaker for {word_id} in {recording_id}")
        word = Word(word_id, milliseconds(row["start"]), milliseconds(row["end"]), form=row["wd"])
        if word.end_ms <= word.start_ms:
            raise ValueError(f"Nonpositive word interval for {word_id}")
        # Some trailing pause annotations extend beyond the WAV. Preserve their
        # IDs in the audit. Only complete words inside verified clips can be used.
        if word.end_ms * int(record["sample_rate"]) > int(record["frames"]) * 1_000:
            outside_wav.append(word_id)
        by_recording[recording_id].append(word)
        by_word[word_id] = (word, recording_id)

    attach_phones(data, recordings, by_word, known_word_ids, source_counts)
    return by_recording, source_counts, sorted(outside_wav)


# Stream the multilingual phone table once and attach only the requested splits.
# Pop each matched X-SAMPA ID so duplicates and missing source rows are detectable.
def attach_phones(data, recordings, by_word, known_word_ids, source_counts):
    expected = {}
    for row in csv_rows(data / "v1/phones.csv"):
        if row["split"] in source_counts:
            phone_id = row["phone_id"]
            if phone_id in expected:
                raise ValueError(f"Duplicate archived phone {phone_id}")
            expected[phone_id] = row

    seen = set()
    for row in csv_rows(data / "source/phones.csv.zip"):
        phone_id = row["ph_ID"]
        if not phone_id.startswith("even1259_"):
            continue
        word_id = row["wd_ID"]
        if word_id not in known_word_ids:
            raise ValueError(f"Evenki phone {phone_id} has unknown parent {word_id}")
        if word_id not in by_word:
            continue
        word, recording_id = by_word[word_id]
        if phone_id in seen:
            raise ValueError(f"Duplicate source phone {phone_id}")
        seen.add(phone_id)
        phone = Phone(phone_id, row["ph"], row["Token_Type"], row["u_ID"],
                      milliseconds(row["start"]), milliseconds(row["end"]))
        if phone.kind not in {"xsampa", "pause", "label"} or phone.end_ms <= phone.start_ms:
            raise ValueError(f"Invalid phone interval or token type for {phone_id}")
        word.phones.append(phone)
        if phone.kind == "xsampa":
            record = recordings[recording_id]
            archived = expected.pop(phone_id, None)
            if archived is None or (
                archived["recording_id"] != recording_id
                or archived["speaker_id"] != record["speaker_id"]
                or archived["split"] != record["split"]
                or archived["phone"] != phone.symbol
                or milliseconds(archived["start_s"]) != phone.start_ms
                or milliseconds(archived["end_s"]) != phone.end_ms
            ):
                raise ValueError(f"Source and archived phone disagree for {phone_id}")
            if phone.symbol not in PHONE_TO_ID:
                raise ValueError(f"Unknown X-SAMPA phone {phone.symbol!r} in {phone_id}")
            source_counts[record["split"]]["xsampa_phones"] += 1
    if expected:
        raise ValueError(f"{len(expected)} archived phones missing from join, e.g. {next(iter(expected))}")
    for word, _ in by_word.values():
        word.phones.sort(key=lambda p: (p.start_ms, p.end_ms, p.phone_id))


# Give each rejected word one reason. For a lexical word, require its phones to
# cover the complete word, in order, with one utterance ID and no internal holes.
def annotation_problem(word):
    if word.form == "<p:>" or any(p.kind == "pause" for p in word.phones):
        return "pause"
    if word.form.startswith("<<") or any(p.kind == "label" for p in word.phones):
        return "label"
    if not word.phones:
        return "missing_phones"
    previous_end = word.start_ms
    utterance = word.phones[0].utterance_id
    for phone in word.phones:
        if not utterance or phone.utterance_id != utterance:
            return "ambiguous_utterance"
        if phone.start_ms != previous_end or phone.end_ms <= phone.start_ms:
            return "incomplete_phone_coverage"
        previous_end = phone.end_ms
    if previous_end != word.end_ms:
        return "incomplete_phone_coverage"
    return None


# Convert a run of accepted words into one target.
# The first source word uniquely identifies this span within the version.
def span_row(words, clip):
    phones = [phone for word in words for phone in word.phones]
    return {
        "span_id": f"{clip['clip_id']}/{words[0].word_id}",
        "clip_id": clip["clip_id"],
        "recording_id": clip["recording_id"],
        "speaker_id": clip["speaker_id"],
        "split": clip["split"],
        "utterance_id": phones[0].utterance_id,
        "start_sample": words[0].start_ms * SAMPLES_PER_MS,
        "end_sample": words[-1].end_ms * SAMPLES_PER_MS,
        "phones": [phone.symbol for phone in phones],
        "word_ids": [word.word_id for word in words],
        "phone_ids": [phone.phone_id for phone in phones],
    }


# Scan the attributed words of a single recording. Every rejected word breaks
# the current run, even when valid words on either side have the same utterance ID.
def build_spans(recording_id, words, clips, excluded):
    ordered = sorted(words, key=lambda w: (w.start_ms, w.end_ms, w.word_id))
    groups = []
    current = []
    current_clip = None
    furthest_end = -1
    for index, word in enumerate(ordered):
        # The latest earlier end detects nested overlaps. Looking one word ahead
        # also marks the first word involved. Touching endpoints are valid.
        overlaps = word.start_ms < furthest_end or (
            index + 1 < len(ordered) and ordered[index + 1].start_ms < word.end_ms
        )
        furthest_end = max(furthest_end, word.end_ms)
        clip_start = word.start_ms // CLIP_MS * CLIP_MS
        clip_id = f"{recording_id}@{clip_start // 1_000}"
        clip = clips.get(clip_id)
        reason = annotation_problem(word)
        if reason is None:
            if overlaps:
                reason = "overlapping_words"
            elif word.end_ms > clip_start + CLIP_MS:
                reason = "crosses_clip_cut"
            elif clip is None:
                reason = "outside_complete_clips"
            elif clip["split"] == "train" and not clip["eligible"]:
                reason = "ineligible_training_clip"
        if reason:
            excluded[reason] += 1
            current = []
            continue

        if (not current or clip_id != current_clip
                or word.phones[0].utterance_id != current[-1].phones[0].utterance_id
                or word.start_ms - current[-1].end_ms > MAX_GAP_MS):
            current = []
            groups.append((current, clip))
            current_clip = clip_id
        current.append(word)
    return [span_row(group, clip) for group, clip in groups]


# Measure annotation coverage on a split or on one speaker within that split.
# Budget counts whole clips. Excerpt time includes short gaps between words,
# while labeled time sums only the durations of retained X-SAMPA phones.
def coverage(spans, clip_ids, phone_ms):
    used_clips = set()
    phone_counts = dict.fromkeys(SYMBOLS, 0)
    label_ms = 0
    samples = 0
    words = 0
    singles = 0
    for span in spans:
        used_clips.add(span["clip_id"])
        samples += span["end_sample"] - span["start_sample"]
        word_count = len(span["word_ids"])
        words += word_count
        singles += int(word_count == 1)
        for symbol, phone_id in zip(span["phones"], span["phone_ids"], strict=True):
            phone_counts[symbol] += 1
            label_ms += phone_ms[phone_id]
    return {
        "available_clips": len(clip_ids),
        "clips_without_excerpts": len(clip_ids - used_clips),
        "available_clip_minutes": len(clip_ids) * CLIP_MS / 60_000,
        "excerpts": len(spans),
        "excerpt_samples": samples,
        "excerpt_minutes": samples / SAMPLE_RATE / 60,
        "single_word_excerpts": singles,
        "single_word_share": singles / len(spans) if spans else None,
        "retained_words": words,
        "phone_tokens": sum(phone_counts.values()),
        "phone_counts": phone_counts,
        "labeled_phone_ms": label_ms,
    }


# Summarize the requested splits and every frozen speaker, including zero-support phones.
def make_audit(spans, clips, timelines, provenance, source_counts, exclusions, outside_wav):
    phone_ms = {
        phone.phone_id: phone.end_ms - phone.start_ms
        for words in timelines.values() for word in words for phone in word.phones
        if phone.kind == "xsampa"
    }
    audit = {"source_words_extending_past_wav": outside_wav, "splits": {}}
    for split in spans:
        pool = [c for c in clips.values() if c["split"] == split
                and (split != "train" or c["eligible"])]
        summary = coverage(spans[split], {c["clip_id"] for c in pool}, phone_ms)
        summary["source_words"] = source_counts[split]["words"]
        summary["source_xsampa_phones"] = source_counts[split]["xsampa_phones"]
        summary["excluded_words_by_reason"] = exclusions[split]
        if summary["retained_words"] + exclusions[split].total() != summary["source_words"]:
            raise ValueError(f"Retained and excluded words do not account for the {split} source")
        summary["by_speaker"] = {}
        for speaker in sorted(provenance["speakers_by_split"][split]):
            speaker_clips = {c["clip_id"] for c in pool if c["speaker_id"] == speaker}
            speaker_spans = [s for s in spans[split] if s["speaker_id"] == speaker]
            if not speaker_spans:
                raise ValueError(f"Frozen {split} speaker {speaker} has no usable excerpts")
            summary["by_speaker"][speaker] = coverage(speaker_spans, speaker_clips, phone_ms)
        audit["splits"][split] = summary
    return audit


# Fix encoding, key order and line endings for reproducible file digests.
def write_json(path, value):
    content = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    path.write_bytes((content + "\n").encode("utf-8"))


# Store labels by clip. Binary positions are UTF-8 byte offsets. A zero-length
# range means a selected, eligible clip produced no usable words.
def write_references(directory, split, spans, ordered_clips):
    by_clip = defaultdict(list)
    for span in spans:
        by_clip[span["clip_id"]].append(span)
    index = {}
    with (directory / f"{split}.jsonl").open("wb") as stream:
        for clip in ordered_clips:
            if clip["split"] != split or (split == "train" and not clip["eligible"]):
                continue
            clip_id = clip["clip_id"]
            start = stream.tell()
            for span in by_clip.pop(clip_id, []):
                line = json.dumps(span, ensure_ascii=False, sort_keys=True)
                stream.write((line + "\n").encode("utf-8"))
            if split == "train":
                index[clip_id] = [start, stream.tell()]
    if by_clip:
        raise ValueError(f"References assigned to unavailable {split} clip {next(iter(by_clip))}")
    if split == "train":
        write_json(directory / "train_index.json", index)


# Write the public catalog separately from references and their coverage audit.
# The top-level manifest fingerprints every payload file and records its recipe.
def write_manifest(directory, clips, spans, audit, provenance):
    ordered_clips = sorted(clips.values(), key=lambda c: (c["recording_id"], c["start_sample"]))
    with (directory / "clips.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ordered_clips[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered_clips)
    references = directory / "references"
    references.mkdir()
    for split in spans:
        write_references(references, split, spans[split], ordered_clips)
    write_json(directory / "audit.json", audit)
    output_hashes = {
        path.relative_to(directory).as_posix(): sha256(path)
        for path in directory.rglob("*") if path.is_file()
    }
    manifest = {
        "version": "ctc_v1",
        "inputs": provenance,
        "vocabulary": {"blank_id": BLANK_ID, "phone_ids": PHONE_TO_ID},
        "rules": {
            "sample_rate": SAMPLE_RATE, "clip_ms": CLIP_MS, "maximum_gap_ms": MAX_GAP_MS,
            "bounds": "half-open", "utterance_field": "u_ID within recording",
            "speaker_tier": "frozen recording speaker", "reference_splits": list(spans),
            "include_single_words": True, "activity_gate_splits": ["train"],
            "words": "complete X-SAMPA coverage, one clip, no ambiguous overlaps",
            "train_index_ranges": "half-open UTF-8 byte offsets in references/train.jsonl",
        },
        "output_sha256": output_hashes,
    }
    write_json(directory / "manifest.json", manifest)


def prepare(data: Path, output: Path):
    """Build the original Stage 1 train/dev manifest."""
    return _prepare(data, output, REFERENCE_SPLITS)


def prepare_test(data: Path, output: Path):
    """Build only the Stage 4 test references, with the same span rules as development."""
    return _prepare(data, output, ("test",))


# Complete and check the entire build in a sibling staging directory. Renaming it
# publishes the version together and leaves previous builds available for comparison.
def _prepare(data: Path, output: Path, reference_splits):
    data, output = data.resolve(), output.resolve()
    if output.is_relative_to(PROJECT / "archive") or output.is_relative_to(data):
        raise ValueError("Choose an output directory outside the read-only archive inputs")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory; already exists: {output}")
    recordings, clips, provenance = verify_archive(data)
    exclusions = {split: Counter() for split in reference_splits}
    timelines, source_counts, outside_wav = load_words(data, recordings, exclusions)
    spans = {split: [] for split in reference_splits}
    for recording_id in sorted(recordings):
        record = recordings[recording_id]
        split = record["split"]
        if split in reference_splits:
            rows = build_spans(recording_id, timelines[recording_id], clips, exclusions[split])
            spans[split].extend(rows)
    audit = make_audit(spans, clips, timelines, provenance, source_counts, exclusions, outside_wav)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "manifest"
        stage.mkdir()
        write_manifest(stage, clips, spans, audit, provenance)
        stage.rename(output)
    return audit


# The default command reads the local pinned release and publishes data/ctc_v1.
def main():
    parser = argparse.ArgumentParser(description="Prepare verified Evenki CTC clip and excerpt manifests.")
    parser.add_argument("--archive-data", type=Path, default=PROJECT / "archive/data")
    parser.add_argument("--output", type=Path, default=PROJECT / "data/ctc_v1")
    args = parser.parse_args()
    try:
        audit = prepare(args.archive_data, args.output)
    except (OSError, ValueError, KeyError, wave.Error, zipfile.BadZipFile) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    for split, summary in audit["splits"].items():
        print(f"{split}: {summary['excerpts']:,} excerpts, {summary['phone_tokens']:,} phones, "
              f"{summary['excerpt_minutes']:.3f} minutes")
    print(f"Python {platform.python_version()} | {args.output.resolve()}")
    print(f"manifest.json SHA-256: {sha256(args.output / 'manifest.json')}")


if __name__ == "__main__":
    main()
