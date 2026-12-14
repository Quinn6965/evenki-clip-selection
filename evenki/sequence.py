"""Decode CTC frame predictions and score X-SAMPA sequences by edit distance."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from operator import index

import torch

from . import BLANK_ID, PHONE_TO_ID, SYMBOLS
from .data import Excerpt


# Frozen from development support before the three Stage 2 qualification seeds.
UNCOMMON_PHONES = ("f", "e", "s_j", "@:", "e:", "s", "G", "n_j", "p")


def collapse_ctc(frame_ids: Iterable[int]) -> tuple[int, ...]:
    """Merge adjacent equal frame IDs, then remove the CTC blank."""
    output = []
    previous = BLANK_ID
    for frame_id in frame_ids:
        class_id = index(frame_id)
        if not BLANK_ID <= class_id <= len(SYMBOLS):
            raise ValueError(f"Invalid CTC frame class ID {class_id}")
        if class_id != BLANK_ID and class_id != previous:
            output.append(class_id)
        # A blank resets the run so a phone can recur after a blank frame.
        previous = class_id
    return tuple(output)


def greedy_decode(logits: torch.Tensor, frame_lengths: torch.Tensor) -> list[tuple[str, ...]]:
    """Decode each valid prefix of [batch, frames, classes] to X-SAMPA tokens."""
    classes = len(SYMBOLS) + 1
    if logits.ndim != 3 or logits.shape[2] != classes:
        raise ValueError(f"Expected logits with shape [batch, frames, {classes}]")
    batch_size, padded_frames, _ = logits.shape
    if frame_lengths.shape != (batch_size,) or frame_lengths.dtype != torch.long:
        raise ValueError("Expected one integer frame length per logit row")
    lengths = frame_lengths.tolist()
    if any(not 0 <= length <= padded_frames for length in lengths):
        raise ValueError("Frame lengths must be within the padded logit duration")

    predictions = []
    for row, length in zip(logits, lengths):
        valid_logits = row[:length]
        # PER includes even the excerpts that could not contribute a CTC loss.
        if not torch.isfinite(valid_logits).all():
            raise ValueError("Cannot decode non-finite logits in a valid frame")
        frame_ids = valid_logits.argmax(dim=-1).tolist()
        phone_ids = collapse_ctc(frame_ids)
        predictions.append(tuple(SYMBOLS[phone_id - 1] for phone_id in phone_ids))
    return predictions


@dataclass(frozen=True)
class Edit:
    """One alignment operation with tokens on the sides it consumes."""

    operation: str
    reference: str | None
    prediction: str | None


def align_phones(reference: Sequence[str], prediction: Sequence[str]) -> tuple[Edit, ...]:
    """Align token sequences. Resolve ties from left to right in the specified order.

    At each position, prefer match, substitution, deletion, then insertion among
    edits that can still attain the minimum total cost.
    """
    if isinstance(reference, str) or isinstance(prediction, str):
        raise ValueError("Pass sequences of phone tokens, such as ('a:', 'tS')")
    references, predictions = len(reference), len(prediction)
    distances = [[0] * (predictions + 1) for _ in range(references + 1)]

    # distances[i][j] is the minimum cost to finish from suffixes i and j.
    # When one suffix is empty, every remaining token costs an edit.
    for i in range(references + 1):
        distances[i][predictions] = references - i
    for j in range(predictions + 1):
        distances[references][j] = predictions - j
    for i in range(references - 1, -1, -1):
        for j in range(predictions - 1, -1, -1):
            distances[i][j] = min(
                distances[i + 1][j + 1] + (reference[i] != prediction[j]),
                distances[i + 1][j] + 1,
                distances[i][j + 1] + 1,
            )

    edits = []
    i, j = 0, 0
    while i < references or j < predictions:
        cost = distances[i][j]
        if i < references and j < predictions:
            same_phone = reference[i] == prediction[j]
            if cost == distances[i + 1][j + 1] + (not same_phone):
                operation = "match" if same_phone else "substitution"
                edits.append(Edit(operation, reference[i], prediction[j]))
                i += 1
                j += 1
                continue
        if i < references and cost == distances[i + 1][j] + 1:
            edits.append(Edit("deletion", reference[i], None))
            i += 1
        else:
            edits.append(Edit("insertion", None, prediction[j]))
            j += 1
    return tuple(edits)


def uncommon_recall(rows: Sequence[dict]) -> dict:
    """Score saved prediction rows, giving each represented uncommon phone one vote."""
    references = Counter()
    predictions = Counter()
    matches = Counter()
    for row in rows:
        references.update(row["reference"])
        predictions.update(row["prediction"])
        for edit in align_phones(row["reference"], row["prediction"]):
            if edit.operation == "match":
                matches[edit.reference] += 1

    per_phone = {}
    recalls = []
    for phone in UNCOMMON_PHONES:
        # A speaker with no examples of this phone has no recall denominator.
        recall = None
        if references[phone] > 0:
            recall = matches[phone] / references[phone]
            recalls.append(recall)
        per_phone[phone] = {
            "references": references[phone],
            "matches": matches[phone],
            "false_positives": predictions[phone] - matches[phone],
            "recall": recall,
        }
    return {
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
        "classes_scored": len(recalls),
        "matches": sum(matches[phone] for phone in UNCOMMON_PHONES),
        "per_phone": per_phone,
    }


def _summarize(counts: Counter[str]) -> dict[str, int | float]:
    substitutions = counts["substitution"]
    deletions = counts["deletion"]
    insertions = counts["insertion"]
    reference_phones = counts["reference_phones"]
    return {
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "reference_phones": reference_phones,
        "per": (substitutions + deletions + insertions) / reference_phones,
    }


def score_predictions(excerpts: Sequence[Excerpt], predictions: Sequence[Sequence[str]]) -> dict:
    """Return JSON-ready pooled, speaker, and per-excerpt development scores.

    Supply one prediction for every reference excerpt in order. Empty predictions
    contribute one deletion per reference phone and retain the original denominator.
    """
    if not excerpts or len(excerpts) != len(predictions):
        raise ValueError("Supply one prediction for every excerpt in a nonempty scoring set")

    pooled = Counter()
    speakers = defaultdict(Counter)
    rows = []
    seen = set()
    for excerpt, prediction in zip(excerpts, predictions):
        if excerpt.span_id in seen:
            raise ValueError(f"Repeated scoring span ID {excerpt.span_id!r}")
        seen.add(excerpt.span_id)
        reference = excerpt.phones
        if not reference:
            raise ValueError(f"Empty phone reference for span {excerpt.span_id!r}")
        for tokens in (reference, prediction):
            if isinstance(tokens, str) or any(
                not isinstance(phone, str) or phone not in PHONE_TO_ID for phone in tokens
            ):
                raise ValueError(f"Expected ordered X-SAMPA tokens for span {excerpt.span_id!r}")

        counts = Counter(edit.operation for edit in align_phones(reference, prediction))
        counts["reference_phones"] = len(reference)
        pooled.update(counts)
        speakers[excerpt.speaker_id].update(counts)
        rows.append({
            "span_id": excerpt.span_id,
            "speaker_id": excerpt.speaker_id,
            "reference": list(reference),
            "prediction": list(prediction),
            **_summarize(counts),
        })

    return {
        "pooled": _summarize(pooled),
        "per_speaker": {speaker: _summarize(speakers[speaker]) for speaker in sorted(speakers)},
        "predictions": rows,
    }
