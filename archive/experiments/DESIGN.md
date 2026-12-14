# Evenki experiment code design

Audit date 29 November 2026

The experiment tests which five-second excerpts to transcribe to teach a shared phone recognizer. It compares five acquisition policies at matched audio budgets and evaluates classification of common and uncommon phones on held-out speakers. The immediate code goal is to make a fresh replay work again while retaining the completed fixed-epoch run as the baseline.

## What is complete

| Component | Current state |
|---|---|
| Corpus and split | The pinned DoReCo 2.0 release is on disk. The audit records 36 WAVs, 23 speakers, 54,383 timed reference phones, and 41 X-SAMPA classes. There are 21 training, 7 development, and 8 test recordings. Each speaker and recording belongs to one split. |
| Prepared data | `data/v1` contains the recording, clip, and phone manifests, the frontend and split definitions, and 36 recording-level feature and activity files each. The 1,327 eligible training clips span 110.58 minutes. |
| Model and acquisition | `evenki` contains the 1,243,177-parameter temporal CNN, feature normalization, frame targets, and all five acquisition policies. The standalone ranking command reproduced the 24 archived hybrid choices in order with matching scores within numerical tolerance. |
| Experimental checks | The waveform-to-feature reference, clip-boundary fixture, and hidden-label blindness checks passed in the course Python environment. The blindness check changes hidden label rows while holding predictions fixed. All five policies returned identical picks and scores. |
| Archived runs | `results` has 61 metric rows, 49 weight files, and 64 checkpoint JSONs. It covers five strategies, three matched starters, four budgets, and one full-pool reference. Within each seed, the five three-minute result rows share one trained starter. |
| Analysis and report code | `summarize.py` generated the summary CSVs, curves, and strategy guide from a temporary copy of the archived records. The main `results` folder does not yet contain these derived files. `write_report.py` is present and requires ReportLab, which is absent from both the course environment and the project dependency list. The notebook has separate saved-results and rebuild paths. |

The data-scale estimate is 38,039 training phone intervals × 40 features, or 1,521,560 feature values. Unlabeled audio also contributes to training-pool normalization and acoustic clustering.

### Archived results to carry forward

| Cumulative budget | Policy with highest mean overall accuracy | Overall accuracy | Supported rare-phone recall |
|---|---|---:|---:|
| 3 min | Shared starter | 18.08% | 0% |
| 5 min | Hybrid | 19.94% | 0% |
| 10 min | Random | 21.83% | 0% |
| 20 min | Speaker-balanced random | 27.41% | 0% |
| 110.58 min | Full eligible training pool, one fit | 32.21% | 0% |

The ten-minute hybrid comparison against speaker-balanced random averaged **−0.53 percentage points** in overall accuracy. Two seeds favored balanced selection and one favored hybrid. Three starter draws on the same test speakers support a descriptive comparison. The archived full-pool fit covered all seven scored rare classes in its training labels and predicted none of the seven on the test intervals. In this run, acquiring rare examples alone was insufficient for the model to classify them.

The evaluation scores 9,929 of 9,973 held-out reference intervals. It gives each scoreable interval one vote. The original 11 least frequent training-pool classes are recorded in `rare_support.csv`. Seven meet the threshold of five test tokens across at least three test speakers. DoReCo phone boundaries were aligned within manually corrected word boundaries. The results measure phone classification given those boundaries. The acquisition budget is selected audio time.

## What needs to be done

1. **Restore fresh runs.** A clean one-seed random replay reached its first fit and raised `TypeError: fit() missing 1 required keyword-only argument: 'validation'`. The trainer now selects the lowest development-loss epoch, but [the replay](replay.py) and [the compatibility module](../learning.py) still call the older fixed-epoch API.
2. **Name and track both training protocols.** The saved run used the third epoch and obtained its development score afterward. The newer trainer uses development labels when deciding which weights to keep. The exact-config check rejects the archived result directory under the current code. Style edits and the changed training behavior changed hashes relative to `pre_refactor_hashes.json`. Keep this protection and start new experiments in separate run directories.
3. **Produce the derived outputs.** Generate tables, curves, and the guide using the archived run. Document an optional reporting dependency for the PDF, and make the PDF and notebook say which protocol their metrics describe. The notebook's rebuild switch currently follows the failing replay path.
4. **Diagnose rare-phone recognition.** Use the saved exposure tables and confusion counts before changing the acquisition rules. A useful follow-up asks whether the recognizer can learn the infrequent classes at all with a longer schedule or a training-only reweighting rule.

## Code design

Keep the reusable speech code in `evenki` and the replay, held-out evaluation, and reporting in `experiments`.

```mermaid
flowchart LR
    A[Verified WAVs and manifests] --> B[ClipPool and TrainingPool]
    B --> C[Rank eligible training clips]
    C --> D[Chosen clip IDs]
    D --> E[Reveal labels with LabelOracle]
    E --> F[Fit PhoneCNN]
    B --> F
    G[Development labels for dev-best] --> F
    F --> C
    F --> H[Held-out interval scorer]
    H --> I[Stage records and reports]
```

### Data and tensor contracts

| Stage | Contract |
|---|---|
| `evenki/data_fetch.py` | Verify release and WAV hashes, then emit `recordings.csv`, `phones.csv`, the source audit and speaker split. Use pinned CLDF revision `8b89364cf8d6cfaa8474281f545f7044c83ef1a0`. The dataset and split already exist. |
| `evenki/clips.py` | `ClipPool` loads public metadata and cached features. A clip ID is `recording_id@start_seconds`. Full clips are nonoverlapping and five seconds long. Mix to mono, resample whole recordings to 16 kHz, and use a 400-sample FFT/window, 160-sample hop, 40 HTK Mel bands, and no centering. Audio activity is 25 ms RMS at or above −45 dBFS. Acquisition requires 10% active frames. |
| `LabelOracle.reveal(clip)` | Returns frame target IDs, reference token IDs, and the intersecting reference intervals. Use half-open time intervals. A frame with zero or multiple covering phones gets `MASK = -100`. Preserve a stable token ID across clip cuts and keep symbol case and length markers. |
| `evenki/features.py` | `TrainingPool.training_tensors(ids, revealed_targets)` provides float32 `[N, 498, 40]` and int64 `[N, 498]` tensors in matching clip-ID order. Estimate per-band statistics only on eligible training audio. Apply the same transform to all complete development and test clips. |
| `evenki/model.py` | `PhoneCNN` returns logits `[N, 41, 498]`. It uses a 40→256 width-five stem, three two-convolution residual blocks with dilations 1, 2, and 4, and a pointwise 256→41 head. `evenki.SYMBOLS` fixes the channel order. |

### Fit API and protocol

Use one training loop. Keep the two-item `fit()` return contract for the standalone helper, the legacy caller, and any external callers. Add a path for replay to retrieve the epoch history.

```python
# Proposed signatures. Both use the same fit loop.
fit(features, targets, *, seed, epochs, batch_size, learning_rate,
    device="cpu", validation=None) -> tuple[PhoneCNN, list[float]]

fit_with_history(features, targets, *, seed, epochs, batch_size,
                 learning_rate, device="cpu", validation=None) -> FitResult

# FitResult holds the selected model, epoch number, training losses and
# development losses when development was used.
```

- **Fixed** is the replay's default. `validation=None` performs every scheduled epoch and returns the final weights. Reuse the archived settings for the reference comparison: AdamW, 3 epochs, batch size 8, learning rate 0.0003, weight decay 0.01.
- **Dev-best** is an explicit replay option. Prepare `TrainingPool.development_tensors(oracle)` once per replay and pass the pair to each fit, including the starter and full-pool fit. Measure the mean masked cross-entropy at epoch zero and after each completed epoch. Keep the earliest epoch on a tie. `fit_starter()` already supplies development tensors and can retain that behavior.
- Use only revealed training frames in the optimizer. Use development labels only for the declared selection protocol. Keep held-out test scores out of model selection, and describe the extra fixed development annotations when reporting a dev-best run.
- Return the selected weights in evaluation mode. Log the epoch cap and the selected epoch separately so a report can distinguish three scheduled epochs from three epochs worth of selected weights.

### Replay and ranking

In `experiments/replay.py`, keep the existing `Replay` stages and make their dependencies explicit.

```text
setup → load the public pool, oracle and split-specific evaluator
for each seed:
    fit one starter from 36 uniformly sampled eligible training clips
    for each strategy:
        begin with that seed's starter selection and weights
        for each subsequent budget:
            rank only eligible, remaining clips using public features and metadata
            reveal the chosen labels and combine with previously revealed labels
            refit from the seed's initialization using the configured fit protocol
            score the checkpoint and commit its weights and stage record
export metric, ranking, token-gain and confusion tables from committed stages
```

The target clip counts are 36, 60, 120, and 240 at 3, 5, 10, and 20 minutes. A shorter `--budgets 3 5` run would make a useful smoke check. Preserve the fixed three-minute starter and strictly increasing, feasible budget counts if exposing that option.

Reuse `evenki/ranking.py` for random, speaker-balanced random, predictive entropy, acoustic diversity, and the equal-weight hybrid. Entropy uses the preceding checkpoint's predictions on energy-active frames. Diversity uses normalized acoustic cluster histograms and updates coverage after each pick. The standalone command needs only public clip metadata for its two random policies; acoustic policies also use the cached features, and entropy-based policies use saved weights. Keep phone intervals, transcripts, and held-out data outside the ranking API. Export the same ranked clip IDs, source timestamps, and scores from the replay and the standalone command when given the same public state.

### Checkpoints and evaluation

- Extend `config.json` with a schema version, explicit epoch-selection mode, ordered vocabulary and the budgets used. Include the training-affecting source and data fingerprints. The current fingerprint omits the module containing `SYMBOLS`; bind the ordered inventory to the model weights explicitly. Keep the archive's original config as provenance.
- Resume only a matching run. Treat the stage JSON as the commit record and verify its expected weights are present, readable, and consistent with the run before reusing it. For a three-minute strategy alias, verify the shared starter weights. Write weights before the atomic stage JSON, and finish or rerun an incomplete stage from its last committed predecessor.
- Parameterize the interval scorer in `experiments/evaluation.py` by split, or extract its shared interval-aggregation routine. Reuse it in `validate_model.py` while retaining the available test entry point. Sum frame posteriors by token ID across clips, take one argmax per token, and report totals, coverage, confusion, and per-phone recall. Use the run's fixed rare-phone set for test. For retrospective development reporting, include the support actually available on development.
- Continue to report reference-phone duration separately from energy-active duration. The existing `speech_fraction` field is an energy proxy and can include background noise. Use run metadata to render the protocol and scope in the notebook and report. The saved-results notebook path should read an existing run and point to the summary command if its derived tables are absent.

## Implementation and verification order

| Order | Code to change | Acceptance check |
|---|---|---|
| **1. Repair and test the fit path** | `evenki/model.py`, `experiments/replay.py`, and `learning.py` | Verify the legacy `fit()` call, the standalone dev-best starter, and a fresh fixed-mode random replay. Run one dev-best replay in a separate directory. Verify that only the dev-best mode records development loss and that the selected epoch matches the recorded losses. |
| **2. Verify replay invariants** | `experiments/replay.py`, and `evenki/rank.py` only if its handoff needs the new schema | Rerun the small replay without refitting committed stages. Reject a changed protocol in the same output path. Exercise a missing-weight stage. Compare choices at the same seed and budget. Repeat the existing data and ranking blindness checks. |
| **3. Generate and verify saved-run outputs** | `experiments/summarize.py`, `experiments/validate_model.py`, `experiments/write_report.py`, notebook and run instructions | Generate the accuracy/recall curves, paired deltas, acquisition yields, strategy guide, and PDF from an identified run. Verify that the report reflects that run's settings and values. Execute the notebook's saved-results path and smoke-test its rebuild path. |
| **4. Follow up on uncommon sounds** | Keep the protocol code stable and add only the training option needed for the chosen comparison | Start with the saved per-phone exposure and confusion files. Compare a longer epoch cap and, if warranted, a bounded class-weighting rule computed from revealed training labels. Choose settings on development, apply them uniformly to every acquisition policy, and report the follow-up separately from the archived baseline. |

After the repair, the existing smoke command is `python -m experiments.replay --seeds 300 --strategies random --skip-full --output runs/fixed-smoke`. Use a new output folder for any changed protocol. Re-run the full matched experiment after the smoke path passes and the training protocol is settled.

## Evidence and entry points

- [Project README](../README.md) and [code walkthrough](../EVENKI_CODE_TRACE.md)
- [Source audit](../data/v1/source_audit.json) and [clip validation](../data/v1/clip_checks.json)
- [Archived per-run metrics](../results/metrics.csv), [rare-phone support](../results/rare_support.csv), [token gains](../results/token_gains.csv), and [confusion counts](../results/confusion.csv)
- [Saved next-batch state](../results/next_batch_state.json) and [24 ranked clips](../results/sample_ranked_clips.csv)
