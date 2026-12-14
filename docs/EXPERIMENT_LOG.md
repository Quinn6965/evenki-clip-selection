# Evenki experiment log

Stage 1 checks whether this implementation can learn from real Evenki audio, score ordered phone sequences, and reload a recognizer for WAV-only inference. The paired pilot varies the model architecture. The clips, random seed, normalization, optimizer, decoder, and development set are shared.

## Inputs and commands

The frozen DoReCo `ctc_v1` manifest has 2,694 training excerpts across 14 speakers and 497 development excerpts across four speakers. The development denominator is 5,560 phones. Training-pool normalization uses all 1,327 eligible training clips. The pilot used 36 clips drawn without replacement from the sorted eligible IDs with Python seed 398. The 180-second budget includes three clips without references. The selection yields 75 excerpts and 904 reference phones. [Frozen manifest](../data/ctc_v1/manifest.json) · [Saved clip list](../runs/stage1_step6/pilot_clips.txt)

The runs used Python 3.12.14, NumPy 2.5.2, and PyTorch and TorchAudio 2.11.0+cpu. Both used seed 398, two Torch CPU threads, AdamW with learning rate `0.0003` and weight decay `0.01`, and batches of eight. The commands below use the original output paths. Use fresh run directories for a reproduction. [Course interpreter setup](../README.md#set-up-and-verify)

```powershell
# Run each architecture on the same frozen selection.
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips runs/stage1_step6/pilot_clips.txt --seed 398 --model linear --epochs 2 --run-dir runs/stage1_step6/linear
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips runs/stage1_step6/pilot_clips.txt --seed 398 --model cnn --epochs 2 --run-dir runs/stage1_step6/cnn
```

## Observed results

The tiny learning check put the two real excerpts from `Saygotin_LO2@0` in one CNN batch. After 58 updates, mean CTC loss fell from 24.23792 to 1.42590. The model exactly decoded `a m i:` in `even1259_w000002`. Its 21-phone companion excerpt still decoded as empty. The stopping rule, settings, complete clip ID, losses, and predictions are in the saved summary. [Tiny learning check](../runs/stage1_step6/tiny_cnn/summary.json)

| Model | Epoch | Training CTC loss | Development CTC loss | Development PER |
| --- | ---: | ---: | ---: | ---: |
| Linear | 1 | 28.30946 | 25.25186 | 270.05% |
| Linear | **2** | 27.76844 | 25.10906 | **266.80%** |
| CNN | **1** | 13.77213 | 5.66694 | **100.00%** |
| CNN | 2 | 5.35174 | 5.49362 | 100.00% |

The linear run took 10.33 s including setup. Its saved epoch 2 checkpoint produced 4,471 substitutions, 8 deletions, and 10,355 insertions. For example, the alignment substituted common `@` with `n_j` in `even1259_w013644` and long `a:` with short `a` among several edits in `even1259_w008004`. [Linear history](../runs/stage1_step6/linear/history.json) · [Linear predictions](../runs/stage1_step6/linear/development.json) · Linear checkpoint (local only)

The CNN run took 15.98 s including setup. Epoch 1 was kept under the earliest-tie rule. Its blank logit ranked first in all 43,898 valid development frames. All 497 predictions were empty, so all 5,560 reference phones counted as deletions. CTC loss declined at epoch 2 while reported PER stayed at 100%. This one-seed, two-epoch pilot establishes that the pipeline runs. The 30% recognizer qualification threshold belongs to the full-pool Stage 2 comparison. [CNN history](../runs/stage1_step6/cnn/history.json) · [CNN predictions](../runs/stage1_step6/cnn/development.json) · CNN checkpoint (local only)

## Closeout verification

- **Preparation.** A fresh `python -B -m evenki.prepare --output <temporary-directory>/ctc_v1_rebuild` build reproduced all six frozen files byte for byte. The manifest SHA-256 was `b7b5d43a8ba1fe40e8d0c1134329d888c20106720b7e7bfba9d7c9b54207617d`. Three real cases were checked numerically against their released annotations and resampled WAVs. `even1259_w000271` ended at exactly 20.000 s and stayed in `Saygotin_LO3@15`. The 273 ms `Token_Type=label` row for `even1259_w014459` was excluded between two development excerpts. The final phone `i:` in `even1259_w000002` remained one token. [Preparation rules](PROJECT_PLAN.md#data-and-loading) · [Frozen manifest](../data/ctc_v1/manifest.json)
- **Tests and scoring.** `python -B -m unittest discover -s tests -v` passed all 39 tests. Replaying each saved prediction against the frozen development rows reproduced every pooled, per-speaker, and per-excerpt report. An independent edit-distance calculation agreed on every excerpt's total. [Scoring tests](../tests/test_sequence.py) · [Command tests](../tests/test_commands.py)
- **Checkpoint and WAV-only inference.** Reloaded both saved pilot checkpoints and ran `python -B -m evenki.transcribe --wav excerpt.wav --checkpoint best.pt` in isolated directories with those two inputs and a separate copy of the Python package. The WAV was the 260 ms, mono, 44.1 kHz, 16-bit PCM excerpt for `even1259_w000002`. The linear model returned 12 valid X-SAMPA tokens, and the CNN returned `[]`. Both gave JSON-only standard output and exited successfully. [Transcription command](../evenki/transcribe.py)
- **Independent review.** A fresh read-only reviewer traced the frozen speaker split, selected-label reads, training-only scaling, CTC lengths and padding, PER, and checkpoint reload. The reviewer reproduced the saved predictions for one excerpt from each development speaker per model and confirmed the alignment tie order on 225 short sequence pairs. The review found no Stage 1 blockers and flagged pre-existing file staging and transform caching as readability concerns under the updated project guidance. Local project instructions in `AGENTS.md`

The dataset is the CC BY Evenki DoReCo 2.0 release by Olga Kazakevich and Elena Klyachko. Codex assisted with the implementation, runnable checks, review, and documentation. The project plan records the protocol, the archived experiment context, and the qualification criteria. [Dataset](https://doreco.huma-num.fr/languages/even1259) · [Project plan](PROJECT_PLAN.md)

## Stage 1 follow-up review

Codex reproduced two errors in the original implementation. Removing expected hashes still allowed training to list inputs as verified. Training now requires a matching hash for the catalog, training index, development references, and every WAV used. It also requires the frontend settings shared with the archived recipe. Separately, a NaN logit on one valid frame decoded as `a`. The shared decoder now checks each excerpt's valid frames before choosing the highest-scoring class. This also protects development examples excluded from CTC loss, since they still count toward PER. [Training regression](../tests/test_commands.py) · [Decoder regression](../tests/test_sequence.py)

The preparation command still publishes all six manifest files together so an interrupted write cannot expose a partial dataset at the requested path. Epoch history still uses file replacement to preserve the preceding epoch during a write. Training writes the other run files once, with the summary last. A single fixed Mel transform reuses the Hann window and filter bank. In two warm 100-clip checks on five-second inputs, reusing the transform took 51–55 ms and reconstructing it per clip took 75–81 ms. The public clip checks establish the speaker split before normalization. The reference checks separately establish that each retrieved label belongs to the requested clip and split. [Preparation](../evenki/prepare.py) · [Training](../evenki/train.py) · [Audio frontend](../evenki/audio.py) · [Data loading](../evenki/data.py)

- **Frozen data and tests.** All 39 original tests passed before editing and all 41 passed after editing. A fresh build reproduced the exact bytes of all six frozen files and the manifest digest recorded above. The 14 training, four development, and five test speakers were disjoint. Both checkpoint scales matched the newly fitted statistics exactly across all 40 bands and 660,846 training frames.
- **Scoring and WAV transcription.** Re-scoring the saved predictions and decoding all 497 development excerpts anew from each original checkpoint reproduced both complete reports. An independent edit-distance calculation agreed on all 994 excerpt totals. Exhaustive alignments of 225 short sequence pairs confirmed the left-to-right tie order. In isolated directories with the package, one checkpoint, and the 260 ms native-rate WAV, each transcription command returned a single JSON array. The linear model produced 12 tokens and the CNN produced the empty array.
- **Bounded training replay.** Both original 36-clip commands were repeated for two epochs with seed 398, using fresh destinations under `runs/stage1_review/`. Both configurations and complete development reports matched the originals. The linear weights and losses matched exactly. The CNN again selected epoch 1 at 100% PER. Its maximum absolute difference from the historical pilot was 0.0000432 across the recorded losses and 0.0003985 across selected checkpoint parameters (both rounded up). Separate one-epoch controls using the fixed transform and the previous cached constructor gave identical weights and losses to each other and to the first epoch of the fresh fit. The cause of the difference from the historical CNN fit remains undetermined. [Linear replay](../runs/stage1_review/linear/history.json) · [CNN replay](../runs/stage1_review/cnn/history.json)

## Reproduce the tiny learning check

This console reproduction uses the original update order and stopping rule. It reached update 58 with the same loss and predictions as the saved run. [Original tiny check summary](../runs/stage1_step6/tiny_cnn/summary.json)

```powershell
@'
import torch
from evenki.data import ExcerptManifest, collate_examples, load_examples
from evenki.model import TemporalCNN, ctc_loss
from evenki.sequence import greedy_decode

# Reuse the training scale and both reference excerpts from one verified clip.
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.manual_seed(398)
manifest = ExcerptManifest('data/ctc_v1')
audio = 'archive/data/audio'
clip = 'doreco_even1259_2006_Ozero_Bolshoe_Sovetskoe_Saygotin_LO2@0'
rows = manifest.training_excerpts([clip])
normalization = manifest.fit_normalization(audio)
batch = collate_examples(load_examples(rows, audio, normalization))
model = TemporalCNN()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
references = [row.phones for row in rows]

# Evaluate before the first update and after each update through the fixed cap.
model.train()
for update in range(121):
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch.features, batch.frame_lengths)
    loss = ctc_loss(logits, batch.frame_lengths, batch.targets, batch.target_lengths).loss
    predictions = greedy_decode(logits.detach(), batch.frame_lengths)
    if update == 0:
        initial_loss, initial_predictions = loss.item(), predictions
    newly_exact = [prediction == reference and initial != reference
                   for prediction, initial, reference in zip(predictions, initial_predictions, references)]
    if loss.item() < initial_loss and any(newly_exact):
        print(f'Update {update}: {initial_loss:.5f} -> {loss.item():.5f}; {predictions}')
        break
    if update == 120:
        raise RuntimeError('Tiny learning check did not pass at 120 updates')
    loss.backward()
    optimizer.step()
'@ | & $coursePython -B -
```

## Full-pool CNN development diagnostic

This exploratory run checked whether the CNN could recover phones on development speakers after training on the complete eligible pool. It used seed 398, a six-epoch cap, two CPU Torch threads, and the Stage 1 log-Mel, AdamW, batch size, and greedy decoding settings. The 1,327 selected clips yielded 2,694 training excerpts. All 497 frozen development excerpts contributed to evaluation at each epoch. [Clip list](../runs/stage2_full_pool_cnn_diagnostic_clips.txt) · [Run configuration](../runs/stage2_full_pool_cnn_diagnostic/config.json)

Run the command from the project root with the course interpreter described in the README. Use a fresh output directory for a repeat.

```powershell
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips runs/stage2_full_pool_cnn_diagnostic_clips.txt --model cnn --seed 398 --epochs 6 --torch-threads 2 --run-dir runs/stage2_full_pool_cnn_diagnostic
```

Development PER reached 97.99% at epoch 1, 71.94% at epoch 3, and 60.74% at epoch 6. The run took 193.72 seconds. Reloading the epoch 6 checkpoint and decoding all development excerpts reproduced the saved report exactly. The 5,560 reference phones yielded 1,953 substitutions, 1,360 deletions, and 64 insertions. The checkpoint returned 495 nonempty sequences and two exact two-phone transcriptions. Development PER ranged from 59.24% to 63.37% across the four speakers. [Learning curves](../runs/stage2_full_pool_cnn_diagnostic/learning_curves.png) · [Epoch history](../runs/stage2_full_pool_cnn_diagnostic/history.json) · [Development predictions](../runs/stage2_full_pool_cnn_diagnostic/development.json) · Checkpoint (local only)

The reference `b i` for `even1259_w007842` decoded exactly. In `even1259_w003102`, the reference `t a: d u: d a` decoded as `t a d u: d a`, shortening the first vowel. The single-seed result is above the 30% development threshold. The run used training and development data. [Qualification protocol](PROJECT_PLAN.md#project-stages)

## Matched 18-epoch full-pool diagnostics

The extended log-Mel run isolates the epoch cap using the previous clip order, seed 398, and a fresh optimizer. The transfer run uses the same CTC loss, 10 ms output grid, decoder, development excerpts, and optimizer settings. The XLS-R arm replaces the log-Mel frontend with individually encoded, frozen layer-18 vectors. A trainable 1,024-to-40 projection feeds the CNN, initialized with the same seed and parameter order as the log-Mel backbone. Training and development raw input fingerprints match. [XLS-R frontend](../evenki/xlsr.py) · [Model](../evenki/model.py)

```powershell
$clips = 'runs/stage2_full_pool_cnn_diagnostic_clips.txt'
$weights = 'data/pretrained/wav2vec2_xlsr_300m.pth'
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips $clips --model cnn --seed 398 --epochs 18 --torch-threads 2 --run-dir runs/stage2_full_pool_cnn_e18
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips $clips --model xlsr --xlsr-weights $weights --seed 398 --epochs 18 --torch-threads 2 --run-dir runs/stage2_full_pool_xlsr_e18
& $coursePython -B -m evenki.full_pool_report
```

All 44 unit tests passed after adding the transfer frontend. The real smoke test used 14 timed excerpts spanning 1,280 to 66,384 samples and synthetic waveforms at the 25 ms and five-second boundaries. The four mixed-length examples were CTC-feasible and the projection received finite gradients. The frozen encoder and head recovered bitwise-identical features and logits on reload. Encoding one timed excerpt took a median 0.700 seconds on two CPU Torch threads while the longer log-Mel run was active. [Smoke test](../runs/stage2_xlsr_smoke.json)

The extended log-Mel run exactly reproduced the first six losses and PER values. Its best checkpoint was epoch 17 at 56.51% PER, a decrease of 4.23 percentage points from the earlier six-epoch checkpoint. Deletions fell from 1,360 to 997, substitutions rose from 1,953 to 2,017, and insertions rose from 64 to 128. The model recovered 23 of the 95 reference `a:` phones, compared with one at epoch 6. The run took 1,745.35 seconds. Reloading reproduced all 497 predictions and the complete edit report. The development CTC loss differed by 5.76e-9 on reload. [Log-Mel history](../runs/stage2_full_pool_cnn_e18/history.json) · [Log-Mel predictions](../runs/stage2_full_pool_cnn_e18/development.json)

XLS-R reached its lowest development PER at epoch 9 with 29.77%. The four speaker PERs ranged from 24.94% to 31.99%. The checkpoint made 1,174 substitutions, 380 deletions, and 101 insertions over the same 5,560 reference phones. It transcribed 45 complete excerpts exactly, compared with eight for the matched log-Mel checkpoint. The paired pooled improvement was 26.74 percentage points. The run took 3,431.87 seconds, including 1,974.64 seconds for setup and feature extraction. [XLS-R history](../runs/stage2_full_pool_xlsr_e18/history.json) · [Comparison summary](../runs/stage2_full_pool_e18_comparison/comparison.json)

Training CTC loss continued to fall after epoch 9 while validation CTC loss rose overall and validation PER ended at 31.01%. The longer run exposed the gap between fitting the training data and generalizing to the development speakers. The long-vowel error also worsened with the transfer features. The aligned scorer counted 61 substitutions of reference `a:` with `a` out of 95 reference `a:` tokens, compared with 32 for log-Mel. In `even1259_w003022` the transfer checkpoint decoded `h u r u N k i: w` exactly. In `even1259_w003102` it shortened both long vowels. [Learning curves](../runs/stage2_full_pool_e18_comparison/learning_curves.png) · [All 497 paired predictions](../runs/stage2_full_pool_e18_comparison/validation_comparison.csv)

Reloading the XLS-R checkpoint reproduced all 497 predictions, their edit counts, and the validation loss exactly. The WAV command matched direct decoding of a standalone PCM excerpt. A separate edit-distance calculation verified the counts for every paired CSV row.

The XLS-R checkpoint reached the 30% pooled and 50% per-speaker targets for this one seed. Stage 2 qualification requires the planned three-seed comparison with the linear baseline and the separate low-label pilot. These diagnostics used the training and development splits. [Qualification protocol](PROJECT_PLAN.md#project-stages)

Codex assisted with the transfer implementation, experiment runs, validation checks, and reporting.

## XLS-R projection width diagnostic

We tested whether a wider projection improves recognition by comparing 128 channels with the saved 40-channel full-pool XLS-R run. Both fits used the same ordered 1,327 clips, 2,694 training excerpts, 497 validation excerpts, seed 398, and 18 epochs. Both used frozen layer 18, greedy CTC decoding, and the earliest checkpoint with the lowest validation PER. The wider model has 1,487,274 trainable parameters compared with 1,284,434 at width 40. It uses a wider input convolution and shares the same initial residual-block and output-head weights with the 40-channel model.

**Historical commands only.** These commands record how the width diagnostic was run. The current trainer and report no longer accept `--projection-channels` or `--projection-widths`. The 45-test count below belongs to that earlier version. Preserve the saved comparison as exploratory evidence.

```powershell
$clips = 'runs/stage2_full_pool_cnn_diagnostic_clips.txt'
$weights = 'data/pretrained/wav2vec2_xlsr_300m.pth'
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips $clips --model xlsr --xlsr-weights $weights --projection-channels 128 --seed 398 --epochs 18 --torch-threads 2 --run-dir runs/stage2_full_pool_xlsr_128_e18
& $coursePython -B -m evenki.full_pool_report --projection-widths
```

Both selected checkpoints came from epoch 9. Widening lowered pooled validation PER from 29.77% to 29.46%, a difference of 17 edits over 5,560 reference tokens. Substitutions went from 1,174 to 1,133, deletions from 380 to 365, and insertions from 101 to 140. Exact excerpts went from 45 to 42. Validation PER improved for two speakers and rose for two speakers. The 128-channel run took 4,336 seconds, including 2,146 seconds of setup.

Matching improved for `u:` (30 to 49 out of 61) and `@` (349 to 370 out of 572). It declined for `o` (74 to 56 out of 176) and `a:` (18 to 12 out of 95). The `a:` to `a` substitution occurred 65 times at width 128 and 61 times at width 40. These are validation results from one seed. [Learning curves](../runs/stage2_xlsr_width_comparison/learning_curves.png) · [Per-phone errors](../runs/stage2_xlsr_width_comparison/phone_errors.csv) · [Paired predictions](../runs/stage2_xlsr_width_comparison/validation_comparison.csv) · [Per-speaker results](../runs/stage2_xlsr_width_comparison/comparison.json)

All 45 unit tests passed. The export contains the 497 frozen validation excerpts in order, and independent edit distances reproduced both pooled error counts. Reloading the 128-channel checkpoint reproduced every prediction and edit count. Reloaded validation loss differed by 1.92e-9. The original log-Mel/XLS-R report also reproduced its paired CSV and pooled scores.

The project returned to the fixed 40-channel version after this diagnostic. The 0.31 percentage-point gain on one seed was too small to justify the additional trainable parameters for ongoing work.

## Stage 2 full-pool qualification, December 12, 2026

Before the first fit, the [protocol](PROJECT_PLAN.md#stage-2-qualification-protocol-frozen-december-12-2026) specified three fresh seeds, the qualification criteria, both stopping decisions and the nine uncommon classes. Seed 398 remained exploratory. Hand-worked tests distinguished class weighting from token weighting, missed phones from absent ones, and insertions from matches. Rescoring the historical 40-channel runs with this definition gave 15.32% macro recall for the log-Mel CNN and 35.77% for XLS-R. These two descriptive scores were known before the new fits.

The [reproduction commands](../README.md#reproduce-stage-2-qualification) used `$root = 'runs/stage2_qualification'` for this experiment. Within each seed we trained linear log-Mel, log-Mel CNN and frozen XLS-R layer 18 with the 40-channel projection, in that order, from fresh initializations. All used Python 3.12.14, NumPy 2.5.2, PyTorch and TorchAudio 2.11.0+cpu, two Torch threads, 18 epochs, batches of eight, AdamW at 0.0003 with weight decay 0.01 and greedy CTC. See each run's `config.json` for the ordered selection and inputs, `history.json` for the epoch measurements and `development.json` for the chosen checkpoint's predictions.

| Run | Selected epoch | Development PER | Uncommon macro recall | Elapsed seconds |
| --- | ---: | ---: | ---: | ---: |
| [Linear 399](../runs/stage2_qualification/linear_399) | 17 | 95.85% | 5.23% | 183.62 |
| [CNN 399](../runs/stage2_qualification/cnn_399) | 16 | 55.97% | 17.09% | 681.51 |
| [XLS-R 399](../runs/stage2_qualification/xlsr_399) | 7 | 29.73% | 36.71% | 5,799.85 |
| [Linear 400](../runs/stage2_qualification/linear_400) | 17 | 95.65% | 6.21% | 26.15 |
| [CNN 400](../runs/stage2_qualification/cnn_400) | 16 | 55.00% | 22.55% | 535.25 |
| [XLS-R 400](../runs/stage2_qualification/xlsr_400) | 14 | 29.14% | 44.34% | 1,239.33 |
| [Linear 401](../runs/stage2_qualification/linear_401) | 18 | 92.46% | 4.25% | 25.62 |
| [CNN 401](../runs/stage2_qualification/cnn_401) | 13 | 56.04% | 22.72% | 621.14 |
| [XLS-R 401](../runs/stage2_qualification/xlsr_401) | 12 | 29.39% | 40.21% | 1,414.28 |

**Decision.** XLS-R qualified with 4,907 edits over three evaluations of the same 5,560 tokens, or 29.42% mean PER. The cutoff allows 5,004 edits. It beat linear CTC in all three seeds, and its four speaker means ranged from 23.37% to 32.52%. The log-Mel CNN missed both absolute PER limits. Use XLS-R for the balanced seed-402 pilot. [Machine-readable decision](../runs/stage2_qualification/full_report/qualification.json) · [Speaker sensitivity and mathematical interpretation](STAGE2.md)

**Timing.** The sum of trainer wall times was 10,526.75 seconds. XLS-R setup took 5,243.56 seconds for seed 399 versus 692.27 and 795.50 seconds for the others. The monitoring connection timed out during the first extraction. The same training process remained active and completed without a restart. The cause of the timing difference is uncertain. These elapsed times include setup and should not be used as controlled speed comparisons.

## Stage 2 speaker-balanced pilot

After the full-pool pass, the [report script](../evenki/stage2.py) drew 120 training IDs using only eligible public IDs and speakers. A separate check confirmed each selection came from a least-represented speaker. Every speaker supplied two or three of the first 36 clips and eight or nine of the full 120. Both models used seed 402 and the qualified XLS-R recipe, including fresh initialization and 18 epochs. [Commands](../README.md#reproduce-stage-2-qualification)

| Run | Clips | Training excerpts | Selected epoch | Development edits | PER | Uncommon recall | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Three minutes](../runs/stage2_qualification/pilot_3m) | 36 | 73 | 18 | 4,916 | 88.42% | 0.00% | 240.54 |
| [Ten minutes](../runs/stage2_qualification/pilot_10m) | 120 | 247 | 16 | 2,380 | 42.81% | 20.26% | 308.06 |

**Decision.** The pilot passed both criteria. The ten-minute checkpoint lowered pooled PER by 45.61 percentage points and matched 57 uncommon phones across all four speakers. The three-minute model made 4,640 deletions and predicted no uncommon phones. That weakness may limit the first ranking round. The pilot evaluates one balanced draw. It cannot establish a benefit for the proposed hybrid. [Machine-readable pilot](../runs/stage2_qualification/pilot_report/pilot.json) · [Curves](../runs/stage2_qualification/pilot_report/pilot.png) · [Interpretation](STAGE2.md#speaker-balanced-pilot)

**Verification and handoff.** All 53 tests passed. The scorer reconstructed the saved reports against the frozen development rows. A separate prefix-based edit distance calculation agreed on all 5,467 excerpt scores across 11 fits. Each reloaded checkpoint reproduced the prediction on the first development excerpt of each speaker, 44 spot checks in total. Regenerating the full-pool decision, score file, three figures and two clip lists after the pilot produced byte-identical files. The three XLS-R full-pool checkpoints each matched 49 whole excerpts. Only 24 of those excerpts were exact in all three runs, so the identical counts concealed different predictions.

The student chose to finish Stage 2 and review the [proposed replay](PROJECT_PLAN.md#stage-3-replay-design-for-review) before starting Stage 3. No Stage 3 runs or held-out evaluation were performed. Codex assisted with the protocol write-up, scorer, reporting code, training commands, numerical checks and analysis.

## Stage 3A public-audio diagnostics, recorded December 13, 2026

These exploratory checks preceded the [replay protocol](PROJECT_PLAN.md#stage-3-replay-design-for-review). They used the public catalog and eligible training WAVs from `ctc_v1`, verifying their hashes, and the existing seed-402 pilot heads at epochs 18 and 16. No new fits, training references, development scoring or held-out evaluation entered these checks. Codex ran the checks read-only and subsequently exported the measurements below. Gemini Deep Research supplied suggestions to investigate. Its simulations are excluded from the evidence.

### Does acoustic diversity mainly measure identity or activity?

The 400-sample windows at stride 160 with mean square at least $10^{-4.5}$ reproduced the public active count on all 1,327 clips. There were 304,282 active frames across 14 speakers and 21 recordings. Compare global and per-recording band standardization on all eligible frames, using the same 12,000 sampled active frame positions and 32-center fit settings in the protocol. The check was repeated with the same cluster sizes. [Cluster output and gain checks](../runs/stage3a_diagnostics/clusters.txt)

Purity gives each cluster its most frequent identity and counts the fraction of frames assigned correctly. The one-identity baseline always guesses the most frequent identity in the pool. These are descriptive associations on the same audio.

| Identity | Baseline | Global purity | Per-recording purity | Clusters with a majority, global → per-recording |
| --- | ---: | ---: | ---: | ---: |
| Speaker | 19.30% | 43.33% | 24.04% | 10 → 1 |
| Recording | 14.20% | 33.58% | 17.81% | 8 → 0 |

The global solution had one cluster with 91.83% PIM, a speaker supplying 2.45% of active frames. Speaker-majority clusters held 22.67% of frames globally and 0.15% with recording-specific scaling. Use per-recording standardization for ranking only. It reduces identity concentration. These data cannot establish phone selectivity.

After the 36-clip starter, compare the initial square-root gain to active frame count over all 1,291 remaining clips, without making acquisitions. Spearman correlations were 0.953 globally and 0.984 per recording for counts. With each clip contributing fractions summing to one, they fell to 0.352 and 0.294. For the per-recording method, median active fraction in the top gain decile fell from 0.724 to 0.532 against 0.470 overall. Use fractions for both starter coverage and candidate gains. A short active interval can then count as much as a long one.

### Does blank-aware entropy vary, and what ranks highly?

Before scoring, exclude all 120 pilot IDs. From sorted remaining IDs, draw four per speaker in sorted speaker order with one Python `Random(300)` stream. Add three challenges per speaker without replacement, taking the loudest remaining clip by whole-clip RMS, then the highest mean active-frame spectral flatness in the next loudest quarter, then the largest frame-to-clip power ratio in the remaining louder half. Round group sizes up. Shuffle the 98 sorted IDs with seed 301. The [clip scores](../runs/stage3a_diagnostics/clip_scores.csv) retain this order and the supplementary screen separately.

For the 56 random clips, $U$ is the active-frame mean of non-blank mass times conditional phone entropy in nats. Correlate it with each clip's mean active non-blank mass and whole-clip dBFS.

| Head | Min | Q1 | Median | Q3 | Max | Mean mass | Mass Pearson / Spearman | dBFS Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 min | .2220 | .3211 | .3671 | .4138 | .6244 | .1797 | .769 / .813 | .048 |
| 10 min | .0430 | .0753 | .0868 | .1025 | .4216 | .1988 | .059 / .088 | .153 |

On the 42 challenges the medians were .3748 and .0909. Both heads gave 98 distinct scores across the main panel. Greedy blank occupied 98.61% and 82.67% of active frames. Respectively 21 and zero clips lacked any active non-blank winner. Comparing alternate 25-frame blocks of each clip gave rank correlations of .492 and .252 on the 56 random clips. Within the 98, just 3 and 5 of the top ten overlapped between blocks. Different blocks can contain different sounds.

Score-blind AI listening at individually adjusted playback levels suggested some speech in every main clip. A supplementary, exploratory screen of the louder half of the remaining pool took eight each in sequence for low spectral change, high low-frequency energy share and high flatness, with no repeats. A second AI listener checked eight examples blind. These judgments are informal and cannot establish either the presence of a labelable span or the prevalence of noise.

The briefly voiced, rumble-heavy `Saygotin_LR@230` ranked first on both main lists. Supplementary `Saygotin_LR@155` had no obvious speech and scored .5389 and .3599, above 96 and 97 of the original 98. **Retain uncertainty as an experimental component with reservations.** The spread is measurable, but early rankings depend strongly on non-blank mass and can reward noise. Log the mass and greedy fraction, include the component comparisons and avoid adding a noise cutoff from these examples.

### Float32 parity

For the first seven shuffled clips, all from different speakers, a NumPy in-memory `.npy` round trip of 249 × 1,024 frozen layer-18 vectors matched fresh extraction exactly. Singleton logits, $U$ and greedy sequences matched for all 14 clip/head pairs. Batching the head changed logits by at most 5.72e−6 and $U$ by 5.96e−8. Keep singleton scoring. Median encoder time was 0.820 s per five-second clip on the 98. Cache only whole public clips for ranking. Fit each supervised model on separately extracted labeled excerpts as in Stage 2.

## Stage 3B implementation and Stage 3C debugging round, December 13, 2026

**Scope.** A single bounded integration and timing check used the existing 36-clip seed-402 starter and its three-minute checkpoint. To bound encoder time and verify parity against prior measurements, I used the 56 random clips from Stage 3A, four per training speaker after excluding all 120 pilot IDs. Clustering still used the full public training pool. The three-seed comparison will rank all remaining eligible clips. No held-out references or replay seeds were used for a model fit.

Codex assisted with implementing the [ranking rules](../evenki/ranking.py), [replay](../evenki/stage3.py), timing, tests and checks. The trainer now counts actual optimizer steps and records feature setup, optimization and development time. The training procedure and checkpoint format are unchanged. Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, threadpoolctl 3.6.0, PyTorch and TorchAudio 2.11.0+cpu used the Stage 2 manifest and frozen weights. From the project root with the [course interpreter](../README.md#set-up-and-verify), the original command was

```powershell
& $coursePython -B -u -m evenki.stage3 pilot runs/stage3c_402
```

Use a fresh output directory to repeat. [Ranked purchases](../runs/stage3c_402/acquisitions.csv) · [Exposures, timings and scores](../runs/stage3c_402/replay.json) · [Epoch history](../runs/stage3c_402/402_hybrid_5m/history.json) · [Fitted checkpoint and predictions](../runs/stage3c_402/402_hybrid_5m)

| Purchase | Clips | Empty | Excerpts | Usable seconds | Phone tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reused starter | 36 | 3 | 73 | 68.071 | 817 |
| Hybrid additions | 24 | 2 | 45 | 46.021 | 557 |
| Cumulative five minutes | 60 | 5 | 118 | 114.092 | 1,374 |

The first pick was the rumble-heavy `Saygotin_LR@230` flagged in Stage 3A. After the order was fixed, the label lookup returned no usable span for this clip or `Buneeva_LR@120`. Both remained in the budget. A missing span does not establish absence of speech. All 24 picks used a varying uncertainty component. The additions covered 12 speakers and 14 recordings.

The new five-minute fit started from seed 402 with a fresh optimizer. All 118 training and 497 development excerpts were CTC-feasible. Across 18 epochs it made 270 updates. Epoch 18 gave the minimum pooled development PER, 3,286 edits over 5,560 references (59.10%). The model made six uncommon-phone matches and scored 2.58% macro recall across nine classes. This debugging result cannot establish a policy advantage.

| Measured operation | Wall seconds |
| --- | ---: |
| Public log-Mels, activity, scaling and clustering | 3.72 |
| Whole-clip XLS-R cache for 56 candidates, including load and file I/O | 47.82 |
| Ranking with previous checkpoint reload | 2.20 |
| Fresh five-minute trainer command, including Python startup | 157.98 |
| Reload and four development spot checks | 2.80 |
| Entire debugging round including remaining checks and bookkeeping | 216.86 |

Within the 157.98 s command, the trainer measured 155.55 s. Setup took 117.21 s, including 114.83 s preparing supervised features. Optimization took 16.93 s and validation took 21.32 s. The measured ranking time includes loading and checking the original encoder. That fixed cost makes direct scaling of 2.20 s by candidate count misleading.

**Verification.** All 67 tests passed. The implemented public path reproduced the 32 cluster sizes, all 304,282 active frames and the fractional gain correlation of 0.293962. Fresh extraction matched the first, middle and last rows of the disk cache exactly. All 56 candidate scores and masses matched Stage 3A. Reversing the candidate order with reference access blocked reproduced every pick. A second calculation using pairwise rank counts and a fresh sum over purchased fractions at each step also reproduced all 24 IDs and scores. The acquisition CSV, cumulative text files and training configuration agreed. An independent selected-range read reproduced the exposure totals.

Fresh same-seed initializations had identical trainable parameters. A separate edit-distance implementation reproduced the pooled edit count. Reloaded predictions matched one saved development excerpt per speaker. The new head also scored three remaining whole clips, changing all three uncertainty values. A dry run with simulated scoring and fitting checked the shared starter, nested budgets and each arm's checkpoint path under both schedules. It performed no comparative training. The Stage 2 manifest and weight pins were checked again after adding the explicit replay input check.

### Timing decision before the comparative replay

The targeted schedule has 3, 12, 15 and 9 fits at 3, 5, 10 and 20 minutes. The expanded schedule has 3, 15, 15 and 15. Only one five-minute refit was timed here. For planning, use two illustrative calculations.

- Allocate the 114.83 s of supervised feature work in proportion to excerpt counts. With 118 training and 497 development excerpts, about 22.03 s scales with the training set. Add 16.93 s of optimization and assume both grow linearly with purchased minutes. Holding the remaining cost fixed gives about $119.02 + 7.79b$ seconds for a fit at $b$ minutes.
- For a slower scenario, fit a line through the separate Stage 2 pilot trainer times of 240.54 s at three minutes and 308.06 s at ten minutes, extending it to twenty minutes. This uses historical internal trainer times. Startup and machine load can vary.

| Scenario | 39 fits + public encoding | 48 fits + public encoding | Extra fit time |
| --- | ---: | ---: | ---: |
| Five-minute timing model | 2.46 h | 3.05 h | 35 min |
| Stage 2 timing model | 3.66 h | 4.55 h | 53 min |

Both estimates include one public encoder pass at 0.820 s × 1,327 clips, about 18 minutes. They exclude repeated ranking, report checks, other overhead and Stage 4. They are planning examples, with no guarantee that actual times fall between them. The 39-fit design already answers the primary question and supplies both ten-minute ablations. Confirm the scope with the student before drawing comparative starters or running Stage 3D.

## Stage 3D paired development replay, December 13, 2026

After reviewing the timing estimates, the student chose the full five-policy curves and ran the [frozen protocol](PROJECT_PLAN.md#stage-3-replay-design-for-review) locally in PowerShell. The original command was

```powershell
& $coursePython -B -u -m evenki.stage3 full runs/stage3_full
```

All 48 fits finished in 16,205.89 seconds (4 h 30 min), including 962.78 seconds to prepare the shared public XLS-R features. Codex assisted with checking the [3,168 acquisition records](../runs/stage3_full/acquisitions.csv), seeded control orders, nested budgets and checkpoints, and reconstructing the [development scores](../runs/stage3_full/replay.json) from saved predictions.

Each cell gives **phone error rate / uncommon-phone macro recall**, both in percent, averaged over seeds 403, 404 and 405. The five policies shared one three-minute fit per seed. Each fit used its earliest minimum-PER checkpoint on the same 497 development excerpts.

| Policy | 3 min | 5 min | 10 min | 20 min |
| --- | ---: | ---: | ---: | ---: |
| Random | 85.69 / 0.00 | 51.98 / 6.71 | 42.21 / 23.06 | 36.92 / 30.48 |
| Balanced | 85.69 / 0.00 | 57.21 / 5.26 | 43.54 / 20.21 | 37.35 / 28.19 |
| Hybrid | 85.69 / 0.00 | 60.13 / 4.29 | 42.45 / 18.48 | 36.89 / 30.61 |
| Diversity | 85.69 / 0.00 | 54.74 / 7.02 | 42.28 / 18.89 | 37.21 / 29.08 |
| Uncertainty | 85.69 / 0.00 | 60.52 / 2.89 | 45.87 / 16.20 | 38.64 / 24.45 |

At ten minutes, hybrid minus balanced recall was +6.38, −2.02 and −9.57 percentage points in seed order. The mean was **−1.74 points** with sample SD **7.98 points**, calculated before rounding. The development comparison went against the expected improvement. The single primary comparison remains the ten-minute contrast on held-out speakers.

Across the three ten-minute selections per policy, 55 of 360 hybrid purchases (15.3%) and 29 of 360 balanced purchases (8.1%) yielded no usable excerpt. Mean usable audio was 209.2 and 228.0 seconds respectively. These observations describe unequal supervision at equal cost. They cannot establish whether noise caused the recall difference. Keep the policies, seeds, checkpoints and scoring unchanged for Stage 4.

## Stage 4 held-out evaluation, December 13, 2026

The primary hypothesis and the recognition thresholds were fixed in the [project plan](PROJECT_PLAN.md#stage-3-replay-design-for-review) before the held-out run. Codex assisted with the [evaluator](../evenki/stage4.py), separate [manifest preparation](../evenki/prepare.py), tests and analysis. The student chose the full 48-fit schedule before the replay. No model was retrained, reselected or tuned after looking at test results.

**Checks before evaluation.** All 72 tests passed, including synthetic quiet clips, split rejection, exact gate boundaries, unsupported classes and paired differences. Reloaded models reproduced all 1,824 predictions and edit records on 32 development excerpts across the 57 checkpoints. Rescoring the full saved development predictions reproduced the Stage 2 gate and the Stage 3D ten-minute contrast. The same settings were used for the held-out speakers, with Python 3.12.14, PyTorch and TorchAudio 2.11.0+cpu, two CPU threads, deterministic algorithms, batches of eight and greedy CTC decoding.

**Original command.** From the project root using the [course interpreter](../README.md#set-up-and-verify), the one-time run used

```powershell
& $coursePython -B -u -m evenki.stage4 evaluate
```

The [roster](../runs/stage4/checkpoints.json) was written before building [the test manifest](../data/ctc_test_v1/manifest.json). All six Mel checkpoints shared identical training scales. Each of the other 51 checkpoints used the same verified XLS-R weights and layer. Each frozen input representation was computed once per excerpt in memory. The Stage 3 whole-clip ranking array was excluded. The original `ctc_v1` files remained unchanged and a fresh default build matched them byte for byte.

**Coverage.** The [test audit](../data/ctc_test_v1/audit.json) records 824 scored excerpts across 412 clips, eight recordings and five speakers. They contain 1,327 words and 8,836 X-SAMPA tokens in 11.52 minutes, including 20 excerpts and 165 tokens from 18 clips below the acquisition threshold. All nine uncommon classes had support. Comparing identifiers found no shared speaker, recording, clip, span, word or phone ID across the test and train/dev references.

**Held-out decision.** The one-time evaluation completed in 318.22 seconds after the development checks. Each of the 57 fits scored all 824 excerpts. All were CTC-feasible. The full-pool XLS-R mean PER was **33.82%** (sample SD 0.22 points). It beat linear CTC in three of three pairs and the worst speaker mean was 45.07%. It exceeded the 30% pooled limit. Under the frozen rule, the policy results are **exploratory**.

**Primary comparison.** At ten minutes, mean uncommon-phone macro recall was 15.28% for hybrid and 19.11% for balanced. Hybrid minus balanced was +5.69, −8.53 and −8.66 percentage points for seeds 403, 404 and 405. The mean of **−3.83 points** (sample SD 8.24 points) goes against the expected improvement. Omitting VIU changed the mean to +0.77 points. The primary result retains all speakers. The [earlier interval study](../archive/experiments/DESIGN.md) had already used these five speakers, a limitation on test independence for the broader project.

**Verification after scoring.** The command below reproduced the [complete summary](../runs/stage4/summary.json) exactly from [saved predictions](../runs/stage4/predictions). A separate calculation using prefix edit distances, the fixed alignment tie order and exact fractions for recall checked all 46,968 predictions. The edit counts, per-phone matches and false positives, `a:` to `a` counts, [CSV scores](../runs/stage4/scores.csv) and paired result agreed. Neither check ran the models on test audio again.

```powershell
& $coursePython -B -m evenki.stage4 report
```

The [Stage 4 results](STAGE4.md) give all five policy curves, the paired scores, training exposure, speaker sensitivity and phone-level error analysis. Use the saved outputs for Stage 5.

## Stage 5 reproduction and submission materials, December 13, 2026

**Scope.** The [executed notebook](../stage5/Evenki.ipynb) uses the 57 saved sets of test predictions and their original development records. It recomputes all 46,968 held-out sequence scores and checks all 28,329 development predictions. The ten-minute hybrid minus balanced difference computed from class matches and reference counts agreed with Stage 4 at −3.83 points (sample SD 8.24). The separate development comparison was −1.74 points (SD 7.98). Full-pool test PER remained 33.82%, so policy comparisons remain exploratory. No new qualification or replay fits, model selection, held-out inference or changes to the scoring rules were made.

**Training evidence.** The [curve code](../evenki/curves.py) verifies all 1,026 epoch records and all 57 earliest minimum development PER choices against the run summaries and the Stage 4 roster. The [appendix](../stage5/Training_curves.pdf) shows training and development CTC loss, development PER and selected epochs on 19 pages. The first full-pool seed, 399, illustrates how training loss can keep falling after the selected epoch. The nine qualification fit times summed to 10,526.75 seconds. The full replay including ranking took 16,205.89 seconds. These times exclude preliminary investigations.

**Interpretation.** At ten minutes the hybrid purchases contained 156.3 uncommon tokens on average versus 143.0 for balanced. The mean number of distinct (uncommon phone, training speaker) pairs was 60 versus 67. The model took an average of 486 versus 546 optimizer steps. These descriptive differences come from the [revealed training data](../runs/stage3_full/replay.json) and epoch logs. Equal audio budgets left unequal supervision and numbers of updates. No single cause for the recall difference can be identified.

**Clip export.** The [ranked CSV](../stage5/ranked_clips.csv) contains three seeds × five policies × 240 purchases. Repeating the 36 shared starter picks in each order adds 432 rows to the 3,168 acquisition records. The notebook checks the original ID files at all four budgets, clip timestamps, speakers, eligibility and training exposure. The [guide](../stage5/Clip_guide.md) illustrates balanced seed 403 for early speaker coverage. This is the first registered draw. The example's first 36 clips cover all 14 training speakers. The export keeps acquisition order and uses project-relative checkpoint paths.

**Verification.** In a clean extraction using the course environment, all 72 tests passed and `evenki.stage4 report` reproduced the saved summary. The [README commands](../README.md#reproduce-the-analysis-without-fitting-models) executed all 13 notebook code cells. Their outputs matched the original run. The three PNGs and ranked CSV were byte-identical and all 19 curve pages had identical drawing instructions. The first notebook draft saved plots without displaying them because the plotting backend was noninteractive. Displaying the PNGs directly fixed the issue. The [eight-page report](../stage5/Evenki_report.pdf) and [eleven slides](../stage5/Evenki_presentation.pptx) were rendered and reviewed. Chart data and the presence of presenter notes were checked. Native PowerPoint playback was not tested.

**Contributions.** Quinn Weisenfeld chose the five-policy scope, requested the public-audio diagnostic checks and ran the comparative replay. Codex assisted with the notebook, analysis, export, visualizations, writing, slides, tests and packaging. The [editable report](../stage5/Evenki_report.md) includes the dataset, method and AI credits. The local package is for student review. No external submission was made.

## Stage 5 report revision, December 13, 2026

**Scope.** The [research paper](../stage5/Evenki_final_report.pdf) and [LaTeX source](../stage5/Evenki_final_report.tex) supersede the initial report. They retain the original comparison, the failed recognition criterion and the exploratory interpretation. No training, held-out model inference, selection or scoring rules changed. The discussion now answers the proposal's broader question about overall error and uncommon recall, including the within-seed example from seed 405. The new explanatory examples are descriptive analyses of saved counts.

**Phone and speaker effects.** Reordering the sums over seeds and classes decomposes the mean recall difference into nine terms. The 7 versus 31 matches of `n_j` give −2.96 percentage points of the −3.83-point gap. The overall excess of uncommon training tokens for hybrid coexisted with fewer `n_j` examples and fewer speakers supplying them. The notebook also checks why the comparison is sensitive to speaker VIU, who provided 38 of the 48 test references for `s_j`. Without VIU, the three evaluations give 13 hybrid and 4 balanced matches in 30 opportunities. This does not establish a causal effect of removing a speaker or of changing the training distribution.

**Reproduction.** An isolated extraction of the revised package passed all 72 tests. The saved-prediction report reproduced −3.83414866602001 points, with sample SD 8.244276725156789. All 18 notebook code cells ran and their outputs matched. The three report figures and the 19-page training supplement reproduced the same PDF drawing instructions. The original PNGs and ranked CSV matched byte for byte. Tectonic 0.17 built the paper from the source and regenerated figures. The distribution copy uses relative paths for the 68 configurations and two acquisition tables that recorded the original project directory. Source logs and the original submission package remain unchanged.

**Review.** Codex assisted with the paper, mathematical explanations, source checks, figure code, speaker analysis, testing and packaging. The contribution statement and AI log remain for the student's review. The original log identifies the two informal listening checks without recording their model names. External repository publication, testing instructor access and Canvas submission are separate from these local checks.

## GitHub reproduction check, December 13, 2026

**Public access.** The paper links to the [repository](https://github.com/Quinn6965/evenki-clip-selection), [notebook](../stage5/Evenki.ipynb) and [training supplement](../stage5/Training_curves.pdf). Codex checked the links embedded in the PDF without signing in. The public ZIP for [the first published revision](https://github.com/Quinn6965/evenki-clip-selection/commit/b2f937163add85e8d23bd85f8e65e7d5c811488d) matched all 487 release files. A separate signed-out Git clone passed the same 72 tests with Windows line-ending conversion enabled.

**Repository inputs only.** A fresh Python 3.12.14 environment with the [README dependencies](../README.md#reproduce-the-analysis-without-fitting-models) passed the dependency check and all 72 tests. Rescoring 46,968 held-out predictions reproduced the complete Stage 4 summary, including the failed 30% check and the ten-minute difference of −3.83415 points (sample SD 8.24428). All 18 notebook code cells ran, including the checks on 28,329 development predictions. The displayed results matched. Jupyter split one printed message into two consecutive output records.

**Paper and figures.** The notebook regenerated all eight derived files after they were set aside in the downloaded copy. The three PNGs and the 3,600-row ranked CSV were byte-identical. The three PDF plots and all 19 pages of the supplement matched the published drawing instructions. All 155 numerical entries in Tables 1–6 matched the records at the displayed precision. Tectonic 0.17 rebuilt the paper from the downloaded source and regenerated figures. The PDF encoding differed, but the text, links and all nine pages rendered at 144 dpi matched.

**Checks with additional local inputs.** Using the original corpus, the downloaded code reproduced both manifests and their payloads byte for byte. The full-pool diagnostic, qualification and pilot outputs matched. With the original checkpoints, development audio and XLS-R weights, `evenki.stage4 check` reproduced predictions on 32 development excerpts across all 57 models. These extra checks used files outside the public download. No full retraining or new held-out inference was performed. The contribution statement and AI log remain for student review.
