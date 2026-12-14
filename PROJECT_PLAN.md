# Evenki transcription project roadmap

**Current milestone, December 13, 2026.** The [GitHub repository](https://github.com/Quinn6965/evenki-clip-selection) brings together the [revised paper](stage5/Evenki_final_report.pdf), [LaTeX source](stage5/Evenki_final_report.tex), [notebook](stage5/Evenki.ipynb) and supporting records. The policy results remain exploratory. The student will review the contribution statement and AI log. [Reproduction instructions](README.md#math-300-submission) · [Stage 2 evidence](STAGE2.md) · [Stage 3 protocol](#stage-3-replay-design-for-review) · [Stage 4 results](STAGE4.md)

**Research question.** At a fixed annotation budget, does selecting Evenki clips by acoustic diversity and model uncertainty improve uncommon-phone recall over speaker-balanced random selection? The primary comparison is at **10 minutes**. A recognizer that takes a WAV excerpt and returns an ordered sequence of X-SAMPA phones comes first.

The archive uses supplied phone boundaries for its recognition scores. Use those scores as historical evidence. For the restart, evaluate phone sequences by edit distance and set the full-pool qualification target at **30% phone error rate (PER)**. The course guide calls for simple baselines, separated evaluation data, training curves, reproducible code, and a mathematical explanation. [Original proposal](archive/Final_Project_Proposal_Phonetic_Transcription.docx) · [Course guide](archive/MA515%20Project%20Guide.docx) · [Archived experiment summary](archive/experiments/DESIGN.md)

## Project stages

| Stage | Work | Completion evidence |
| --- | --- | --- |
| **1. Build the audio-to-phone pipeline** | Prepare verified train and development manifests. Implement a linear log-Mel baseline and a temporal CNN with connectionist temporal classification (CTC). Train, score, and transcribe a raw WAV through the local tools. | A repeatable development pilot, a tested scoring routine, a saved checkpoint, and an audio-only inference command. |
| **2. Qualify the recognizer** | Add frozen XLS-R 300M layer 18 features with a trainable projection into the same CNN. Compare full-pool fits on identical excerpts and then run a separate 3-to-10-minute speaker-balanced development pilot with the selected recipe. | The full-pool model passes the development quality gate and the low-label pilot shows learning. |
| **3. Compare clip-selection policies** | Compare random, speaker-balanced random, diversity, uncertainty and hybrid selection at 3, 5, 10 and 20 minutes. Pair three seeds, share each starter, and refit from matched initial weights on the labels purchased so far. | Acquisition orders, per-budget logs and 48 unique development checkpoints for the final comparison. |
| **4. Evaluate on held-out speakers** | Score the frozen full-pool and replay checkpoints in one final evaluation. Confirm the full-pool qualification and report the paired hybrid-minus-balanced uncommon-phone recall at 10 minutes, alongside PER, exposure counts, speaker results, and leave-one-speaker-out sensitivity. | Saved predictions, edit counts, and an interpretation that acknowledges the archive's prior use of these test speakers. If the full-pool check fails here, treat the replay as exploratory. |
| **5. Reproduce and submit** | Re-run the scoring and figures from saved outputs. Deliver the README, reproducible notebook, report, presentation, and ranked clip CSV with a short guide. Connect the findings to the course mathematics and record substantive AI assistance. | A reader can reproduce the main comparison and trace report claims to specific runs and sources. |

**Stage 2 gates.** Across three paired full-pool fits, require mean development PER at or below 30%, a win over linear log-Mel CTC in at least two of three seeds, and mean PER at or below 50% for each development speaker. Choose the qualifying model with the lowest mean development PER, with the log-Mel CNN winning a tie. In the separate low-label pilot, require improvement from 3 to 10 minutes and a correctly matched uncommon phone on at least two development speakers. Define uncommon phones as the least frequent quarter of development classes with at least five reference occurrences across two speakers. Freeze the set before final scoring. If either development gate fails, finish with the benchmark and failure diagnosis. A revised approach gets its own documented protocol.

Across selection policies, hold the architecture, decoder, training recipe, and development set fixed. The development annotations are a shared resource outside the acquisition budget. Hybrid ranking combines acoustic coverage on the unlabeled training pool with uncertainty from the previous checkpoint, downweighting frames dominated by CTC blank. Lin and Bilmes provide evidence for studying diversity under a fixed budget. Evenki uncommon-phone recall is the outcome this replay tests. [Lin and Bilmes](https://people.ece.uw.edu/bilmes/p/mypubs/lin2009-submod-active-seq.pdf)

## Stage 2 qualification protocol, frozen December 12, 2026

**Expectation before the new fits.** Frozen XLS-R features will lower mean development PER relative to the log-Mel CNN and satisfy all three full-pool criteria below. A tied or higher mean contradicts the expected improvement. A lower mean can still fail qualification. With the selected recognizer, increasing the balanced annotation budget from three to ten minutes should lower PER and yield uncommon-phone matches on at least two development speakers. Failure of either pilot condition ends the replay plan under this protocol. The later selection hypothesis is a positive ten-minute hybrid-minus-balanced difference in uncommon-phone macro recall. Zero or a negative difference would count against it.

**Controls and decision order.** Seed 398 informed development, including the choice to retain the 40-channel projection. Exclude it and the historical 128-channel experiment from qualification. Keep the five test speakers reserved. Development annotations are shared outside the training budget.

1. Use the same ordered [1,327 training clips](runs/stage2_full_pool_cnn_diagnostic_clips.txt) from `ctc_v1` for linear log-Mel CTC, log-Mel CNN and frozen layer-18 XLS-R with the 1,024-to-40 projection and the same CNN. Run each with seeds **399, 400, 401**, initializing afresh and seeding the shuffle separately with the same seed. Keep 18 epochs, batches of eight, AdamW (learning rate 0.0003, weight decay 0.01), two CPU Torch threads and greedy CTC. Select the earliest epoch at minimum pooled development PER, over the same 497 excerpts and 5,560 reference tokens. Preserve every epoch's losses, scores and timings.
2. A CNN qualifies if its arithmetic mean of the three pooled PERs is **≤ 30%**, its PER is strictly lower than the paired linear model in **at least two seeds**, and the mean PER for **each** development speaker is **≤ 50%**. Compare unrounded values. Select the lowest mean among qualifying CNNs, preferring log-Mel on a tie. If neither qualifies, stop with the benchmark and error analysis.
3. Only after a full-pool pass, draw 120 eligible training clips without replacement using Python `random.Random(402)`. Start from sorted public clip IDs grouped by speaker. At each step choose uniformly among available speakers with the fewest selections, breaking ties from a sorted list, then choose one of that speaker's remaining clips uniformly. Take the first 36 and all 120 for the respective fits. Charge five seconds even for empty selections. Reinitialize the qualifying model and optimizer at both budgets with seed **402** and the same recipe. Pass only if the ten-minute pooled development PER is strictly lower than at three minutes and at least two distinct development speakers have an aligned uncommon-phone match at ten minutes. Keep this pilot separate from later replay starters.

**Frozen uncommon phones.** Count classes with at least five development references across at least two development speakers. There are 34. Take the bottom quarter rounded up and include all ties at its endpoint. The eighth and ninth classes have 42 references each. The fixed set is `f`, `e`, `s_j`, `@:`, `e:`, `s`, `G`, `n_j`, `p` (241 tokens). For each class divide matches in the existing minimum-edit alignment by its reference count, then average the nine recalls equally. Deletions and substitutions lose matches. A prediction with no matching reference adds no credit. For subsets missing a class, report its support as zero, recall as undefined and the number of classes actually averaged. Never replace a missing class. Preserve the same set in final evaluation.

**Evidence.** Show all three seeds, arithmetic means, sample standard deviations across seeds and within-seed differences. Use pooled token counts for PER. Report per-speaker values and recompute pooled PER and macro recall omitting one speaker at a time without retraining. These describe sensitivity to the four development speakers and training randomness. They do not provide a population confidence interval. Generate training and development curves with selected epochs marked. Examine the `a:` to `a` confusion and uncommon-phone support. If either gate fails, diagnose the benchmark without relaxing thresholds, drawing extra seeds or evaluating test speakers.

<a id="stage-3-replay-design-for-review"></a>

## Stage 3 replay protocol, frozen December 13, 2026

**Primary comparison.** At ten minutes, does the hybrid improve uncommon-phone macro recall over speaker-balanced random selection? For each seed $s$, compute $d_s=100(R_{\mathrm{hybrid},s}-R_{\mathrm{balanced},s})$ in percentage points using the frozen Stage 2 classes and alignments. Expect a positive mean. Zero or a negative mean counts against the hypothesis. Report each difference, the mean and the sample SD. Stage 3 provides development evidence. The single primary result comes from Stage 4.

### Stage 3A · Evidence behind the revision

The [Gemini Deep Research proposal](research/Deep%20Research%20%28Gemini%29%20-%20Evenki%20Active%20Learning%20Clip%20Selection.docx) suggested alternatives. The [real-audio checks](EXPERIMENT_LOG.md) informed these decisions before the comparison.

- Switching from global to per-recording scaling reduced [cluster purity](runs/stage3a_diagnostics/clusters.txt) by speaker from 43.33% to 24.04% and by recording from 33.58% to 17.81%. Purity measures the fraction of active frames assigned correctly if each cluster predicts its most frequent identity. Always predicting the most common identity gives 19.30% and 14.20% respectively. Some identity information remains.
- With per-recording scaling, the Spearman correlation between diversity gain and active-frame count across the 1,291 candidates remaining after the seed-402 starter fell from 0.984 for raw counts to 0.294 for per-clip fractions. Give each clip one unit of coverage. Replace the draft inverse-square-root score with the exact increase in a concave coverage function.
- The three-minute pilot gave distinct [uncertainty scores](runs/stage3a_diagnostics/clip_scores.csv) to all 98 clips in the main check. Scores tracked nonblank mass closely on the 56 randomly drawn clips ($\rho=0.813$). Rumble can also score highly. Retain blank weighting and monitor these failure modes. Whether the rankings improve phone recall remains open.

### Stage 3B · Selection rules

**Information available to the selector.** Use only the 1,327 eligible training clips from 21 recordings and 14 speakers, their public metadata, and the policy's preceding checkpoint where applicable. Keep the training index, labels, excerpt boundaries, development and test audio out of ranking. Fix the entire ordered batch before calling `training_excerpts`. Charge five seconds for every pick, even when it yields no usable excerpt. Never replace an empty acquisition.

**Activity.** Downmix each recording and resample to 16 kHz before slicing. On each whole five-second clip use 400-sample windows every 160 samples, without padding. The active set $A_i$ contains windows with unweighted RMS at least $10^{-45/20}$ (−45 dBFS). Verify the public activity fractions and 304,282 active frames across the pool. Compute activity before any feature standardization or XLS-R normalization.

**Uncertainty.** Before the seed loop, encode each of the 1,327 public five-second training clips separately with frozen XLS-R. Share one float32 layer-18 cache (249 × 1,024 per clip) across all seeds, policies and rounds. Apply the preceding model's projection, interpolation and CNN in evaluation mode to obtain 498 rows of 42 logits. Keep the Stage 2 excerpt-level training and evaluation pipeline separate. A whole clip changes both waveform normalization and attention context, so slicing its vectors cannot reproduce excerpt features.

For active frame $t$, let $m_t$ be the sum of the 41 nonblank probabilities from the full softmax. Compute $q_t$ by applying softmax to the 41 phone logits alone. Use natural logarithms.

$$
U_i = \frac{1}{|A_i|}\sum_{t\in A_i}m_t
\left[-\sum_{k=1}^{41}q_{t,k}\log q_{t,k}\right].
$$

This measures uncertainty about phone identity weighted by nonblank probability. It excludes uncertainty about whether a frame is blank. Keep every active frame in the denominator, with no extra probability threshold. Hold $U_i$ fixed within each acquisition round.

**Diversity.** For ranking alone, standardize each of the 40 log-Mel bands within each recording using all eligible frames, including inactive ones. Compute population means and standard deviations in float64, floor the standard deviations at `1e-5` and use float32 statistics. Order active frames by clip ID then time. Sample 12,000 without replacement with `np.random.default_rng(300).choice`. Fit 32 centers once using `scipy.cluster.vq.kmeans2` with `minit="++"`, `iter=15` and `seed=300`. Assign each active frame to its nearest center with `vq`. Limit BLAS to one thread for these operations. Share the centers and assignments across seeds and policies.

Let $f_{ic}$ be the fraction of clip $i$'s active frames in cluster $c$. For selected clips $S$, including the starter and earlier picks in the batch, let $N_c=\sum_{j\in S} f_{jc}$. Score each remaining clip by

$$
D_i=\sum_{c=1}^{32}\left(\sqrt{1+N_c+f_{ic}}-\sqrt{1+N_c}\right).
$$

A fixed addition to an already well-covered cluster earns less because the square root has decreasing slope. Add the winning clip's fractions to $N$ after each pick.

**Combining scores.** At each pick rank each component separately among the $n$ remaining candidates, smallest first with average ranks for ties. Convert one-based ranks to $(r-1)/(n-1)$, using zero for constant scores or a lone candidate. Percentiles replace the draft min–max scaling to reduce sensitivity to outliers, but can amplify small differences. Maximize the mean of the two percentiles for the hybrid, or the corresponding single percentile for each component policy. A constant $U$ leaves diversity to decide the hybrid ordering. Log that event. Break all final ties by ascending clip ID and remove the winner.

### Stage 3C · Checks before the comparison

Use the public clip view in `evenki/data.py`, selection functions in `evenki/ranking.py`, a replay script in `evenki/stage3.py` and focused cases in `tests/test_ranking.py`. Reuse the Stage 2 balanced draw, trainer, checkpoint loader and scorer. Check small hand calculations for entropy, coverage updates, ranks and ties. Verify repeatability, no repeated or ineligible IDs, nested budgets, balanced prefixes and identical starting weights. With a fixed checkpoint, changing or withholding hidden annotations must leave the ranking unchanged. Compare cached and direct whole-clip scores.

The separate [seed-402 debugging round](runs/stage3c_402/replay.json) used the saved three-minute pilot, 24 hybrid purchases and a fresh five-minute refit. Its candidates were the 56 random Stage 3A clips, four per speaker after excluding the 120 pilot clips. The checks covered the saved order, budget, exposures, checkpoint reload and elapsed times. The student chose complete component curves after reviewing the [cost estimates](EXPERIMENT_LOG.md#timing-decision-before-the-comparative-replay), before any comparative fits. Keep the pilot and debugging outputs out of the comparison.

### Stage 3D · Paired development replay, frozen December 13, 2026

For seeds **403, 404 and 405**, draw 240 clips with the Stage 2 `balanced_draw` rule. Share the first 36 and their single fitted checkpoint across all five policies within that seed. Continue this order for speaker-balanced random. For uniform random, draw `random.Random(1000 + seed).sample(sorted(remaining), 204)` once after the starter. Each acoustic policy ranks all remaining eligible training clips at every round. Use the following cumulative budgets without replacement.

| Minutes | Clips | Added | Checkpoint for uncertainty and hybrid |
| ---: | ---: | ---: | --- |
| 3 | 36 | 36 | Shared balanced starter, no ranking |
| 5 | 60 | 24 | Shared three-minute model |
| 10 | 120 | 60 | Each policy's own five-minute model |
| 20 | 240 | 120 | Each policy's own ten-minute model |

**Frozen schedule (`full` mode).** Each seed has one shared three-minute fit and five separate fits at each of five, ten and twenty minutes, one per policy (`random`, `balanced`, `diversity`, `uncertainty`, `hybrid`). This gives $3(1+5\times 3)=48$ unique fits. Both component curves are diagnostic. The sole primary hypothesis remains a positive ten-minute hybrid minus balanced difference in uncommon-phone macro recall.

At each fit, restore the same seed's original trainable initialization, reset the shuffle seed and optimizer, and train on cumulative excerpts in acquisition order. Keep the qualified 40-channel XLS-R recipe, 18 epochs, batches of eight, two Torch threads, greedy decoding and earliest minimum pooled development PER. Previous checkpoints supply scores only. Full-pool and pilot weights never enter this replay.

Save the ordered clip and recording IDs, timestamps, speaker, seed, policy, round, rank and available score components. Track score ranges, nonblank mass, activity and recording concentration. After revealing each batch, record empty purchases, usable excerpt seconds and counts, phone tokens and contributing speakers per phone. Preserve configurations, training and development curves, update counts, timings, selected checkpoints and predictions in fresh run directories. Equal purchased duration can yield different amounts of speech, supervision and optimization.

## Stage 4 · One held-out evaluation

**Implementation frozen December 13, 2026, before test scoring.** Use the saved development-selected `best.pt` files for linear, CNN and XLS-R in `runs/stage2_qualification` (399–401) and the full replay in `runs/stage3_full` (403–405). Check the 57 heads on development batches first. Record the exact paths and epochs before creating `data/ctc_test_v1`. Apply each verified frozen frontend once per labeled excerpt, with the original training-only Mel normalization or the original layer-18 encoder. Use the same greedy CTC decoder, batches of eight, two CPU threads, edit alignment and nine fixed uncommon phones. Report the paired differences in seed order. Recompute summaries from saved predictions without further model evaluation.

After freezing the fit list, checkpoints, policies and scoring, build a separate test manifest for the five reserved speakers. Apply Stage 1 development excerpt rules, including quiet clips. Check speaker isolation and leave `ctc_v1` unchanged. Score all **nine** Stage 2 qualification checkpoints and all **48** unique replay checkpoints once, giving **57 evaluations**. Exclude exploratory, pilot and debugging fits.

Check the already chosen full-pool XLS-R model on unrounded test scores. Require mean pooled PER ≤ 30%, strictly lower PER than paired linear CTC in at least two of three seeds, and mean PER ≤ 50% for every test speaker. If any condition fails, report the replay as exploratory. Never reselect the model, change classes, tune policies or add seeds using test results.

Preserve predictions and edit counts. Alongside the primary contrast, report PER, component policies, other budgets, per-phone support, matches, false positives, `a:` to `a` errors and per-speaker results. Omit one evaluation speaker at a time and rescore without retraining. Keep unsupported recalls undefined and state how many fixed classes enter each mean. The paired SD describes variation over seeds on the same speakers. Disclose the archive's prior use of these speakers and the limits of generalizing to other speakers or languages.

**Outcome recorded December 13, 2026.** All 57 frozen checkpoints were scored once. Full-pool XLS-R beat linear in all three pairs and every speaker mean was below 50%, but its mean pooled PER was 33.82%, above 30%. The exploratory ten-minute hybrid minus balanced recall difference was **−3.83 percentage points** (sample SD 8.24). The positive hypothesis was unsupported. Retain the original design and use [saved scores](runs/stage4/scores.csv) and [predictions](runs/stage4/predictions) for all further reporting. [Results and limitations](STAGE4.md) · [Verification](EXPERIMENT_LOG.md#stage-4-held-out-evaluation-december-13-2026)

## Stage 5 · Reproduction and submission

Recompute scores and figures from saved predictions and logs. Verify the paired ten-minute contrast and mark chosen epochs on training and development loss curves. Deliver code, the README with dependencies and commands, a reproducible notebook, report, presentation and timestamped ranked CSV with a short guide to the first 20 minutes. Explain how the sequence task differs from the original interval proposal, connect the reasoning to course mathematics, and distinguish purchased audio from annotator time. Include negative results, limitations, the experiment record, individual contributions and credit for data, methods, software and substantive AI assistance.

**Local completion, December 13, 2026.** The [notebook](stage5/Evenki.ipynb) reproduced the ten-minute recall contrast directly from phone counts and rebuilt the ranking export, figures and [training appendix](stage5/Training_curves.pdf). The [presentation](stage5/Evenki_presentation.pptx) and [guide](stage5/Clip_guide.md) use seed 403, the first planned draw, as the example. The CSV retains all 15 orders. A clean extraction passed the test suite and reproduced the saved analysis without model weights or additional test inference. The [experiment log](EXPERIMENT_LOG.md#stage-5-reproduction-and-submission-materials-december-13-2026) records the evidence. The student retains responsibility for reviewing the course submission and the contribution statement.

## Stage 1 architecture

```mermaid
flowchart LR
    S[Archived WAVs and source tables] --> P[Verify inputs and prepare manifests]
    P --> C[Public five-second clip index]
    P --> R[Train and development sequence references]
    C --> A[Selected training clip IDs]
    A --> L[Reveal selected training excerpts]
    R --> L
    L --> F[16 kHz audio and log-Mel features]
    R --> V[Load frozen development excerpts]
    V --> F
    W[New WAV excerpt] --> F
    F --> M[Linear CTC baseline or residual temporal CNN]
    M --> D[CTC decode to phone tokens]
    L --> T[CTC loss with training targets]
    M --> T
    R --> E[Development scorer]
    D --> E
```

### Data and loading

- **Inputs.** Use the pinned DoReCo release, the WAV files, and the frozen **14 train / 4 development / 5 test speaker** split in `archive/data/`. The prior read-only audit verified 36 WAV hashes, four source tables, five prepared manifests, and the source join for 44,410 train and development phone IDs. Carry forward stable source IDs and keep all newly generated files outside `archive/`. Stage 1 prepares train and development references. [DoReCo Evenki dataset](https://doreco.huma-num.fr/languages/even1259)
- **Budget unit.** Use the archived nonoverlapping five-second clips and their training eligibility rule. Each selected clip costs five seconds. Its public record contains the clip ID, recording ID, speaker, split, sample bounds, and acoustic activity. Keep labels in a separate reference manifest. Keep the training-data interface explicit with a list of selected clip IDs that returns only those clips' labeled excerpts.
- **Training and scoring unit.** Join the released words and phones using `wd_ID`. Group complete words with valid ordered phone labels from the same utterance and clip. Break at unlabeled or flagged words, ambiguous overlaps, and gaps greater than **250 ms**. Use the first and last word times as the excerpt bounds. Exclude words that cross a clip cut and record exclusions by reason. Keep single-word excerpts and report their share. The draft feasibility probe yielded **2,695 training excerpts and 497 development excerpts**, about **45.7 and 7.5 minutes** of excerpt audio. Rerun the counts once the final rules are applied. Chodroff et al.'s Evenki study is a reference for annotation constraints. Its reported task is forced alignment. [Chodroff, Ahn, and Dolatian, §3](https://eleanorchodroff.com/articles/ChodroffAhnDolatian_LangSpecificCrossLangForcedAlignmentComparison_LDC2024.pdf)

  **Step 1 decision.** Use the phone table's `u_ID` within each recording as the utterance key. Restrict the word timeline to the frozen recording speaker before checking breaks and overlaps. This excludes 76 speakerless rows from the overlapping annotation layer in `Yeryomina_Lyubov_LR`. A word ending exactly at a clip cut fits in the preceding clip, and a gap of exactly 250 ms can join words in the same utterance and clip. Compare times in exact milliseconds before mapping each millisecond to 16 samples. A read-only probe with this rule yielded 2,694 training excerpts and 497 development excerpts. It removed one break introduced by a speakerless row, with the same retained audio duration and phone counts as the draft. Verify these counts during manifest preparation.

- **Manifest contract.** Store one JSONL row per excerpt with `span_id`, `clip_id`, `recording_id`, `speaker_id`, `split`, `start_sample`, `end_sample`, an ordered `phones` array, and source word and phone IDs. Use integer half-open sample bounds at 16 kHz. Keep exact symbols such as `a:` and `tS` as single tokens. Store the release and input hashes, split hash, filter settings, counts, and label durations with the manifest. A rebuild from the same inputs should produce the same rows and digest.
- **Audio contract.** Decode PCM WAV, downmix to mono float32, and resample the recording to 16 kHz before slicing. Reuse the archived 40-band log-Mel recipe with a 400-sample Hann window, 160-sample hop, no centering, and a log floor. A five-second input has **498 frames × 40 bands**. Fit per-band scaling on eligible training audio and store it with the checkpoint. Development and inference use those same statistics. Time feature extraction before deciding whether to cache the resampled recordings or features. [Archived audio frontend](archive/data/v1/frontend.json)

### Model, training, and scoring

| Component | Stage 1 contract |
| --- | --- |
| **Vocabulary** | Keep the ordered 41-phone archive inventory. Assign blank ID `0` and phone IDs `1–41`. Record the inventory in every checkpoint and reject a vocabulary mismatch on reload. |
| **Linear baseline** | Apply a linear `40 → 42` layer at each frame. Use the same CTC loss, decoder, and development references as the CNN. |
| **Temporal CNN** | Adapt the archived architecture. Use a stride-one width-5 stem (`40 → 256`), three residual blocks with two width-3 convolutions each at dilations `1, 2, 4`, then a width-1 `256 → 42` head. Preserve the frame axis. The receptive field is 33 frames at interior positions, with 1,243,434 trainable parameters for the full model. |
| **Batch** | Pad features to `[B, T, 40]`. Carry frame lengths, concatenated phone targets, and target lengths. Mask padded hidden activations before each subsequent temporal convolution so a short excerpt's valid logits agree when it is run alone or in a padded batch. Return logits `[B, T, 42]`. |
| **Loss and decode** | Apply log-softmax and pass `[T, B, 42]` to PyTorch `CTCLoss`. A target with `U` phones and `R` adjacent repeats needs at least `U + R` frames. Mark infeasible targets and count their exclusion from training and development loss. Use the full frozen benchmark of valid audio for development PER, including empty predictions. At decode time, take the best class per valid frame, merge adjacent equal classes, and then remove blanks. |
| **Development score** | Align predictions to references with minimum edit distance and a fixed tie order of match, substitution, deletion, insertion. Save substitution, deletion, and insertion counts and compute pooled PER as their sum divided by the number of reference phones. Save per-speaker scores and the decoded sequences so totals can be audited. |
| **Inference** | Accept a PCM WAV of 400 to 80,000 samples after resampling. A checkpoint provides the vocabulary, frontend settings, training normalization, architecture, and weights. Return a JSON array of X-SAMPA tokens. Surface invalid audio, unsupported lengths, and checkpoint mismatches with actionable errors. |

Zhang et al. provide a direct precedent for convolutional CTC phone recognition. The first-stage CNN retains the archive's one-dimensional convolutions and adds a blank class, sequence loss, and length-aware batching. [Archived CNN](archive/evenki/model.py) · [Zhang et al.](https://www.isca-archive.org/interspeech_2016/zhang16b_interspeech.html) · [Graves et al.](https://www.cs.toronto.edu/~graves/icml_2006.pdf) · [PyTorch CTC contract](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CTCLoss.html)

Stage 2 introduces XLS-R as a separate feature comparison. Align its native frame centers to the shared 10 ms grid before passing 40 projected channels to the CNN. Reitmaier et al. give layer 18 a precedent in cross-lingual phone recognition. Boulianne's multilingual fine-tuning results support testing transfer on Evenki. The frozen encoder has its own performance to measure. [Reitmaier et al., Appendix A](https://reitmaier.io/publications/chi2024_cultivating_slt/Reitmaier_et_al_2024_Cultivating_Spoken_Language_Technologies_for_Unwritten_Languages.pdf) · [Boulianne](https://aclanthology.org/2022.findings-acl.180/)

## Stage 1 creation plan

Keep the local package small. Put the shared WAV and feature code in `audio.py`, the selected-excerpt loader in `data.py`, both heads in `model.py`, and decoding and edit-distance scoring in `sequence.py`. The prepare, train, and transcribe commands call those components.

1. **Review the excerpt rules.** Use the join probe as evidence, review the 250 ms grouping rule and audited exclusions, and spot-check the intended audio and phone sequence on at least three train or development examples. Include a clip edge, a gap or label tag, and a multi-character phone. Record any change to the rules before building the benchmark. Lecture 6 is the reference for split and evaluation choices.
2. **Build the manifest command.** In a new local `evenki/` package, implement `python -m evenki.prepare` for the archive inputs and an output such as `data/ctc_v1/`. Verify hashes, speaker membership, join cardinality, bounds, vocabulary, and exclusions. Rebuild in a fresh directory and compare the digests. Review coverage by speaker, phone support, and usable excerpt minutes. Freeze the initial manifest version after the checks pass.
3. **Build audio loading and batching.** Share decoding and log-Mel extraction between training and transcription. Materialize label-bearing rows only for selected training clip IDs. Check sample cuts against a known WAV, the 498-frame five-second reference, stable normalization when development data changes, and mixed-length batch parity. Use the course Python environment already present with Python 3.12 and CPU PyTorch and TorchAudio 2.11.
4. **Implement CTC, the scorer, and both model heads.** Start with linear logits to verify the full shape and length contract, then add the residual CNN. Test the blank and repeat case `[a, a, blank, a] → [a, a]`, an impossible repeated target, and a hand-scored sequence pair with insertions and deletions. Verify finite gradients, model reload, and the CNN's padded-batch parity. Lectures 8 and 11–14 cover the logits, training loop, convolution, and residual connections used here.
5. **Wire up training and WAV inference.** Add `python -m evenki.train` with a manifest version, explicit training clip list, seed, model, epoch count, and fresh run directory. Start with AdamW, learning rate `0.0003`, weight decay `0.01`, and batch size eight. Make the best checkpoint the one with the lowest development PER, choosing the earliest on ties. Save per-epoch training and development loss, development PER, selected clip IDs, exact settings, version and input fingerprints, runtime, and the checkpoint. Add `python -m evenki.transcribe` with WAV and checkpoint arguments. Exercise it with only those inputs available.
6. **Run and review a bounded pilot.** First fit a tiny verified set of real training excerpts and check that the loss decreases and the model learns to decode at least one training sequence. Then run both models for two epochs on the same 36 eligible training clips drawn from sorted IDs with pilot seed `398`. Score the same frozen development references, time the run, and repeat the scorer from saved predictions. Review one common phone error and one case involving a length mark or uncommon phone. A failed check gets a diagnosis and a rerun in a fresh directory.
7. **Close Stage 1.** Record exact commands, run locations, results, and limitations in a short experiment log and usage README. Have a fresh reviewer check the code and evidence. Stage 1 is complete when the manifest rebuild, scorer fixtures, real pilot, checkpoint reload, and WAV-only command all pass. The 30% threshold is assessed during Stage 2 qualification.

### Stage 1 data handoff

Step 2 produced the frozen [ctc_v1 manifest](data/ctc_v1/manifest.json) with SHA-256 `b7b5d43a8ba1fe40e8d0c1134329d888c20106720b7e7bfba9d7c9b54207617d`. Two builds with Python 3.12.14 produced six byte-identical files. The [coverage audit](data/ctc_v1/audit.json) records 2,694 training excerpts (45.743 minutes, 32,962 phone tokens) across 14 speakers and 497 development excerpts (7.479 minutes, 5,560 tokens) across four speakers. The 78 eligible training clips with empty references still cost five seconds when selected. The development benchmark includes valid excerpts from quiet clips.

From the project root in the course environment, run `python -m unittest discover -s tests -v` for the preparation and audio tests. To reproduce the frozen version, run `python -m evenki.prepare --output data/ctc_v1_rebuild` with a fresh destination and compare the printed digest above. Codex implemented and checked the manifest builder using the agreed excerpt rules.

**Step 3 audio frontend.** The [audio module](evenki/audio.py) loads a PCM recording once, cuts it at the manifest's 16 kHz sample bounds, and computes a frame-by-band log-Mel tensor for each excerpt. All 2,694 training and 497 development excerpts produced finite features with the expected frame count. The first two full clips of each recording listed below matched all archived feature values. The 4,160-sample word `even1259_w000002` yielded 24 frames and 40 bands. The [audio tests](tests/test_audio.py) include this word, the five-second reference, and hand-calculated PCM and framing cases.

**CPU timing check.** Using Python 3.12.14, PyTorch and TorchAudio 2.11.0+cpu, and two Torch threads, run one warm-up and three timed passes per recording. Each pass loads and resamples the whole WAV, then slices and computes log-Mels for all its frozen training excerpts. The table gives median elapsed milliseconds from the local check.

| Recording | Excerpts | Load and resample (ms) | Features for all excerpts (ms) |
| --- | ---: | ---: | ---: |
| Saygotin_LO2 | 67 | 50.0 | 16.0 |
| Saygotin_LR | 82 | 276.2 | 20.8 |
| Turskaya_Minna_Dmitriyevna_LR1 | 39 | 19.3 | 10.2 |

**Step 3 data loading and batching.** The [data module](evenki/data.py) checks public clip speakers against the frozen split. `ExcerptManifest.training_excerpts(clip_ids)` reads only the selected byte ranges from the training references and preserves the supplied clip order. An eligible clip with an empty range still costs five seconds. `development_excerpts()` retains all 497 frozen references, including nine from quiet clips.

`fit_normalization(audio_dir)` computes the population mean and standard deviation per band over the full five-second audio of all 1,327 eligible training clips. This includes clips without references and gives every acquisition budget the same scale. The fit uses 660,846 frames and the archive's `1e-5` standard-deviation floor. All 40 means and scales matched an independent calculation using archived features byte for byte. A fixture verified that changing development audio and references leaves the fitted statistics identical.

`load_examples(excerpts, audio_dir, normalization)` reuses each resampled WAV within the requested set and keeps its normalized features in memory for training epochs. Pass those examples to a PyTorch `DataLoader` with `collate_fn=collate_examples`. The batch carries zero-padded features in `[B, T, 40]` order, the original frame lengths, concatenated phone IDs, target lengths, and the source excerpts. Defer a persistent feature cache until the pilot measures end-to-end cost.

Codex implemented and verified Step 3 with `python -B -m unittest discover -s tests -v` in the course environment. A real-data smoke check materialized all 2,694 training excerpts and all 497 development excerpts with finite normalized features. The planned seed-398 draw of 36 training clips returned 75 excerpts, 904 phone tokens, and three empty clips. In a real mixed batch, the 13-frame excerpt's features matched its singleton batch exactly and its remaining positions were zero-padded.

### Stage 1 model and scoring handoff

**Step 4 models.** The [model module](evenki/model.py) provides `LinearCTC` and `TemporalCNN`. Both accept padded features and their frame lengths and return `[B, T, 42]` logits. The CNN has 1,243,434 trainable parameters and a 33-frame receptive field. It masks padded activations before each convolution so the excerpt boundary has the same effect in a singleton and a mixed-length batch. `model_checkpoint` captures the architecture, blank ID, ordered symbols, and a snapshot of the weights. `model_from_checkpoint` checks these against the current model and vocabulary before restoring the weights.

**Loss and scoring.** `ctc_loss` reports the indices of targets that need more than the available frames. For the remaining rows it divides each negative log-likelihood by the target length, floored at one, then averages. When aggregating batch losses, weight by the number of feasible rows. The [sequence module](evenki/sequence.py) decodes the valid prefix of each example, collapses adjacent repeated classes, and removes blanks. `score_predictions` returns JSON-ready pooled and per-speaker PER and per-excerpt reference and predicted tokens with edit counts. In a minimum-distance tie, it chooses match, substitution, deletion, then insertion at the earliest unresolved position. Keep all development predictions for scoring even when a row is excluded from development loss.

Codex implemented and verified Step 4. All 35 tests passed in the course environment with `python -B -m unittest discover -s tests -v`. On real normalized excerpts, both models produced finite gradients and identical logits after checkpoint reload. The CNN's valid logits agreed within float32 tolerance for singleton and mixed-length batches. Every frozen training and development reference satisfied the CTC frame-length requirement. A scoring check with empty predictions yielded exactly 5,560 deletions across the 497 development references.

### Stage 1 command handoff

**Step 5.** From the project root in the course Python environment, supply a UTF-8 file with one eligible training clip ID per line and choose a fresh run directory. The commands below use the linear baseline. Use `--model cnn` for the residual CNN.

```powershell
python -B -m evenki.train --manifest data/ctc_v1 --train-clips clips.txt --seed 398 --model linear --epochs 1 --run-dir runs/linear_smoke
python -B -m evenki.transcribe --wav excerpt.wav --checkpoint runs/linear_smoke/best.pt
```

The [trainer](evenki/train.py) uses CPU AdamW with a learning rate of 0.0003, weight decay of 0.01, and batches of eight. The default is two Torch threads. The run saves `config.json` with settings, software versions, selection order, and input fingerprints, including checksums for the WAVs used. `history.json` records loss, feasible and excluded counts, development PER, and runtime by epoch. `best.pt` and `development.json` come from the earliest epoch with the lowest development PER. `summary.json` records the selected epoch and total runtime and is written after those files.

The [transcription command](evenki/transcribe.py) takes only a PCM WAV excerpt and `best.pt`. The checkpoint contains the compatible frontend settings, training scale, architecture, ordered vocabulary, and weights. Standard output is a JSON array of X-SAMPA tokens. The [command tests](tests/test_commands.py) cover PER ties, excluded CTC targets, run directory reuse, and WAV-only inference.

Codex implemented and verified Step 5. All 39 tests passed in the course environment. Bounded checks trained each head for one epoch on `doreco_even1259_2006_Ozero_Bolshoe_Sovetskoe_Saygotin_LO2@0` with seed 398. Each run scored all 497 development excerpts and 5,560 reference phones, verified the hashes of the 28 WAVs it used, and produced a checkpoint that transcribed a native-rate WAV in isolation.

### Stage 1 learning pilot

**Step 6 tiny check.** Fit the CNN on both excerpts from `doreco_even1259_2006_Ozero_Bolshoe_Sovetskoe_Saygotin_LO2@0` as one batch using the fitted training-pool scale, seed 398, two CPU Torch threads, and the Step 5 AdamW settings. Decode both excerpts at initialization and after each update. Stop at the first lower loss with a newly exact decode, with a cap of 120 updates. At update 58, mean CTC loss had fallen from 24.23792 to 1.42590 and `even1259_w000002` decoded exactly as `["a", "m", "i:"]`. The 21-phone excerpt still decoded as empty. The check took 8.58 seconds. [Tiny check results](runs/stage1_step6/tiny_cnn/summary.json)

**Matched pilot.** Draw 36 clips without replacement with `random.Random(398).sample(sorted(eligible_ids), 36)` from the public eligible training catalog. Preserve draw order in the selection file and use seed 398 for initialization and shuffling with each architecture. The selection costs 180 seconds, including three clips with no reference excerpts, and provides 75 labeled excerpts with 904 phones. Run both commands from the project root in the course environment. Use fresh destinations when reproducing the runs. [Saved clip IDs](runs/stage1_step6/pilot_clips.txt)

```powershell
python -B -m evenki.train --manifest data/ctc_v1 --train-clips runs/stage1_step6/pilot_clips.txt --seed 398 --model linear --epochs 2 --run-dir runs/stage1_step6/linear
python -B -m evenki.train --manifest data/ctc_v1 --train-clips runs/stage1_step6/pilot_clips.txt --seed 398 --model cnn --epochs 2 --run-dir runs/stage1_step6/cnn
```

| Model | Epoch | Training CTC loss | Development CTC loss | Development PER |
| --- | ---: | ---: | ---: | ---: |
| Linear | 1 | 28.30946 | 25.25186 | 270.05% |
| Linear | 2 | 27.76844 | 25.10906 | **266.80%** |
| CNN | 1 | 13.77213 | 5.66694 | **100.00%** |
| CNN | 2 | 5.35174 | 5.49362 | 100.00% |

Total runtimes including data setup were 10.33 seconds for the linear model and 15.98 seconds for the CNN. The linear model's saved epoch 2 predictions produced 4,471 substitutions, 8 deletions, and 10,355 insertions across 5,560 reference phones. The insertions drove PER above 100%. The saved CNN checkpoint came from epoch 1 under the earliest-tie rule. Its blank class won at all 43,898 valid development frames, so greedy decoding returned an empty prediction for every excerpt and all 5,560 phones counted as deletions. [Linear run](runs/stage1_step6/linear/summary.json) · [CNN run](runs/stage1_step6/cnn/summary.json)

Re-scoring the saved predictions against all 497 frozen development excerpts reproduced each pooled, per-speaker, and per-excerpt report exactly. An independent edit-distance calculation agreed on every excerpt's total. In linear epoch 2, `even1259_w013644` aligned the most frequent development phone `@` to `n_j` in `[m, u, n, @] → [n_j, n, n_j]`. In `even1259_w008004`, the alignment substituted long `a:` with short `a` after a matched `n`, alongside other edits. These two-epoch runs serve as a pipeline check. Stage 2 evaluates recognition quality. [Linear predictions](runs/stage1_step6/linear/development.json) · [CNN predictions](runs/stage1_step6/cnn/development.json)

### Stage 1 closure

Stage 1 is complete. A fresh build reproduced all six manifest files byte for byte, all 39 tests passed, and a fresh reviewer independently confirmed the pilot scores and both checkpoint reloads. The saved checkpoints also passed the isolated WAV-only command. Stage 2 is the full-pool recognizer qualification. [Usage README](README.md) · [Experiment log and review](EXPERIMENT_LOG.md) · [Saved pilot runs](runs/stage1_step6)

### Stage 2 diagnostic handoff

The active trainer and WAV command support frozen XLS-R layer 18 with a trainable 40-channel projection into the CTC CNN. The frontend aligns variable-length 20 ms embeddings to the common 10 ms grid with linear interpolation. The matched full-pool diagnostic ran both CNNs for 18 epochs with seed 398. The best log-Mel checkpoint reached 56.51% development PER. The best XLS-R checkpoint reached 29.77% at epoch 9, with per-speaker PER between 24.94% and 31.99%. The comparison supplies learning curves, per-phone counts, and paired predictions for every development excerpt. [Run protocol and results](EXPERIMENT_LOG.md#matched-18-epoch-full-pool-diagnostics) · [Comparison figures and tables](runs/stage2_full_pool_e18_comparison)

The single-seed diagnostic motivated the subsequent [three-seed comparison and pilot](STAGE2.md). It is excluded from both decisions and from the [Stage 4 evaluation](STAGE4.md).

## ChatGPT and Codex workflow

Use this workspace plan and `AGENTS.md` as the handoff between chats. Record accepted changes, the reason, and the supporting source or run in the workspace. A compact handoff is easier to verify than a long conversation transcript. [Codex project instructions](https://learn.chatgpt.com/docs/agent-configuration/agents-md) · [OpenAI guidance on durable plans](https://developers.openai.com/cookbook/articles/codex_exec_plans)

| Chat | When to use it | What to pass forward |
| --- | --- | --- |
| **ChatGPT — Evenki research** | Keep one research chat, optionally inside an Evenki ChatGPT Project. Use Deep research from ChatGPT's tools menu or `/Deepresearch` when available for a bounded question, such as how authors score phones on field recordings with incomplete references. Use Search to check a specific paper or claim. [ChatGPT Projects](https://help.openai.com/en/articles/10169521-projects-in-chatgpt) · [Deep research](https://help.openai.com/en/articles/10500283-deep-research-in-chatgpt) | A short note with the claim, paper link and section, dataset and split, prediction target, metric, and what applies to Evenki. Verify each decision-changing claim in the original source. |
| **ChatGPT — Math practice** | Use a separate chat when you want to work through CTC, edit distance, or the CNN receptive field. Give it the relevant lecture excerpt and a tiny example. Solve first and have ChatGPT critique the reasoning. Use Data Analysis on a toy table or a small exported development log for an independent calculation. [Data Analysis](https://help.openai.com/en/articles/8437071-data-analysis-with-chatgpt) | One hand-worked example that Codex can turn into a fixture, or a precise question about an observed development result. |
| **Codex — Stage 1 data** | Start a local chat in this workspace for steps 1–3. Use Plan mode to settle the excerpt contract against the archive, then switch to implementation for the agreed steps. Have Codex run local Python, audit the manifest, and report actual outputs. [Codex local mode](https://learn.chatgpt.com/docs/environments/modes) | Manifest directory and digest, exclusions and counts, audio and split checks, verification commands, and any open question. |
| **Codex — Stage 1 model** | Start a new local chat once the manifest contract is verified. Give it the data handoff and steps 4–7. Keep debugging and retries for the pilot in this chat so the history stays useful. | Checkpoint and run directories, exact commands, test output, and a short account of any deviations and their consequences. |
| **Codex — Stage 1 review** | Start a fresh local chat for a read-only review. Ask it to trace speaker isolation, label access, CTC lengths and padding, PER denominators, and reloadable inference. This folder currently has no Git metadata. If it becomes a Git repo, use `/review` for the scoped diff. [Codex review](https://learn.chatgpt.com/docs/code-review?surface=app) | Findings tied to a file or runnable check. Bring confirmed fixes back to the chat that owns the relevant implementation. |

**Handoff format.** Give the next chat the milestone and plan section, accepted decisions, input and output paths, commands with observed results, and the single next task. When moving to ChatGPT for interpretation, use the relevant method excerpt, reproducible aggregate results, or a small example. Bring verified findings back to Codex as a decision or test case. The student owns methodological decisions and interpretation.

**First Codex prompt.** “Read `AGENTS.md`, `PROJECT_PLAN.md`, and the archive's source audit and join code. In Plan mode, trace the proposed word-to-phone excerpt rules against train and development data. Show three examples that exercise clip edges, gaps or labels, and multi-character phones. Report expected exclusions, the manifest contract, and how to verify a deterministic rebuild. Keep this chat focused on Stage 1 data.”
