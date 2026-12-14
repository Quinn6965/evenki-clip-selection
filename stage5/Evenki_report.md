# Choosing clips for Evenki transcription

Quinn Weisenfeld   /   Individual project   /   Math 300   /   December 2026

A linguist can afford to transcribe ten minutes of field recordings. Would a model pick clips that teach it more uncommon sounds than a simple rule that gives each speaker a turn?

This study replayed that choice using existing Evenki annotations. All five policies began with the same three minutes for each draw. The hybrid then favored clips with underrepresented acoustic patterns and uncertain predictions. The main control drew clips at random from the least represented speakers.

### The expected advantage did not appear

The hypothesis was that the hybrid would raise ten-minute recall averaged equally over nine uncommon phones. A zero or negative mean difference would count against it. Across three paired draws, hybrid recovered **15.28%** on average and speaker-balanced random recovered **19.11%**. The gap was **−3.83 percentage points**, with a sample standard deviation of 8.24 points.

![Uncommon-phone recall differences by paired seed and their mean](figures/paired_recall.png)

**Figure 1.** Each point compares the two policies on the same five test speakers after a shared starter. Positive values favor hybrid. The diamond is the arithmetic mean of the three differences.

### Why the results are exploratory

The full-pool recognizer needed a mean phone error rate of 30% or less on held-out speakers. It reached **33.82%**. Under the rule fixed before evaluation, the entire policy comparison is therefore exploratory. The result still answers what happened in these runs. It gives weak evidence about which policy would win on new speakers.

### A practical starting point

When broad speaker coverage matters, speaker-balanced random selection is easy to use and needs no recognizer. The first 36 clips of the example draw include all 14 available training speakers. The accompanying timestamped list gives 15 complete orders, each covering 20 minutes of purchased audio.

## What the recognizer heard

A phone is an individual speech sound. A recording contains a sequence of them. Recovering that sequence requires decisions about how many sounds were spoken as well as which sounds they were.

### One corpus, three disjoint speaker groups

The Evenki DoReCo 2.0 release [1] supplies recordings, speaker metadata and timed annotations. Each of the 23 speakers and all their recordings belonged to one split. This follows the grouping principle from Lecture 6. Two clips from one speaker could otherwise make recognition seem easier on a supposedly new voice.

| Split | Speakers | Recordings | Excerpts | Phones | Labeled min |
| --- | ---: | ---: | ---: | ---: | ---: | 
| Training pool | 14 | 21 | 2,694 | 32,962 | 45.74 |
| Development | 4 | 7 | 497 | 5,560 | 7.48 |
| Test | 5 | 8 | 824 | 8,836 | 11.52 |

**Table 1.** Each phone is one X-SAMPA token. Minutes refer to retained excerpt durations. Development labels were shared outside the acquisition budget.

The 1,327 eligible five-second training clips cost 110.58 minutes in total. Selection required at least 10% of their analysis windows to reach −45 dBFS. This amplitude rule can admit rumble. The test and development sets retained labeled excerpts from quiet clips, including 20 such test excerpts.

The preparation kept complete, nonoverlapping words with continuous phone labels inside clip boundaries. Pauses, annotation tags and rejected words broke a run. Neighboring words could share an excerpt within one utterance if the gap was at most 250 ms. In the test set 489 of 824 excerpts contain just one word.

### From labeled intervals to phone sequences

The proposal classified a phone inside each known interval. The restart used connectionist temporal classification (CTC) [2]. At inference the model received an audio excerpt bounded using the annotations. It had to predict the entire sequence without individual phone boundaries. This still leaves the problem of locating speech in a continuous recording open.

A softmax maps each frame to probabilities over 41 phones and a blank that emits no sound label. For a path of frame labels π, the CTC map B merges adjacent repeats and removes blanks, in that order. For example, the path [a, a, blank, a] produces [a, a]. Training sums the probabilities of all paths that yield the target y.

> P(y | x) = Σ  ∏  pₜ(πₜ | x)      over paths π with B(π) = y and frames t

This product assumes frame choices are independent given the audio. The encoder can still use information from surrounding frames. Training minimizes the negative log of this probability divided by target length, averaged over excerpts. For decoding, the model takes the highest-probability label at each frame and applies B. This fast approximation can miss the most probable complete sequence.

## Which five seconds come next?

Every purchase costs five seconds, including a clip that yields no usable label. The selector can use only training-pool audio, public metadata and its preceding model. It fixes the entire batch before revealing that batch’s labels.

### Pair the starting conditions

Seeds 403, 404 and 405 each supplied a different speaker-balanced starter. All five policies shared its 36 clips and its recognizer. Uniform random then drew without replacement. Balanced random chose among speakers with the fewest purchases and drew one remaining clip from that speaker.

| Total minutes | Total clips | New clips | Model for uncertainty scoring |
| --- | ---: | ---: | ---: | 
| 3 | 36 | 36 | Shared draw, no scoring |
| 5 | 60 | 24 | Shared 3-minute model |
| 10 | 120 | 60 | Own 5-minute model |
| 20 | 240 | 120 | Own 10-minute model |

**Table 2.** Each seed required 1 + 5 × 3 = 16 fits. At each budget the model was refit from its original initialization with a fresh optimizer. Earlier models supplied ranking scores only.

### Diversity rewards a new acoustic pattern

For ranking, standardize each log-Mel band within its recording. Fit 32 k-means centers to 12,000 sampled active training frames, using seed 300. Let f(i,c) be the fraction of clip i's active frames assigned to cluster c. Their sum is one, so a longer active segment does not automatically contribute more coverage. Let N(c) sum these fractions over clips already selected.

> D(i) = Σ  [√(1 + N(c) + f(i,c)) − √(1 + N(c))]        over 32 clusters c

The derivative of √(1 + x) is 1 / (2√(1 + x)). As coverage x grows, the same increment earns less. A full unit raises coverage value by 0.414 at x = 0 and just 0.162 at x = 8. Update N after every pick. This use of diminishing returns draws on subset selection [4]. The clusters have no guaranteed phone identity.

### Uncertainty and the hybrid rule

At active frame t, let m(t) be the total nonblank probability and q(t,k) the softmax over phone logits alone. The entropy H measures how spread out that conditional distribution is. Natural logs give units of nats.

> H(t) = −Σ q(t,k) ln q(t,k)             U(i) = mean of m(t) H(t) over active frames

Nonblank weighting suppresses confident blanks without discarding frames. Uncertainty stays fixed for a round. The pure policies maximize their own scores. The hybrid maximizes the mean of the two percentiles among remaining clips. Each percentile is (rank − 1) / (n − 1) among n candidates with average ranks for ties and zero for a constant component. Ties in the final score go to the first clip ID alphabetically. At pick 37 for seed 403, the clip from Yeryomina_Lyubov_LR at 580 to 585 seconds scored (0.9899 + 0.9922) / 2 = 0.9911 after rounding.

## How well did the recognizer transfer?

Three recognizers learned from identical training excerpts. The best development model used a frozen multilingual encoder, but its error increased on the reserved speakers.

### A linear baseline and two temporal CNNs

A linear classifier mapped 40 log-Mel bands to 42 logits every 10 ms on 16 kHz audio. Band scaling used only training audio. The CNN used 256 channels, a width-five input convolution, then three residual blocks with two width-three convolutions each. Dilations 1, 2 and 4 give a receptive field of 5 + 4 × (1 + 2 + 4) = 33 frames. Unit stride and padding preserve the time grid. Each residual block adds a learned correction to its input, as in Lectures 13 and 14.

The third model projected 1,024 features from layer 18 of frozen XLS-R 300M [3] to 40 channels and interpolated them onto the same grid. The projection adds 1,024 × 40 + 40 = 41,000 trainable parameters to the 1,243,434-parameter CNN. The encoder can use context beyond the CNN's 33 frames. The comparison changes the input representation and trainable parameter count together.

| Full-pool model | Dev PER (%) | Test PER (%) | Test recall (%) |
| --- | ---: | ---: | ---: | 
| Linear log-Mel | 94.65 ± 1.90 | 92.52 ± 0.94 | 3.65 ± 1.13 |
| Log-Mel CNN | 55.67 ± 0.58 | 59.48 ± 0.57 | 16.72 ± 2.13 |
| XLS-R CNN | 29.42 ± 0.30 | 33.82 ± 0.22 | 38.11 ± 3.91 |

**Table 3.** Means ± sample SD over seeds 399, 400 and 401. Phone error rate (PER) divides the total substitutions, deletions and insertions by reference phones. Recall is the uncommon-phone macro average.

### Choosing an epoch on development data

![Training and development losses and development PER for the first full-pool XLS-R fit](figures/training_example.png)

**Figure 2.** Full-pool XLS-R, seed 399. The first minimum development PER occurred at epoch 7. From there to epoch 18, training loss fell from 0.69 to 0.15 while development loss rose from 1.07 to 1.95. The 19-page appendix shows all 57 fits.

XLS-R beat the linear baseline in three of three held-out pairs, above the two required. Its highest mean speaker PER was 45.07%, below 50%. The third condition failed. Across the three runs, 5,982 substitutions, 2,562 deletions and 421 insertions give 8,965 / (3 × 8,836) = 33.82% PER, above the 30% limit. The denominator repeats the same references across seeds.

## What changed with the budget?

Mean error fell and mean uncommon-phone recall rose at every larger budget for every policy. The separation between policies was small compared with the change from three to twenty minutes.

![Held-out phone error and uncommon recall across the four purchased durations](figures/policy_curves.png)

**Figure 3.** Lines connect arithmetic means. Gray dots show the three seed values on the same five held-out speakers. Lower error and higher recall are better. Every column starts with the same three starter fits.

| Policy | 3 min | 5 min | 10 min | 20 min |
| --- | ---: | ---: | ---: | ---: | 
| Balanced | 87.02 / 0.00 | 60.52 / 3.91 | 47.40 / 19.11 | 40.98 / 25.75 |
| Random | 87.02 / 0.00 | 55.67 / 5.34 | 45.41 / 23.90 | 41.06 / 25.70 |
| Diversity | 87.02 / 0.00 | 58.18 / 5.87 | 46.24 / 17.72 | 41.49 / 27.71 |
| Uncertainty | 87.02 / 0.00 | 64.97 / 2.23 | 49.15 / 15.45 | 41.61 / 22.39 |
| Hybrid | 87.02 / 0.00 | 64.16 / 3.01 | 48.26 / 15.28 | 41.11 / 27.21 |

**Table 4.** Each entry gives mean PER / mean uncommon-phone recall in percent. Highlighted rows form the planned ten-minute comparison. The notebook gives sample SDs for every cell.

### Why the two outcomes matter

At three minutes the model could match some common phones but recovered none of the nine uncommon classes. By twenty minutes mean PER ranged from 40.98% to 41.61%, while uncommon recall ranged from 22.39% to 27.71%. Similar overall error can conceal a larger difference in which sounds the models recover.

Uniform random had the lowest mean PER and highest mean recall at ten minutes. At twenty minutes balanced had the lowest mean PER and diversity had the highest mean recall. Hybrid also edged ahead of balanced in recall at twenty minutes. None of these descriptive rankings answers the original ten-minute question on its own.

## What does the paired gap tell us?

The three seeds varied both the training randomness and the starting clips. Each comparison kept those choices matched within its pair. Treating the 8,836 test tokens as independent trials would ignore repeated speakers and recordings.

### One difference per seed

| Seed | Balanced UR | Hybrid UR | Hybrid minus balanced (pp) |
| --- | ---: | ---: | ---: | 
| 403 | 13.29% | 18.97% | +5.69 |
| 404 | 19.78% | 11.25% | −8.53 |
| 405 | 24.27% | 15.61% | −8.66 |
| Mean | 19.11% | 15.28% | −3.83 |

**Table 5.** UR denotes uncommon-phone macro recall. The calculations use unrounded recalls, so displayed values may differ by 0.01 percentage point when subtracted.

As in Lecture 3, sum the squared distances of the gaps from their mean, divide by 3 − 1 and take the square root. This gives a sample SD of 8.24 percentage points. It describes variation across seeds evaluated on the same test data. It cannot measure uncertainty across languages or new speaker populations.

### Five ways to leave out one speaker

| Speaker omitted | DAK | GPB | TAB | VIU | VPU |
| --- | ---: | ---: | ---: | ---: | ---: | 
| Phones removed | 795 | 661 | 2,246 | 3,087 | 2,047 |
| Gap left (pp) | −4.02 | −3.50 | −4.84 | +0.77 | −3.72 |

Each omission pools the four remaining speakers' counts before calculating recall. All nine phones still have support. Omitting VIU, who contributes 3,087 reference phones, reverses the sign. This is a sensitivity check using saved predictions. The original comparison retains all five speakers.

### Equal purchases produced different training sets

| Mean per ten-minute fit | Balanced | Hybrid |
| --- | ---: | ---: | 
| Usable excerpt seconds | 228.0 | 209.2 |
| Uncommon phone tokens | 143.0 | 156.3 |
| Distinct uncommon phone and speaker pairs | 67 | 60 |
| Optimizer updates in 18 epochs | 546 | 486 |

Across three draws, 29 of 360 balanced purchases and 55 of 360 hybrid purchases yielded no usable excerpt. Hybrid acquired more uncommon tokens from fewer combinations of speaker and sound. Each speaker counts once per sound they produced. Usable speech, speaker coverage and update counts varied together, so their effects cannot be separated.

## Which sounds drove the difference?

Only 371 of the 8,836 test phones belonged to the nine uncommon classes. Giving each class equal weight makes a rare sound visible. It also makes a few matches particularly influential.

### Defining the outcome before looking at test results

Of the development classes, 34 appeared at least five times across at least two speakers. Taking the bottom quarter, rounding up and retaining cutoff ties gave nine classes. For each supported phone k, divide the number of exact matches M(k) in a minimum-edit alignment by its reference count N(k). All nine had support on the pooled test set.

> UR = (1 / 9) × Σ M(k) / N(k)              PER = (substitutions + deletions + insertions) / N

The alignment gives priority to matches, substitutions, deletions and insertions in that order at the first tied position. An insertion or incorrect substitution can create a false positive (FP). Recall rewards correctly recovered tokens and ignores extra predictions of that class.

| Phone | Refs | Speakers | Balanced hits / FP | Hybrid hits / FP |
| --- | ---: | ---: | ---: | ---: | 
| f | 38 | 3 | 9 / 4 | 2 / 1 |
| e | 15 | 4 | 0 / 2 | 0 / 11 |
| s_j | 48 | 4 | 36 / 97 | 27 / 52 |
| @: | 44 | 4 | 0 / 3 | 3 / 22 |
| e: | 9 | 2 | 2 / 11 | 0 / 0 |
| s | 74 | 5 | 99 / 87 | 115 / 56 |
| G | 36 | 5 | 12 / 34 | 10 / 32 |
| n_j | 30 | 5 | 31 / 70 | 7 / 25 |
| p | 77 | 5 | 96 / 53 | 106 / 36 |

**Table 6.** References and speakers count the test set once. Hits and false positives sum the three ten-minute evaluations per policy on those same tokens. The symbols follow the corpus X-SAMPA notation.

### One phone contributed −2.96 points

There were 30 references for **n_j** across five speakers. Over three evaluations, balanced recovered 31 of 90 possible matches and hybrid recovered 7. Their contribution to the gap was 100 × (7 − 31) / (90 × 9) = −2.96 points. Hybrid also made fewer false positives. During training, balanced saw this phone from 10.7 speakers on average and hybrid from 7.0. That observation suggests a possible explanation to test on fresh data.

### The long vowel illustrates an error trade-off

Across the three evaluations of 107 long **a:** tokens, balanced substituted short **a** 95 times and hybrid did so 78 times. Across all phones hybrid made 834 more deletions (5,712 versus 4,878). A deleted long vowel cannot appear as a short-vowel substitution, so the smaller count alone does not show better recognition of vowel length.

## What this study can support

Balanced sampling gives each speaker an early turn with little computation. The more complex hybrid found more uncommon tokens on average at ten minutes, but this did not translate into higher recall.

### What changed during development

**Early failures.** In the two-epoch pilot, the CNN returned empty sequences and the linear model inserted enough phones to exceed 100% PER. The longer development comparison justified testing transfer features. A 128-channel projection improved one diagnostic seed by just 0.31 points, with mixed speaker results. The simpler 40-channel projection passed development qualification. In a separate balanced pilot, PER fell from 88.42% at three minutes to 42.81% at ten.

**Selection checks.** Per-recording scaling reduced speaker purity in acoustic clusters from 43.33% to 24.04%. Using fractions instead of counts reduced the rank correlation with active duration from 0.984 to 0.294. The early uncertainty scores varied but tracked nonblank probability and sometimes ranked rumble highly. Keeping the blank weighting avoided a new threshold based on one noisy example.

**Scope.** The archived study had already scored these speakers using supplied phone boundaries. The restart held them out of development, but the project has prior exposure to them. The study measures selected duration on one annotated corpus. It cannot estimate annotation labor or guarantee success in another community. Future work could vary speaker coverage while controlling token and update counts.

### How to reproduce the evidence

The 57 main fits used CPU AdamW at 0.0003 with weight decay 0.01, batches of eight, 18 epochs and two Torch threads. The nine qualification fits took 2.92 hours in total. The 48-fit replay took 4.50 hours including ranking. The single held-out pass took 318 seconds after development checks. Evenki.ipynb recomputes the scores and plots all 57 training histories. It also exports the ranked list. The README records the Python, PyTorch, TorchAudio, SciPy, NumPy, pandas and Matplotlib versions.

### Individual contribution and assistance

Quinn Weisenfeld chose the five-policy comparison and the primary ten-minute question, requested checks of speaker concentration and noise, and ran the 48 fits in PowerShell. Gemini Deep Research supplied an external selection proposal. Codex helped check it, implement and test the pipeline, score saved models and prepare the analysis, figures, report, guide and presentation. The experiment log records the decisions and run evidence.

### Data and methods

**[1] Kazakevich & Klyachko (2024).** Evenki DoReCo dataset, version 2.0. CC BY. DOI 10.34847/nkl.5e0d27cu. Excerpts and derived results use these annotations. [Source](https://doreco.huma-num.fr/languages/even1259)

**[2] Graves et al. (2006).** Connectionist Temporal Classification. ICML. [Source](https://www.cs.toronto.edu/~graves/icml_2006.pdf)

**[3] Babu et al. (2021).** XLS-R. Self-supervised cross-lingual speech representation learning at scale. [Source](https://arxiv.org/abs/2111.09296)

**[4] Lin & Bilmes (2009).** How to select a good training-data subset for transcription. ASRU. [Source](https://people.ece.uw.edu/bilmes/p/mypubs/lin2009-submod-active-seq.pdf)
