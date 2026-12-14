# Can the Evenki recognizer support a clip-selection experiment?

**Both development checks passed.** The frozen XLS-R recognizer reached 29.42% mean phone error rate (PER) across three fresh full-pool fits. In a separate speaker-balanced pilot, PER fell from 88.42% at three minutes to 42.81% at ten minutes. At ten minutes the model recovered at least one uncommon phone on each of four development speakers.

The [Stage 2 protocol](PROJECT_PLAN.md#stage-2-qualification-protocol-frozen-december-12-2026) first changes the recognizer and then the amount of selected audio. Neither comparison estimates the effect of a clip-selection strategy. The [Stage 3 replay](PROJECT_PLAN.md#stage-3-replay-design-for-review) addresses that question separately. No test data contributed to these scores.

## Full-pool evidence

The 40-channel XLS-R model cleared the 30% mean PER threshold. It beat the linear baseline three times, and its highest mean PER for an individual speaker was 32.52%, below the 50% limit. The log-Mel CNN also beat the linear model three times, but its pooled mean and all four speaker means exceeded the respective limits.

Each cell below shows a percentage. The final column gives the arithmetic mean and sample standard deviation in percentage points. The nine fits used the same 1,327 training clips and 497 development excerpts. [Qualification decisions](../runs/stage2_qualification/full_report/qualification.json) · [Per-run evidence](../runs/stage2_qualification/full_report/development_scores.json) · [Reproduction commands](../README.md#reproduce-stage-2-qualification)

| Development metric and model | Seed 399 | Seed 400 | Seed 401 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| PER, linear log-Mel | 95.85 | 95.65 | 92.46 | 94.65 ± 1.90 |
| PER, log-Mel CNN | 55.97 | 55.00 | 56.04 | 55.67 ± 0.58 |
| PER, XLS-R CNN | 29.73 | 29.14 | 29.39 | 29.42 ± 0.30 |
| Uncommon recall, linear log-Mel | 5.23 | 6.21 | 4.25 | 5.23 ± 0.98 |
| Uncommon recall, log-Mel CNN | 17.09 | 22.55 | 22.72 | 20.79 ± 3.20 |
| Uncommon recall, XLS-R CNN | 36.71 | 44.34 | 40.21 | 40.42 ± 3.82 |

Relative to the log-Mel CNN, XLS-R reduced PER by 26.24, 25.86 and 26.65 percentage points (mean 26.25, SD 0.40) and increased uncommon recall by 19.62, 21.79 and 17.49 points (mean 19.63, SD 2.15). These comparisons concern features and models trained on the complete pool. They do not establish a benefit from ranking clips.

![Training and development losses above development PER for all three XLS-R seeds](../runs/stage2_qualification/full_report/xlsr.png)

All three [XLS-R fits](../runs/stage2_qualification/full_report/xlsr.png) showed rising development loss late in training. The development loss minima occurred at epochs 7, 5 and 8. PER selected epochs 7, 14 and 12. Log loss responds to the probability assigned to the reference, while a change in probabilities can leave a greedy prediction unchanged. The same distinction is visible in the [linear baseline](../runs/stage2_qualification/full_report/linear.png) and [log-Mel CNN](../runs/stage2_qualification/full_report/cnn.png) curves.

### How much does each speaker matter?

The table averages XLS-R results over seeds. Each omission uses the same checkpoints and all nine uncommon classes remain represented. The original full-set comparison is the decision rule.

| Speaker | Reference phones | Uncommon tokens | Speaker PER | PER without speaker | Macro recall without speaker |
| --- | ---: | ---: | ---: | ---: | ---: |
| DMK | 942 | 46 | 30.54% | 29.19% | 39.27% |
| GKL | 941 | 33 | 32.52% | 28.79% | 37.82% |
| IIT | 3,232 | 143 | 29.02% | 29.97% | 47.29% |
| MDK | 445 | 19 | 23.37% | 29.94% | 40.67% |

Omitting IIT raises mean recall from 40.42% to 47.29%. It also leaves just two examples of `e` and two of `f`. Per-class recall is sensitive to a few matches, even when pooled PER changes little. With four development speakers and development-based checkpoint selection, the results leave substantial uncertainty about new speakers.

### Which sounds remain difficult?

XLS-R matched none of the nine `e` references in any seed, despite predicting `e` 1, 1 and 8 times. It matched only 0, 2 and 0 of 22 `@:` references. Conversely, it matched 30, 33 and 36 of 42 `n_j` references. The macro average hides this range. The [per-phone results](../runs/stage2_qualification/full_report/development_scores.json) also include false positives.

The exploratory long-vowel finding did **not** repeat consistently. Out of 95 long `a:` tokens, XLS-R correctly matched 25, 36 and 27, compared with 2, 4 and 10 for the log-Mel CNN. XLS-R shortened 50, 37 and 52 to `a`, compared with 57, 54 and 37. The direction of that substitution difference changed across seeds. The earlier seed 398 remains an example of a possible trade-off, with no evidence here of a consistent penalty for XLS-R.

## Speaker-balanced pilot

Seed 402 determined the order of the 120 selected clips. The three-minute fit used the first 36. Both fits started from the same initialization with a fresh optimizer. The full-pool 30% threshold applies only to the preceding comparison. Here the criteria were strictly lower PER at ten minutes and at least one correct uncommon phone on each of two or more speakers at ten minutes.

| Measure | Three minutes | Ten minutes |
| --- | ---: | ---: |
| Selected five-second clips | 36 | 120 |
| Clips with no usable excerpt | 3 | 8 |
| Training excerpts | 73 | 247 |
| Usable excerpt seconds | 68.071 | 230.259 |
| Training phones, including uncommon | 817 | 2,766 |
| Uncommon training phones | 43 | 164 |
| Selected epoch | 18 | 16 |
| Development PER | 88.42% | 42.81% |
| Uncommon macro recall | 0.00% | 20.26% |
| Uncommon matches across 241 references | 0 | 57 |

At three minutes the recognizer emitted only 921 tokens for 5,560 references and never predicted an uncommon class. The ten-minute model made 975 deletions, down from 4,640. Substitutions rose from 275 to 1,232 and insertions from 1 to 173. The drop in deletions more than offset both increases, reducing PER by 45.61 percentage points.

| Development speaker | Three-minute PER | Ten-minute PER | Uncommon matches at ten minutes |
| --- | ---: | ---: | ---: |
| DMK | 89.17% | 43.10% | 21 / 46 |
| GKL | 88.10% | 45.70% | 9 / 33 |
| IIT | 88.12% | 42.82% | 20 / 143 |
| MDK | 89.66% | 35.96% | 7 / 19 |

Five of the nine uncommon classes had a match at ten minutes. The model recovered 14 of 20 `s_j`, 16 of 34 `s`, 22 of 42 `p`, 3 of 37 `G` and 2 of 42 `n_j`. It missed all examples of `f`, `e`, `@:` and `e:` despite seeing training examples of all four. Giving each class equal weight yields 20.26% recall. Dividing 57 by 241 instead would weight individual tokens and give 23.65%.

![Losses, PER and selected checkpoints for both seed-402 fits](../runs/stage2_qualification/pilot_report/pilot.png)

**What the pilot supports.** A larger balanced sample produced measurable uncommon-phone recognition for this draw. There is only one draw. With batches of eight and the same epoch cap, the 73 and 247 excerpts also give 10 and 31 optimizer updates per epoch respectively. The effect of added audio cannot be separated from the effect of extra updates here. The weak starter makes the first uncertainty ranking a particular concern. Before committing to a replay, inspect the distribution of blank probabilities and the spread of uncertainty scores on public audio. Keep the ranking blind to unrevealed annotations.

[Pilot scores and per-phone errors](../runs/stage2_qualification/pilot_report/pilot.json) · [Three-minute clips](../runs/stage2_qualification/full_report/clips_3m.txt) · [Ten-minute clips](../runs/stage2_qualification/full_report/clips_10m.txt)

## What one prediction means

The recognizer receives an excerpt and returns an ordered sequence of phones. An excerpt can contain several complete words. Released word timings determine where benchmark excerpts start and end. The network gets no individual phone boundaries. This is a change from the original proposal and the archived interval classifier. The archived accuracy scores are on a different task.

For each frame $t$, the model outputs 42 logits $z_{t,k}$, one for each of 41 phones plus a blank. Lecture 8 gives the softmax probabilities

$$
p_{t,k}=\frac{\exp(z_{t,k})}{\sum_{j=0}^{41}\exp(z_{t,j})}.
$$

The label sequence can be shorter than the acoustic sequence. In [connectionist temporal classification, or CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf), let $B$ merge adjacent repeated symbols and then remove blanks. For a target $y$ of length $U$, the model assigns probability by adding the probabilities of all frame paths $\pi$ that collapse to $y$.

$$
P(y\mid x)=\sum_{\pi:B(\pi)=y}\prod_{t=1}^T p_{t,\pi_t},
\qquad \ell(x,y)=-\frac{\log P(y\mid x)}{U}.
$$

The product assumes path positions are conditionally independent given the input. Features at nearby positions can still share acoustic context. The [training loss](../evenki/model.py) averages these normalized losses over feasible excerpts. The decoder takes the largest logit at each frame and collapses the path. This greedy choice can miss the most probable sequence because several paths can contribute to the same sequence.

**Hand check.** For two frames with uniform probabilities, a single target `a` has three possible paths. They are `a a`, `a blank` and `blank a`. The probability is $3/42^2$. In contrast, two consecutive target `a` phones need a separating blank, hence at least three frames. This calculation is in [the CTC tests](../tests/test_model.py).

## What the convolution sees

The linear baseline uses one 40-dimensional log-Mel frame at a time. Its head has $(40+1)42=1{,}722$ parameters including biases. The CNN shares weights across time. With stride one, a kernel of width $k$ and dilation $d$ adds $(k-1)d$ frames to the receptive field. A width-five stem and two width-three convolutions at each dilation give

$$
R=5+2(3-1)(1+2+4)=33\text{ frames}.
$$

For log-Mels an interior output can therefore depend on $25+32(10)=345$ ms of waveform. A residual block adds a learned correction to its input before the final ReLU. The skip path keeps information from closer frames available as well. These calculations use Lectures 13 and 14.

The transfer model uses a frozen [XLS-R encoder](https://arxiv.org/abs/2111.09296) and learns a projection with $(1024+1)40=41{,}000$ parameters. The resulting head has 1,284,434 trainable parameters, compared with 1,243,434 in the log-Mel CNN. [Interpolation](../evenki/xlsr.py) places the projected vectors on the same 10 ms grid. The CNN still sees 33 feature positions, but each XLS-R vector can already depend on the wider excerpt. The comparison changes pretraining, feature representation, context and projection together. It cannot isolate a causal effect of any one of them.

## Training and checkpoint choice

Backpropagation applies the chain rule to compute a gradient $g_t$ for the trainable weights. AdamW uses bias-corrected moving averages of gradients and squared gradients, $\hat m_t$ and $\hat v_t$. With elementwise operations the update is

$$
\theta_{t+1}=(1-\eta\lambda)\theta_t-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
$$

Here $\eta=0.0003$ and $\lambda=0.01$. Weight decay acts separately from the adaptive gradient step. The frozen encoder receives no updates. The [trainer](../evenki/train.py) logs the mean training loss as the weights change during an epoch and the development loss at its end. Lectures 11 and 12 explain the gradient and training dynamics.

The exploratory seed 398 illustrates why we record both losses and the error rate. Between epochs 9 and 18, [XLS-R training loss](../runs/stage2_full_pool_xlsr_e18/history.json) fell from 0.587 to 0.176 while development loss rose from 1.116 to 1.815. Development PER rose from 29.77% to 31.01%. This pattern is consistent with overfitting. We keep the earliest epoch with the lowest development PER within 18 epochs for every architecture.

## Why two metrics can disagree

The [scorer](../evenki/sequence.py) uses one minimum-edit alignment per excerpt. Its tie order is match, substitution, deletion, insertion. Alignments with identical edit costs can assign different matches to individual phones, so the order matters for recall.

$$
\mathrm{PER}=\frac{\sum_i(S_i+D_i+I_i)}{\sum_i N_i},
\qquad
R_{\rm macro}=\frac{1}{|C|}\sum_{c\in C}\frac{M_c}{N_c}.
$$

Here $S_i,D_i,I_i$ count substitutions, deletions and insertions. $N_i$ is the number of reference phones in excerpt $i$. Even an empty prediction contributes all its deletions. Excess insertions can push PER above 100%. For each supported uncommon class $c$, $M_c$ counts exact matches and $N_c$ counts reference occurrences. Insertions can create false positives without directly lowering recall.

**Hand check.** One match among three `p` references and one among one `f` reference give a pooled recall of $2/4=50\%$. Giving both classes the same weight gives $(1/3+1)/2=66.67\%$. In the real development data, the nine selected classes account for just 241 of 5,560 tokens (4.33%). A large overall gain can coexist with a missed contrast. For example, [seed 398](../runs/stage2_full_pool_e18_comparison/comparison.json) produced 61 long-to-short `a:` to `a` substitutions with XLS-R versus 32 with log-Mels, even as pooled PER decreased. This vowel contrast is a separate diagnostic outside the nine uncommon classes.

## What the uncertainty measures

Following Lecture 6, all recordings of one speaker stay together. Speaker IIT alone contributes 143 of 241 uncommon references. Removing a speaker and recomputing the score shows how the remaining observations affect the result. The fitted model, selected checkpoint and uncommon set stay fixed throughout this sensitivity check.

For two methods evaluated on the same three seeds, calculate $d_s=A_s-B_s$ before averaging. Report each $d_s$, $\bar d$ and the sample standard deviation $\sqrt{\sum_s(d_s-\bar d)^2/2}$. A difference of 0.01 corresponds to one percentage point. The same four speakers occur in every seed. Variation over seeds cannot establish the range of performance on a new population of speakers.

The proposed replay uses entropy $H(p)=-\sum_k p_k\log p_k$ as a measure of uncertainty. A distribution concentrated on one class has entropy zero. Two equally likely classes give $\log 2$. In CTC, confidence in a blank can reflect timing between phones. The proposed ranking therefore downweights frames with high blank probability. Whether its selections improve ten-minute macro recall is an empirical question.

## Sources and scope

The data come from Kazakevich and Klyachko's [Evenki DoReCo 2.0 release](https://doreco.huma-num.fr/languages/even1259), CC BY. The annotation budget charges the full duration of every selected clip, including quiet or unlabelled portions. It measures audio minutes. Time saved by a human transcriber would require a separate study. The local course notebooks supply the mathematics of evaluation, classification, optimization and convolution. The sequence objective follows Graves et al. (2006) and the transfer encoder follows Babu et al. (2021), linked above. Codex assisted with implementation, verification and drafting these notes.
