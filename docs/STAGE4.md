# Stage 4 held-out results · December 13, 2026

**The hybrid did not improve average uncommon-phone recall at ten minutes.** It scored 15.28% against 19.11% for speaker-balanced random selection. Hybrid led for one seed and trailed for two. The mean paired difference was **−3.83 percentage points** with sample SD **8.24 points**.

**The policy results are exploratory.** Full-pool XLS-R averaged 33.82% phone error rate (PER) on the five held-out speakers, exceeding the frozen 30% limit. The [protocol](PROJECT_PLAN.md#stage-3-replay-design-for-review) required all three recognition criteria to pass. The original comparison, speakers, checkpoints and thresholds stayed fixed.

[All 57 scores and training exposures](../runs/stage4/scores.csv) · [Means, sample SDs and counts](../runs/stage4/summary.json) · [Experiment record](EXPERIMENT_LOG.md#stage-4-held-out-evaluation-december-13-2026)

## What the scores measure

Each model decoded the same **824 excerpts** from eight recordings, including 20 excerpts from quiet clips. The excerpts contain **8,836 phones**, of which 371 belong to the nine uncommon classes fixed on development data. Models received audio cut to excerpt boundaries and predicted phone sequences without access to individual phone boundaries. The scores describe these labeled excerpts. They do not measure transcription of uninterrupted recordings.

- **PER** is the sum of substitutions, deletions and insertions divided by the number of reference phones. Lower is better. Pool the counts over excerpts before dividing.
- **UR** is uncommon-phone macro recall. Divide each class's exact matches in the minimum-edit alignment by its reference count, then average the supported classes equally. Higher is better. All nine classes contribute to each pooled score. A missing class has undefined recall.
- **Paired difference** is 100 × (hybrid UR − balanced UR), with both recalls expressed as fractions. The mean and sample SD use the three unrounded within-seed differences. They describe variability across training and selection seeds on the same speakers. They do not give a population confidence interval.

## Full-pool recognition check

The [development-selected checkpoints](../runs/stage4/checkpoints.json) came from training on all 1,327 eligible clips for each model and seed below. Values are percentages. SDs are in percentage points.

| Metric and recognizer | 399 | 400 | 401 | Mean ± SD |
| --- | ---: | ---: | ---: | ---: |
| PER, linear log-Mel | 93.61 | 91.95 | 92.01 | 92.52 ± 0.94 |
| PER, log-Mel CNN | 59.04 | 59.27 | 60.13 | 59.48 ± 0.57 |
| PER, XLS-R CNN | 33.84 | 33.59 | 34.03 | 33.82 ± 0.22 |
| UR, linear log-Mel | 2.55 | 4.80 | 3.60 | 3.65 ± 1.13 |
| UR, log-Mel CNN | 15.37 | 19.17 | 15.61 | 16.72 ± 2.13 |
| UR, XLS-R CNN | 35.60 | 36.12 | 42.61 | 38.11 ± 3.91 |

XLS-R beat linear CTC in all three pairs, exceeding the required two. Its highest speaker mean was 45.07%, below the 50% ceiling. It missed the pooled threshold in all three seeds. The three edit totals were 2,990, 2,968 and 3,007. Their mean divided by 8,836 gives **33.82%**, compared with **29.42%** on [development](STAGE2.md). Development results determined the checkpoint choices.

## Ten-minute primary comparison

Each seed started both policies with the same 36 clips. Each ten-minute model used 120 clips in total. Positive differences favor hybrid. Differences use unrounded recalls, so the displayed percentages can differ by a hundredth of a point when subtracted.

| Seed | Balanced PER | Hybrid PER | Balanced UR | Hybrid UR | Hybrid − balanced UR (points) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 403 | 47.86% | 46.48% | 13.29% | 18.97% | +5.69 |
| 404 | 45.67% | 52.13% | 19.78% | 11.25% | −8.53 |
| 405 | 48.66% | 46.16% | 24.27% | 15.61% | −8.66 |
| **Mean** | **47.40%** | **48.26%** | **19.11%** | **15.28%** | **−3.83** |
| Sample SD (points) | 1.55 | 3.36 | 5.52 | 3.87 | 8.24 |

Across the three ten-minute selections, 55 of 360 hybrid purchases and 29 of 360 balanced purchases yielded no usable excerpt. At the same 600 seconds of purchased audio per fit, hybrid averaged **209.2 seconds** of supervised excerpts and balanced **228.0 seconds**. The [training records](../runs/stage3_full/replay.json) show a difference in available supervision. They cannot establish whether noise or the amount of supervision caused the recall gap.

## All five policies

Each cell gives **mean PER / mean UR**, both in percent. The three-minute result is one shared fit per seed. Only the ten-minute hybrid versus balanced UR difference was the primary comparison. The remaining policy and budget comparisons are descriptive.

| Policy | 3 min | 5 min | 10 min | 20 min |
| --- | ---: | ---: | ---: | ---: |
| Random | 87.02 / 0.00 | 55.67 / 5.34 | 45.41 / 23.90 | 41.06 / 25.70 |
| Balanced | 87.02 / 0.00 | 60.52 / 3.91 | 47.40 / 19.11 | 40.98 / 25.75 |
| Hybrid | 87.02 / 0.00 | 64.16 / 3.01 | 48.26 / 15.28 | 41.11 / 27.21 |
| Diversity | 87.02 / 0.00 | 58.18 / 5.87 | 46.24 / 17.72 | 41.49 / 27.71 |
| Uncertainty | 87.02 / 0.00 | 64.97 / 2.23 | 49.15 / 15.45 | 41.61 / 22.39 |

Mean PER fell and mean UR rose with each budget increase for every policy. At 20 minutes, the five mean PERs spanned only 40.98% to 41.61%. No policy recovered an uncommon phone in the shared three-minute fits.

## Sensitivity to the speakers

The two right columns give the mean ten-minute hybrid minus balanced UR difference in percentage points. The first scores only that speaker, using the supported classes shown. The last pools the remaining four speakers and recomputes each recall from their counts. All nine classes remain in every omission. No model was retrained.

| Speaker | Reference phones | Full-pool XLS-R PER | Classes present | Speaker alone | Speaker omitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAK | 795 | 45.07% | 7 | +0.10 | −4.02 |
| GPB | 661 | 37.12% | 5 | −6.67 | −3.50 |
| TAB | 2,246 | 28.17% | 8 | +5.96 | −4.84 |
| VIU | 3,087 | 33.27% | 8 | −5.78 | +0.77 |
| VPU | 2,047 | 35.42% | 9 | −0.80 | −3.72 |

Omitting VIU reverses the sign of the mean difference to **+0.77 points**. This sensitivity and the mixed seed results limit how confidently we can generalize the observed difference. The primary result includes all five speakers.

## Which phones contributed?

Reference counts are for one evaluation. Each results column gives **matches / false positives** summed over three seeds on those same references. A false positive is a prediction of that phone without an aligned match. The [summary](../runs/stage4/summary.json) includes every phone for every fit.

| Phone | References | Full-pool XLS-R | Balanced 10 min | Hybrid 10 min |
| --- | ---: | ---: | ---: | ---: |
| `f` | 38 | 50 / 18 | 9 / 4 | 2 / 1 |
| `e` | 15 | 9 / 5 | 0 / 2 | 0 / 11 |
| `s_j` | 48 | 41 / 72 | 36 / 97 | 27 / 52 |
| `@:` | 44 | 6 / 28 | 0 / 3 | 3 / 22 |
| `e:` | 9 | 4 / 21 | 2 / 11 | 0 / 0 |
| `s` | 74 | 160 / 94 | 99 / 87 | 115 / 56 |
| `G` | 36 | 41 / 69 | 12 / 34 | 10 / 32 |
| `n_j` | 30 | 46 / 92 | 31 / 70 | 7 / 25 |
| `p` | 77 | 162 / 50 | 96 / 53 | 106 / 36 |

The largest negative contribution came from `n_j`. Balanced recovered 31 of 90 opportunities across seeds and hybrid recovered 7. Because each class has weight 1/9, the contribution to the overall difference is 100 × (7 − 31) / (90 × 9) = **−2.96 points**. Hybrid also made fewer false positives for this phone. Recall gives no credit for that reduction.

Across the three evaluations, full-pool XLS-R made 5,982 substitutions, 2,562 deletions and 421 insertions. At ten minutes hybrid made 6,354 substitutions, 5,712 deletions and 726 insertions, compared with 6,681, 4,878 and 1,005 for balanced. Hybrid made **834 more deletions** than balanced across the three seeds.

Of 107 reference `a:` tokens evaluated three times, full-pool XLS-R substituted `a` in 134 cases, ten-minute balanced in 95 and ten-minute hybrid in 78. Fewer instances of this substitution alone cannot establish better recognition of vowel length. A deletion also avoids that substitution.

## Interpretation and reproducibility

The five speakers were held out of training, model selection and acquisition in this restart. The [archived experiment](../archive/experiments/DESIGN.md) previously evaluated these speakers with supplied phone boundaries. That prior exposure limits the independence of this test within the wider project. Three seeds on five speakers from one language give limited evidence about other speakers or languages.

The [verification command](../README.md#check-the-stage-4-evaluation) rebuilds the scores from [saved predictions](../runs/stage4/predictions) without another model pass. The data come from Olga Kazakevich and Elena Klyachko's Evenki DoReCo 2.0 release, licensed CC BY. [Test manifest](../data/ctc_test_v1/manifest.json) · [Coverage audit](../data/ctc_test_v1/audit.json) · [Implementation and AI assistance](EXPERIMENT_LOG.md#stage-4-held-out-evaluation-december-13-2026)
