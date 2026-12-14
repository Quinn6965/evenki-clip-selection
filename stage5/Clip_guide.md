# The first 20 minutes of Evenki audio

**Start with speaker-balanced random selection if you want to hear each speaker early.** It draws a clip from a speaker with the fewest selections so far, breaking ties at random. It needs speaker IDs and no trained model. In the example below, all 14 training speakers appear within three minutes.

## Follow one order

1. Open [ranked_clips.csv](ranked_clips.csv). Filter to `seed = 403` and `policy = balanced`. Seed 403 is the first registered draw. Keep the 240 rows in ascending `cumulative_rank` order.
2. Find the file named in `wav_file` under `archive/data/audio/`. Play from `start_seconds` up to `end_seconds`, measured from the start of that file. **Rank 1** is speaker `even1259_GNK` in `doreco_even1259_2007_Ekonda_Khutokogir_Grigoriy_LAv.wav`, from **1:10 to 1:15** (70–75 seconds).
3. Record each `clip_id` with your transcription or a note if nothing is usable. Count all five seconds either way. Keep the original recordings unchanged.

| Stop after | New ranks to review | Total clips | Clips per speaker in this draw |
| --- | ---: | ---: | ---: |
| 3 minutes | 1–36 | 36 | 2–3 |
| 5 minutes | 37–60 | 60 | 4–5 |
| 10 minutes | 61–120 | 120 | 8–9 |
| 20 minutes | 121–240 | 240 | 17–18 |

For ten minutes, keep **ranks 1–120**. Filtering to `minutes = 10` alone would skip the first 60 clips. Each seed has five alternative orders that share the first 36 clips. Choose one order to avoid counting those clips repeatedly.

## What the list can tell you

The study replayed selections using existing Evenki DoReCo 2.0 annotations. In this 20-minute draw, 19 clips yielded no usable reference excerpt. The remaining clips supplied **7 minutes 41 seconds** of labeled excerpts. The study measured selected audio duration. Actual annotation time remains unknown.

The `uncertainty` and `hybrid` orders depend on models trained in earlier rounds. Keep the recorded order because scores change with the available choices. Blank scores indicate unused components. High uncertainty can reflect noise.

At ten minutes, hybrid averaged 3.83 percentage points less uncommon-phone recall than balanced. The recognizer missed its held-out error target, so the [policy comparison](../docs/STAGE4.md) is exploratory. Choose balanced for speaker coverage. No strategy guarantees better recovery of uncommon sounds.
