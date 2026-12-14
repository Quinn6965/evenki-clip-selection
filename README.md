# Evenki audio-to-phone pipeline

This Math 300 project studies how to choose Evenki clips for phonetic annotation. The recognizer takes a WAV excerpt and returns an ordered sequence of X-SAMPA phone tokens. The linear baseline and residual CNN use 40-band log-Mel features. The transfer recognizer uses the same CNN with features from a frozen XLS-R encoder. All three use connectionist temporal classification (CTC) and the same development references. [Project plan](PROJECT_PLAN.md) · [Experiment log](EXPERIMENT_LOG.md)

**[Stage 4 held-out results](STAGE4.md) are complete.** The 40-channel XLS-R model passed the [Stage 2 development checks](STAGE2.md) and averaged 33.82% PER on the five held-out speakers. This exceeded the 30% limit, making the policy results exploratory under the [frozen protocol](PROJECT_PLAN.md#stage-3-replay-design-for-review). At ten minutes, hybrid averaged 3.83 percentage points lower uncommon-phone recall than balanced. [Development replay](EXPERIMENT_LOG.md#stage-3d-paired-development-replay-december-13-2026) · [All held-out scores](runs/stage4/scores.csv)

## Math 300 submission

**Start with the [final research report](stage5/Evenki_final_report.pdf)** or its [LaTeX source](stage5/Evenki_final_report.tex). The [notebook](stage5/Evenki.ipynb) reproduces the calculations and figures. The [training supplement](stage5/Training_curves.pdf) shows all 57 main fits, with the selected epoch marked on training and development loss and development PER. The [first 20 minutes guide](stage5/Clip_guide.md) explains the [timestamped selections](stage5/ranked_clips.csv).

The repository includes code, tests, main and diagnostic logs, configurations, frozen manifests, clip lists, development and test predictions, split metadata and two training recordings with reference features for tests. Configuration and acquisition paths omit the original machine's project directory. Measurements and data files are unchanged. The [verification record](EXPERIMENT_LOG.md#github-reproduction-check-december-13-2026) separates checks made from a public download from those that used local weights or recordings.

The [early report](stage5/Evenki_report.pdf), [Markdown draft](stage5/Evenki_report.md) and [slides](stage5/Evenki_presentation.pptx) are the original Stage 5 materials. Historical notes refer to coursework, research, cached vectors, additional recordings and model weights outside the package.

### Reproduce the analysis without fitting models

The steps in this section reproduce the paper's main numbers and figures from saved predictions on a CPU. They require no additional audio, pretrained weights or model checkpoints. Start with a [ZIP download](https://github.com/Quinn6965/evenki-clip-selection/archive/refs/heads/main.zip) and open PowerShell in the extracted folder containing this README. Alternatively, use Git from a parent folder.

```powershell
git clone https://github.com/Quinn6965/evenki-clip-selection.git
Set-Location -LiteralPath evenki-clip-selection
```

Use 64-bit Python 3.12 in a fresh environment. On Windows, a short project path helps with long dependency filenames. If the Python launcher is unavailable, replace `py -3.12` with the path to your Python 3.12 executable.

```powershell
py -3.12 -m venv .venv
$coursePython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $coursePython -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
& $coursePython -m pip install numpy==2.5.2 scipy==1.18.1 threadpoolctl==3.6.0 matplotlib==3.11.1 pandas==3.0.5 jupyterlab==4.6.3 nbconvert==7.17.1 ipykernel==7.3.0
& $coursePython -m pip check
```

From the project root, run the following commands in the same PowerShell session. The last command writes `Evenki_reproduced.ipynb` in the project root and refreshes the three report figures in PDF format, the three original PNG figures, the training supplement and the clip list under `stage5/`. It leaves the original notebook and experimental records in place. Alternatively, open `stage5/Evenki.ipynb` in Jupyter with the same environment and use Run All.

```powershell
& $coursePython -B -m unittest discover -s tests
& $coursePython -B -m evenki.stage4 report
& $coursePython -B -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=300 --output-dir . --output Evenki_reproduced stage5/Evenki.ipynb
```

Expect 72 tests to pass. The report command recomputes 46,968 held-out scores across 57 fits. The ten-minute hybrid minus balanced result should be −3.83415 percentage points with sample SD 8.24428. The message `Full-pool XLS-R passed: False` is the recorded scientific outcome. Mean phone error was 33.82%, above the 30% limit. The notebook also checks the 497 development excerpts per fit, the selected epochs and each cumulative acquisition order. A discrepancy in a checked input or computation raises an error.

### Rebuild the paper

The PDF and its figures are already included. After regenerating the figures, run the following from the project root with Tectonic 0.17 or a compatible version installed. The first compilation needs access to the TeX package bundle. The references are part of the source.

```powershell
tectonic -X compile --untrusted --outdir stage5 stage5/Evenki_final_report.tex
```

| Evidence | Source |
| --- | --- |
| Table 1 and the fixed phone set | [Training and development audit](data/ctc_v1/audit.json), [test audit](data/ctc_test_v1/audit.json) and [selection rule](PROJECT_PLAN.md#stage-2-qualification-protocol-frozen-december-12-2026) |
| Table 2 and [Figure 1](stage5/figures/report_training.pdf) | [Development qualification](runs/stage2_qualification/full_report/qualification.json), [test summary](runs/stage4/summary.json) and [seed 399 history](runs/stage2_qualification/xlsr_399/history.json) |
| Table 3, [Figure 2](stage5/figures/report_paired.pdf) and [Figure 3](stage5/figures/report_budgets.pdf) | [Individual held-out scores](runs/stage4/scores.csv) and [aggregates](runs/stage4/summary.json) |
| Tables 4–6 and the worked examples | [Acquired labels and exposures](runs/stage3_full/replay.json), individual histories, [test predictions](runs/stage4/predictions) and notebook sections 5–6 plus the report calculations |

The notebook sums the nine unrounded phone contributions and checks that they reproduce the mean paired difference. Its speaker analysis also separates the influence of VIU from the overall result. The 30% qualification rule applies to the full-pool model. Leave it unchanged when verifying the analysis.

### Optional full-data setup

The commands farther down for fitting, checkpoint checks, audio transcription and manifest rebuilding need additional files. Skip those sections for the packaged analysis. Keep the original project archive read-only. For a fresh reproduction, use the released inputs in a separate copy of the project.

1. The six pinned input manifests are bundled in `archive/data/v1`. [recordings.csv](archive/data/v1/recordings.csv) gives the original Nakala download URL, file identity, WAV path relative to `archive` and SHA-256 for each of 36 recordings. For the full corpus, place missing WAVs under `archive/data/audio/` in the fresh copy. Retain original bytes and filenames.
2. For rebuilding the manifest, obtain `contributions.csv`, `media.csv`, `phones.csv.zip` and `words.csv.zip` from the [pinned DoReCo CLDF revision](https://github.com/cldf-datasets/doreco/tree/8b89364cf8d6cfaa8474281f545f7044c83ef1a0/cldf) in `archive/data/source/`. Leave the ZIPs intact. The [source audit](archive/data/v1/source_audit.json) contains the expected digests. The preparation command checks the inputs and the speaker split.
3. For transfer learning, obtain the frozen weights using the command below. The replay uses the same official weights and frozen training manifest. Checkpoint-dependent examples require the original local fits or equivalent newly trained runs with the paths adjusted. The single held-out pass has already been performed. Use only `stage4 report` to reproduce its results.

## Set up and verify

Run the commands from the project root. The verified course environment uses Python 3.12.14, PyTorch and TorchAudio 2.11.0+cpu, and NumPy 2.5.2. The example uses the local environment set up above.

```powershell
$coursePython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $coursePython -B -m unittest discover -s tests -v
```

Training uses the frozen `data/ctc_v1` manifest and the WAVs in `archive/data/audio`. To verify that preparation is repeatable, rebuild into a fresh directory and compare the manifest digest. The expected SHA-256 is `b7b5d43a8ba1fe40e8d0c1134329d888c20106720b7e7bfba9d7c9b54207617d`. [Frozen manifest](data/ctc_v1/manifest.json) · [Coverage audit](data/ctc_v1/audit.json)

```powershell
# Write the rebuild to a fresh destination.
& $coursePython -B -m evenki.prepare --output runs/ctc_v1_rebuild
Get-FileHash -Algorithm SHA256 -LiteralPath runs/ctc_v1_rebuild/manifest.json
```

## Train on a clip selection

Pass a UTF-8 text file with one eligible training clip ID per line. Each selected clip costs five seconds, including clips without labelable excerpts. The commands below reuse the exact 36-clip Stage 1 selection. Change the output names for repeat runs. [Saved pilot clip list](runs/stage1_step6/pilot_clips.txt)

```powershell
# Give both models the same clips and seed.
$pilotClips = 'runs/stage1_step6/pilot_clips.txt'
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips $pilotClips --seed 398 --model linear --epochs 2 --run-dir runs/stage1_linear_replay
& $coursePython -B -m evenki.train --manifest data/ctc_v1 --train-clips $pilotClips --seed 398 --model cnn --epochs 2 --run-dir runs/stage1_cnn_replay
```

Training checks the catalog, training byte-range index, development references, and each WAV it uses against the hashes in the manifest. It reads the labels for the selected training clips and records their fingerprint in `config.json` alongside the settings and clip IDs. The log-Mel scale uses audio from all 1,327 eligible training clips, including clips with no labeled excerpts. Log-Mel checkpoints store that scale for development and WAV transcription.

`history.json` contains each epoch's training and development loss, development phone error rate (PER), and counts of CTC-feasible and excluded excerpts. `best.pt` and `development.json` come from the earliest epoch with the minimum pooled development PER. A completed run has a readable `summary.json` with that epoch and the run time.

PER divides the total substitutions, deletions, and insertions by the reference phone count. It can exceed 100% when insertions are frequent. All valid development excerpts contribute, including excerpts with empty predictions. [Sequence scorer](evenki/sequence.py)

## Compare the full-pool CNNs

The experiment log gives the matched 18-epoch commands. To prepare the local XLS-R 300M weights on a fresh machine, download the 1.26 GB official TorchAudio checkpoint once. Both training and WAV transcription take the local file as `--xlsr-weights`.

```powershell
$weights = 'data/pretrained/wav2vec2_xlsr_300m.pth'
if (-not (Test-Path -LiteralPath $weights)) {
    New-Item -ItemType Directory -Path 'data/pretrained' -Force | Out-Null
    Invoke-WebRequest -Uri 'https://download.pytorch.org/torchaudio/models/wav2vec2_xlsr_300m.pth' -OutFile $weights
}
```

XLS-R encodes one 16 kHz excerpt at a time in evaluation mode. Training extracts layer 18 once for each excerpt and reuses those vectors across epochs. The trainable projection maps 1,024 values to 40 channels. It interpolates the 20 ms vectors onto the common 10 ms grid before the CNN. The run and checkpoint record the frozen weight file's SHA-256.

With both full-pool runs complete, regenerate the learning curves, per-phone results, and paired development CSV with Matplotlib installed. Choose a fresh output directory.

```powershell
& $coursePython -B -m evenki.full_pool_report --output runs/stage2_full_pool_e18_report_rebuild
```

## Reproduce Stage 2 qualification

Read the [frozen protocol](PROJECT_PLAN.md#stage-2-qualification-protocol-frozen-december-12-2026) and [mathematical notes](STAGE2.md). Use the course interpreter above, the same local XLS-R weights and Matplotlib 3.11.1. Run from the project root. The nine fits are sequential and may take several hours. The saved experiment uses `runs/stage2_qualification`. Choose a fresh root for new fits.

```powershell
$clips = 'runs/stage2_full_pool_cnn_diagnostic_clips.txt'
$weights = 'data/pretrained/wav2vec2_xlsr_300m.pth'
$root = 'runs/stage2_reproduction'
if (Test-Path -LiteralPath $root) { throw 'Choose a fresh Stage 2 directory' }
foreach ($seed in 399,400,401) {
    foreach ($model in 'linear','cnn','xlsr') {
        $extra = @()
        if ($model -eq 'xlsr') { $extra = @('--xlsr-weights', $weights) }
        & $coursePython -B -u -m evenki.train --manifest data/ctc_v1 --train-clips $clips --model $model @extra --seed $seed --epochs 18 --torch-threads 2 --run-dir "$root/${model}_$seed"
        if ($LASTEXITCODE -ne 0) { throw "Training failed for $model seed $seed" }
    }
}
& $coursePython -B -m evenki.stage2 $root "$root/full_report"
```

To regenerate the qualification evidence after training, give the report command a fresh destination. It checks that each `best.pt` file exists in the new fits under `$root`. For the published runs, the [saved qualification decision](runs/stage2_qualification/full_report/qualification.json) and notebook are available without checkpoints.

```powershell
& $coursePython -B -m evenki.stage2 $root "$root/report_rebuild"
```

`qualification.json` records the paired seeds, mean scores, sample standard deviations and decision. Values are fractions. A difference of 0.01 is one percentage point. `development_scores.json` follows the same seed order and includes alignments summarized by phone, by speaker and with each speaker omitted. The PNGs show training loss, development loss and development PER.

**Conditional pilot.** Stop if `selected` is null. Only a passing comparison produces the two nested clip lists. Use the same `$root` and `$weights` as the nine fits. The second report checks both pilot runs against the original draw and full-pool choice.

```powershell
$decision = Get-Content -Raw -LiteralPath "$root/full_report/qualification.json" | ConvertFrom-Json
$model = $decision.selected
if ($model -notin 'cnn','xlsr') { throw 'No qualifying model. Stop before the pilot.' }
$extra = @()
if ($model -eq 'xlsr') { $extra = @('--xlsr-weights', $weights) }
foreach ($minutes in 3,10) {
    $clips = "$root/full_report/clips_${minutes}m.txt"
    & $coursePython -B -u -m evenki.train --manifest data/ctc_v1 --train-clips $clips --model $model @extra --seed 402 --epochs 18 --torch-threads 2 --run-dir "$root/pilot_${minutes}m"
    if ($LASTEXITCODE -ne 0) { throw "Pilot failed at $minutes minutes" }
}
& $coursePython -B -m evenki.stage2 $root "$root/pilot_report"
```

## Reproduce the Stage 3 checks

The [public-audio diagnostics](EXPERIMENT_LOG.md#stage-3a-public-audio-diagnostics-recorded-december-13-2026) explain the ranking formulas and the noise limitation. The verified course environment also contains SciPy 1.18.1 for clustering and ranks, threadpoolctl 3.6.0 for the BLAS thread limit and Matplotlib for the Stage 2 report functions.

The command below uses the local weights at `data/pretrained/wav2vec2_xlsr_300m.pth` and the original `runs/stage2_qualification/pilot_3m` checkpoint. Choose a fresh directory. It clusters the public training pool, encodes the same 56 random candidates as Stage 3A, acquires 24 with the hybrid and trains one fresh five-minute recognizer. It checks the saved development scores and reloads the selected checkpoint on one excerpt per development speaker.

```powershell
& $coursePython -B -u -m evenki.stage3 pilot runs/stage3c_reproduction
```

**Reading the outputs.** Start with `acquisitions.csv`. Each shared starter appears once per seed. For a given policy, take that starter followed by its rows in acquisition order. Scores and percentiles are those at the instant of each pick. Blank score fields indicate unused components. All clips cost five seconds. The matching text files list cumulative training IDs. After each batch, `replay.json` records exposures, including empty IDs, and the diagnostics for that round. Fitted budgets also have the usual Stage 2 output directory. New trainer histories include optimizer update counts and separate training and validation times. The feature time in `summary.json` is part of setup time.

`public.npy` follows `public_ids.json` in the same directory. It holds only whole-clip float32 XLS-R vectors. The trainer extracts its own supervised features separately. The full public array requires about 1.26 GiB. Each invocation builds its own cache and refuses to overwrite a previous run.

**Comparative replay.** The student ran the full five-policy curves with paired seeds 403–405 in [runs/stage3_full](runs/stage3_full/replay.json). This produced 48 unique checkpoints, including one shared starter per seed. The full replay trains its own starters and runs independently of the pilot checkpoint. It requires the corpus and pretrained XLS-R weights. The following optional reproduction uses a fresh destination and leaves the registered checkpoints intact.

```powershell
& $coursePython -B -u -m evenki.stage3 full runs/stage3_reproduction
```

## Check the Stage 4 evaluation

The [evaluator](evenki/stage4.py) uses the nine original Stage 2 qualification fits and all 48 Stage 3D fits. The original `evaluate` command checks the development predictions, writes the roster, prepares test references separately in `data/ctc_test_v1`, then evaluates the roster once. It refuses to overwrite the held-out manifest or results. The training and development files in `data/ctc_v1` stay unchanged.

Use `report` to recompute all scores and compare them with the saved summary. It reads saved predictions and references without loading any model. The separate `check` command replays development batches and requires the original 57 checkpoints, full audio and XLS-R weights.

```powershell
& $coursePython -B -m evenki.stage4 report
```

Only run the following command with the original checkpoints and full inputs available locally.

```powershell
& $coursePython -B -m evenki.stage4 check
```

The [roster](runs/stage4/checkpoints.json) gives the source path and chosen epoch for each fit. [Scores](runs/stage4/scores.csv) give one row per fit, with training exposure for the replay. [Predictions](runs/stage4/predictions) retain every sequence and edit count. The [summary](runs/stage4/summary.json) includes means, sample SDs, qualification checks, speaker omissions and phone counts. PER and recall are fractions. The signed hybrid-minus-balanced differences are percentage points.

## Transcribe a WAV

These examples require a local `best.pt` file. Substitute the path to your trained checkpoint. Use an integer PCM WAV excerpt that is 25 ms to 5 s long after resampling to 16 kHz. The command uses the checkpoint's frontend settings and returns a single JSON array. An empty array is a valid prediction when greedy decoding emits only blank frames.

```powershell
# Use the saved Stage 1 linear checkpoint with your own WAV excerpt.
& $coursePython -B -m evenki.transcribe --wav 'path\to\excerpt.wav' --checkpoint runs/stage1_step6/linear/best.pt

# Use the XLS-R checkpoint with the same frozen weights used during training.
& $coursePython -B -m evenki.transcribe --wav 'path\to\excerpt.wav' --checkpoint runs/stage2_full_pool_xlsr_e18/best.pt --xlsr-weights $weights
```

## Sources and contributions

The Evenki audio and annotations come from Olga Kazakevich and Elena Klyachko's Evenki DoReCo 2.0 dataset (2024), DOI 10.34847/nkl.5e0d27cu, licensed CC BY. The two test fixture recordings in the package are unaltered training recordings. The features, five-second catalog, excerpt references, ranked orders and scores are derived from this corpus. [Dataset](https://doreco.huma-num.fr/languages/even1259) · [Release metadata and full citation](data/ctc_v1/manifest.json)

Quinn Weisenfeld selected the experimental scope, requested real-audio checks and ran the 48-fit replay. Codex assisted with implementation, verification, analysis, writing and presentation. The Gemini Deep Research document was an external proposal. The [report and AI log](stage5/Evenki_final_report.pdf) and [experiment record](EXPERIMENT_LOG.md) explain the decisions, limitations and credit for CTC, XLS-R and prior selection research.
