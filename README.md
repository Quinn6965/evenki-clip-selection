# Evenki audio-to-phone pipeline

This project (made for Emory Course Math 300) studies how to choose Evenki language clips for phonetic annotation. The recognizer takes a WAV excerpt and returns an ordered sequence of X-SAMPA phone tokens. The linear baseline and residual CNN use 40-band log-Mel features. The transfer recognizer uses the same CNN with features from a frozen XLS-R encoder. All three use connectionist temporal classification (CTC) and the same development references. [Project plan](docs/PROJECT_PLAN.md) · [Experiment log](docs/EXPERIMENT_LOG.md)

**[Stage 4 held-out results](docs/STAGE4.md)** The 40-channel XLS-R model passed the [Stage 2 development checks](docs/STAGE2.md) and averaged 33.82% PER on the five held-out speakers. This exceeded the self-set 30% target, but by a small enough margin the results still hold. [All held-out scores](runs/stage4/scores.csv)

## Math 300 submission

**[final research report](stage5/Evenki_final_report.pdf)**. The [notebook](stage5/Evenki.ipynb) reproduces the calculations and figures. The [training supplement](stage5/Training_curves.pdf) shows all 57 main fits, with the selected epoch marked on training and development loss and development PER. The [first 20 minutes guide](stage5/Clip_guide.md) explains the [timestamped selections](stage5/ranked_clips.csv).

The repository includes code, tests, main and diagnostic logs, configurations, frozen manifests, clip lists, development and test predictions, split metadata and two training recordings with reference features for tests. The [verification record](docs/EXPERIMENT_LOG.md#github-reproduction-check-december-13-2026) separates checks made from a public download from those that used local weights or recordings.

The [early report](stage5/Evenki_report.pdf), [Markdown draft](stage5/Evenki_report.md) and [slides](stage5/Evenki_presentation.pptx) are the original Stage 5 materials. Historical notes refer to coursework, research, cached vectors, additional recordings and model weights outside the package.

### Reproduce the analysis without fitting models

The steps in this section reproduce the paper's main numbers and figures from saved predictions (CPU only). [ZIP download](https://github.com/Quinn6965/evenki-clip-selection/archive/refs/heads/main.zip)

```powershell
git clone https://github.com/Quinn6965/evenki-clip-selection.git
Set-Location -LiteralPath evenki-clip-selection
```

64-bit Python 3.12 

```powershell
py -3.12 -m venv .venv
$coursePython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $coursePython -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
& $coursePython -m pip install numpy==2.5.2 scipy==1.18.1 threadpoolctl==3.6.0 matplotlib==3.11.1 pandas==3.0.5 jupyterlab==4.6.3 nbconvert==7.17.1 ipykernel==7.3.0
& $coursePython -m pip check
```

Run the following commands in the same PowerShell session. The last command writes `Evenki_reproduced.ipynb` in the project root and refreshes the three report figures in PDF format, the three original PNG figures, the training supplement and the clip list under `stage5/`. It leaves the original notebook and experimental records in place. Alternatively, open `stage5/Evenki.ipynb` in Jupyter with the same environment and use Run All.

```powershell
& $coursePython -B -m unittest discover -s tests
& $coursePython -B -m evenki.stage4 report
& $coursePython -B -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=300 --output-dir . --output Evenki_reproduced stage5/Evenki.ipynb
```

Expect 72 tests to pass. The report command recomputes 46,968 held-out scores across 57 fits. The ten-minute hybrid minus balanced result should be −3.83415 percentage points with sample SD 8.24428. The message `Full-pool XLS-R passed: False` is the recorded scientific outcome. Mean phone error was 33.82%. The notebook also checks the 497 development excerpts per fit, the selected epochs and each cumulative acquisition order. A discrepancy in a checked input or computation raises an error.

### Rebuild the paper

The [PDF](stage5/Evenki_final_report.pdf) is included. To rebuild it from the [LaTeX source](stage5/Evenki_final_report.tex), run Tectonic from the project root.

```powershell
tectonic -X compile --untrusted --outdir stage5 stage5/Evenki_final_report.tex
```

<a name="set-up-and-verify"></a>
<a name="check-the-stage-4-evaluation"></a>
<a name="reproduce-stage-2-qualification"></a>

### Retrain the models

You can [verify the results](#reproduce-the-analysis-without-fitting-models) using the saved predictions. The [full training instructions](https://github.com/Quinn6965/evenki-clip-selection/blob/6e34193f932ec2821b73608970760c3d9df4c64a/README.md#optional-full-data-setup) explain how to get the additional recordings and XLS-R weights.

## Sources and contributions

The audio and annotations come from Olga Kazakevich and Elena Klyachko’s [Evenki DoReCo 2.0 dataset](https://doreco.huma-num.fr/languages/even1259) (2024, CC BY).

Quinn Weisenfeld chose the five clip selection strategies and ran the comparison. The [report appendix](stage5/Evenki_final_report.pdf) describes how Gemini and Codex assisted with the project.
