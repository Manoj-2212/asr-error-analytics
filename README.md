# ASR Error Analytics

**Speech Recognition Error Analysis and Intelligence Platform**

This project measures how well speech recognition works, finds out which errors remain and tests whether differences are real. It evaluates five configurations of OpenAI's Whisper on 540 public recordings in English, Spanish and Hindi, and lets you score your own recordings or the output of any other system.

The results ship with the project, so the application opens with real data. No model download is needed until you transcribe something yourself.

![Start page with a real recording, its reference and the words Whisper got wrong](docs/images/start.png)

![Overview with word error rates and confidence intervals for each model and language](docs/images/overview.png)

## Start on Windows 11

1. Install 64-bit **Python 3.12 or 3.13** from [python.org](https://www.python.org/downloads/windows/) if you do not have it. An Anaconda installation with Python 3.12 or newer also works.
2. On GitHub choose **Code**, then **Download ZIP**, or clone the repository. Unpack it into a short path without special characters, for example `C:\Projects\asr-error-analytics`. The download is about 190 MB because the recordings are included.
3. Double-click **`run_app.bat`**.

The first start installs the packages into a private `.venv` folder, which takes a few minutes and needs the internet. Later starts take a few seconds. The application opens at <http://localhost:8501>. Close the black window to stop it.

<details><summary>Manual installation (Windows, macOS, Linux)</summary>

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python -m streamlit run app\main.py --server.address localhost
```

On macOS and Linux use `python3.12` and `.venv/bin/python`.
</details>

## What the results say

Word error rate (WER) with 95% confidence intervals. Lower is better.

| Model | English (240 recordings) | Spanish (150) | Hindi (150) | Median real-time factor* |
|---|---|---|---|---|
| tiny | 57.1% (32.7 to 86.2) | 35.5% (23.1 to 58.5) | 449% (370 to 535) | 0.045 |
| base | 13.9% (9.0 to 22.5) | 12.8% (11.0 to 14.6) | 187% (153 to 225) | 0.074 |
| small | 5.9% (5.0 to 6.7) | 6.0% (5.0 to 7.2) | 68.6% (59.6 to 79.8) | 0.238 |
| turbo | 4.4% (3.7 to 5.2) | 10.9% (3.2 to 24.6) | 34.7% (30.8 to 39.9) | 0.238 |

*Decoding time divided by audio length, for English on 4 CPU threads. 0.238 means 14 seconds for a minute of audio.

- **turbo is the most accurate model for English and Hindi**, at the same speed as small but with about 60% more memory.
- **Repetition loops matter as much as model size.** Two looping outputs out of 150 raise turbo's Spanish WER from 3.6% to 10.9%. tiny loops or runs far too long on 44% of the Hindi recordings, which is how WER exceeds 100%.
- **Names are the weak spot.** Small misses 17% of English names but 5% of all words.
- **Background voices hurt far more than steady noise.** At 0 dB SNR, babble adds 85 points of WER to small and pink noise adds 30.
- **No gender difference can be claimed.** Every English recording by a woman in the sample is much quieter than most by men (median -62 against -27 dBFS), so voice and recording level cannot be separated.

These figures use int8 weights and greedy decoding without OpenAI's retry logic. See [Limitations](#limitations).

## Pages

| Page | Question it answers |
|---|---|
| Start here | What is this project for, and what did it find? |
| Overview | How accurate is the selected model, and what does the evidence support? |
| Model evaluation | Which model is better, by how much, and at what cost? |
| Performance analysis | Does accuracy change with speaker group, length, speaking rate or numbers? |
| Transcript inspector | What exactly went wrong in this recording? With audio and word alignment |
| Error intelligence | Which error types, words and confusions dominate? |
| Audio quality lab | How good is the audio, does it relate to WER, and what does noise do? |
| Statistical insights | Findings, distributions, regression, outliers, assumptions |
| Dataset explorer | Which recordings and transcripts are behind the numbers? |
| Use your own dataset | How accurate is Whisper, or another system, on your own files? |
| Reports and exports | PDF, Excel and CSV |
| Methodology | How everything is calculated |

## Use your own dataset

Open **Use your own dataset** at the top of the menu. When it finishes, every analysis page shows your data. Choose several Whisper models to compare them on your recordings.

| You have | You get |
|---|---|
| Audio and transcripts | Whisper transcription, WER, CER, full error analysis |
| Transcripts and the output of another system | WER, CER, full error analysis, no audio needed |
| Audio only | Transcription and audio quality. **No accuracy**, because there is nothing to compare with |

Audio can be WAV, FLAC, MP3 or OGG. Transcripts come as CSV, TSV or Excel with any column names: you match the columns on the page. Each problem is listed with its row number. An optional group column (accent, speaker, device) becomes a comparison on the Performance page. On your own computer, files stay there.

Quiet recordings are amplified when you play them. The files, the measurements and the transcriptions are not changed.

The first transcription with a model downloads it from GitHub: tiny 116 MB, base 208 MB, small 639 MB, turbo 564 MB.

## Put it online for free

The application runs on [Streamlit Community Cloud](https://share.streamlit.io) without changes: sign in with GitHub, choose **Create app**, select this repository, branch `main` and file `app/main.py`, and choose Python 3.12 or 3.13 under **Advanced settings**.

An online copy behaves differently in three ways, because strangers share one small server:

- Each visitor's uploads and reviews go to a private temporary folder, which is deleted after they leave. The shipped results never change.
- Only tiny and base are offered for transcription, up to 10 minutes of audio at a time and one visitor at a time. Change this under `hosted` in `config/default.yaml`.
- The free service puts the application to sleep when nobody visits. The first visitor then wakes it with one click and waits a moment.

On another host, set the environment variable `ASR_HOSTED=1`.

## Dataset and licences

| Component | Source | Licence |
|---|---|---|
| FLEURS recordings and transcripts | Google Research, [arXiv:2205.12446](https://arxiv.org/abs/2205.12446) | CC BY 4.0 |
| Whisper models | OpenAI, converted by [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | MIT (Whisper), Apache 2.0 (sherpa-onnx) |
| English number and spelling tables | OpenAI Whisper repository | MIT, copy in `src/asr_analytics/vendor` |
| IBM Plex fonts | IBM | SIL OFL 1.1, copy in `app/static` |

`data/audio/fleurs` holds a sample of the FLEURS test split converted to FLAC. `data/audio/noise` holds copies to which this project added noise.

## Rebuild the data

Nothing here is needed to use the application. It proves that the results can be reproduced. The FLEURS archives are 1.6 to 2.3 GB per language, and the full run took about two hours on 4 CPU cores.

```powershell
# Close the application and rename data\asr_analytics.db first to start from nothing.
.venv\Scripts\activate
python -m asr_analytics.cli fetch-fleurs
python -m asr_analytics.cli download-model whisper-tiny-int8 whisper-base-int8 whisper-small-int8 whisper-turbo-int8
python -m asr_analytics.cli transcribe --models whisper-tiny-int8 whisper-base-int8 whisper-small-int8 whisper-turbo-int8
python -m asr_analytics.cli transcribe --models whisper-base-fp32 --language en
python -m asr_analytics.cli build-noise
python -m asr_analytics.cli transcribe --models whisper-base-int8 whisper-small-int8 --condition artificial
python -m asr_analytics.cli benchmark --models whisper-tiny-int8 whisper-base-int8 whisper-small-int8 whisper-turbo-int8
python -m asr_analytics.cli evaluate
```

Every step continues where it stopped. After changing a normalization or classification rule, run `evaluate --rebuild`. Settings are in `config/default.yaml`; put your changes into `config/local.yaml` (example included).

## Technology

Python, Streamlit, Plotly, pandas, SciPy, statsmodels, SQLite, sherpa-onnx (ONNX Runtime), ReportLab, openpyxl. No PyTorch, no ffmpeg, no server, no paid service.

```text
app/                 Streamlit interface: main.py, ui.py, one file per page in views/
src/asr_analytics/   Analysis library, usable without the interface
config/              Settings
data/                Database with all results, audio files
docs/                Methodology and architecture
tests/               Test suite
scripts/             Windows installation and tests
run_app.bat          Starts the application
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for modules and decisions, and [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for every definition.

## Tests

Double-click `scripts\run_tests.bat`, or run `python -m pytest`. The 155 tests cover normalization, alignment, metrics, taxonomy, audio, statistics, uploads, exports and every page. WER and CER are checked against an exhaustive search and against the independent jiwer library. Tests run on a copy of the database. One test transcribes real audio and is skipped until the base model is downloaded.

## Limitations

- FLEURS is read speech. Do not transfer the results to calls, meetings or spontaneous speech.
- FLEURS has no accent, speaker or device labels. The application makes no accent claims about it.
- This engine lacks the retry logic of OpenAI's package, so small models loop more often than they would there. The application reports WER with and without such outputs.
- Spanish and Hindi number words are not converted to digits, so "25" against "veinticinco" counts as an error.
- Error categories come from rules and have not been verified by hand. The inspector lets you review them.
- Languages written without spaces, such as Chinese or Japanese, are not supported, because WER needs words.

## Future improvements

- Add a dataset with accent labels.
- Detect loops during transcription and retry with other settings.
- Add word confidence and check how well it predicts errors.
- Verify a random sample of error categories by hand and report the agreement.
- Compare Whisper with a second model family.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Python 3.12 or newer was not found" | Install Python from python.org, then run `run_app.bat` again |
| Windows SmartScreen blocks the .bat file | Choose "More info", then "Run anyway", or use the manual installation |
| Installation stops with a network error | Run `scripts\setup_windows.bat` again. Finished downloads are reused |
| Port 8501 is in use | `.venv\Scripts\python -m streamlit run app\main.py --server.address localhost --server.port 8502` |
| `DLL load failed` when transcribing | Install the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| Transcription is slow | Choose base, or raise `num_threads` in `config/local.yaml` |
