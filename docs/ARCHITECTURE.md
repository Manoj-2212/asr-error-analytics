# Architecture

## Data flow

```text
FLEURS archive ──> datasets.py ──> audio files + recordings table
Your upload    ──> uploads.py  ──┘            │
                                              ├─> quality.py   audio measurements
                                              ▼
                                   engine.py (Whisper) ──> transcriptions table
                                              ▼
              normalize.py ──> align.py ──> metrics.py ──> evaluations table
                                              ▼
                                         errors.py ──────> errors table
                                              ▼
                          analysis.py + stats.py + insights.py
                                 ▼                      ▼
                       charts.py + app/ (Streamlit)   reports.py (CSV, Excel, PDF)
```

## Modules in `src/asr_analytics`

| Module | Responsibility |
|---|---|
| `config.py` | Settings from `config/default.yaml`, your overrides, logging |
| `languages.py` | Script, function words and number words per language |
| `datasets.py` | FLEURS download, sampling and registration |
| `uploads.py` | Validation and registration of your files |
| `audio.py` | Reading, resampling, chunking, noise mixing |
| `quality.py` | Audio measurements |
| `engine.py` | Model download with checksum, Whisper inference |
| `normalize.py`, `align.py`, `metrics.py` | Scoring |
| `errors.py` | Error taxonomy |
| `stats.py` | Statistical methods, independent of the rest of the project |
| `analysis.py` | Tables used by pages, exports and reports |
| `insights.py` | Findings written from computed results |
| `charts.py` | Plotly figures |
| `reports.py` | Exports |
| `pipeline.py`, `cli.py` | Batch steps and their commands |
| `store.py` | SQLite access |

`app/main.py` starts the interface, `app/ui.py` holds shared parts and `app/views/` has one file per page.

## Main decisions

| Decision | Alternative | Reason |
|---|---|---|
| sherpa-onnx | openai-whisper with PyTorch, faster-whisper | One small Windows package, no PyTorch, no ffmpeg. Models come from GitHub with a fixed checksum. Cost: no word confidences and no fallback decoding. |
| SQLite | PostgreSQL, CSV files | One file, no server, and still real tables, keys and transactions |
| Results stored in the database | Computing on page load | Pages open quickly and the application works without any model |
| Own alignment code | jiwer | Error analysis needs control over ties. jiwer is used in the tests as an independent check. |
| Streamlit pages without calculations | Logic inside pages | Pages, Excel and PDF call the same functions, so their numbers cannot differ |
| Forced dark theme | Theme switch | Required for this project |

## Reliability

- Every transcription is saved when it finishes. Run the command again to continue after a stop.
- Models are checked by SHA-256 and unpacked in a temporary folder, so a broken download is never used.
- Uploaded files are stored under generated names. Uploaded names never become paths.
- Exports neutralize text that a spreadsheet would run as a formula.
- `run_app.bat` starts the application on `localhost` only, so other computers cannot reach it.
- On a public server each visitor gets a private temporary folder. Uploads and reviews go to a copy of the database in that folder, and the shipped results never change.
- Page data is cached and refreshed when the database file changes.
