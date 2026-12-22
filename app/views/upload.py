import pandas as pd
import streamlit as st
import ui

from asr_analytics import pipeline
from asr_analytics.config import load_config, prepare_changes
from asr_analytics.engine import BUSY, EngineError, download_model, is_downloaded
from asr_analytics.insights import model_label
from asr_analytics.languages import LANGUAGES, language_name
from asr_analytics.store import query
from asr_analytics.uploads import (
    PREFIX,
    UploadError,
    check_audio,
    dataset_name,
    guess_mapping,
    read_table,
    register,
    validate_rows,
)

HOSTED = ui.is_hosted()
LIMITS = load_config()["hosted"]
MODELS = LIMITS["models"] if HOSTED else list(load_config()["models"])


def model_name(m: str) -> str:
    return model_label(m) + ("" if is_downloaded(m) else " (will be downloaded)")


def run_models(models: list[str], dataset: str, before=lambda: None) -> list[str]:
    """Download what is missing, call `before`, then transcribe. Visitors of a hosted copy take turns."""
    waiting = st.empty()
    while not BUSY.acquire(timeout=1):       # updating the page stops this loop when the visitor has left
        waiting.info("Another transcription is running. Yours starts when it is finished.")
    try:
        waiting.empty()
        fetch(models)
        before()
        return transcribe(models, dataset)
    finally:
        BUSY.release()


def fetch(models: list[str]) -> None:
    """Download missing models first, so that a failed download never leaves a dataset without results."""
    for m in models:
        bar = st.progress(0.0, f"{model_label(m)}: checking the model")
        download_model(m, lambda p, m=m, bar=bar: bar.progress(p, f"{model_label(m)}: downloading, {p:.0%}"))
        bar.empty()


def transcribe(models: list[str], dataset: str) -> list[str]:
    """Run the chosen models one after another and score the result. Returns messages about failed files."""
    failures = []
    for m in models:
        bar = st.progress(0.0, f"{model_label(m)}: starting")
        _, failed = pipeline.transcribe_pending(
            m, dataset, num_threads=LIMITS["num_threads"] if HOSTED else None, progress=lambda i, n, _, m=m, bar=bar: bar.progress(i / n, f"{model_label(m)}: transcribed {i} of {n}. Finished files are already saved."))
        failures += [f"{model_label(m)}: {f}" for f in failed]
    pipeline.evaluate_all()
    return failures


def show_done(dataset: str, language: str, scored: bool) -> None:
    """Select the dataset everywhere and link to the pages that can show it."""
    st.session_state["scope_Dataset"], st.session_state["scope_Language"] = dataset, language
    if not scored:
        st.success("Transcription finished. No accuracy was calculated, because this dataset has no transcripts.")
        st.page_link("views/audio_quality.py", label="Read the text and see the audio quality", icon=":material/graphic_eq:")
        return
    st.success("Finished. Every page now shows your dataset. Switch back at any time with Dataset in the sidebar.")
    for target, label, icon in (("overview", "See how accurate it was", "dashboard"), ("inspector", "See every mistake, word by word", "subject"),
                                ("models", "Compare models", "compare_arrows"), ("reports_page", "Download a report", "download")):
        st.page_link(f"views/{target}.py", label=label, icon=f":material/{icon}:")


st.title("Use your own dataset")
st.markdown('<p class="lede">Add your recordings and what was said in them. The app transcribes the audio, finds the mistakes and shows your results on every page. '
            + ("Your files go to the server that runs this page. Other visitors cannot see them, and they are deleted after you leave. "
               "Please do not upload confidential recordings." if HOSTED else "Files stay on this computer.") + "</p>", unsafe_allow_html=True)
if HOSTED:
    st.caption(f"This online copy offers the two smallest Whisper models and up to {LIMITS['max_total_minutes']} minutes of audio at a time. "
               "The version you install on your own computer has every model and no such limit.")

own = query("SELECT dataset, language, COUNT(*) AS n, COUNT(audio_path) AS audio, COUNT(reference) AS refs FROM recordings "
            "WHERE dataset LIKE ? GROUP BY dataset, language ORDER BY dataset", [PREFIX + "%"])
if len(own):
    with st.expander(f"Your datasets ({len(own)}): open one or add another model"):
        pick = st.selectbox("Dataset", range(len(own)), format_func=lambda i: f"{own['dataset'][i].removeprefix(PREFIX)}, {language_name(own['language'][i])}, {own['n'][i]} rows")
        entry = own.iloc[pick]
        if st.button("Open"):
            st.session_state["scope_Dataset"], st.session_state["scope_Language"] = entry["dataset"], entry["language"]
            st.switch_page("views/overview.py" if entry["refs"] else "views/audio_quality.py")
        finished = set(query("SELECT DISTINCT model FROM transcriptions JOIN recordings USING (recording_id) WHERE dataset = ?", [entry["dataset"]])["model"])
        left = [m for m in MODELS if m not in finished]
        if entry["audio"] and left:
            extra = st.multiselect("Models to add", left, format_func=model_name)
            if extra and st.button("Transcribe with these models"):
                try:
                    problems = run_models(extra, entry["dataset"])
                except EngineError as exc:
                    st.error(str(exc))
                    st.stop()
                for p in problems:
                    st.warning(p)
                show_done(entry["dataset"], entry["language"], bool(entry["refs"]))
        st.caption("To delete a dataset, open it and go to Dataset explorer.")

MODES = {
    "Audio and transcripts": ("scored", "Whisper transcribes your audio and the result is scored against your transcripts: WER, CER and full error analysis."),
    "Transcripts and existing output": ("text_only", "No audio needed. Scores text that some system already produced against your transcripts."),
    "Audio only": ("audio_only", "Whisper transcribes the audio and its quality is measured. Accuracy cannot be calculated: without a transcript of what was "
                   "really said there is nothing to compare with."),
}
choice = st.radio("What do you have?", list(MODES), captions=[MODES[m][1] for m in MODES])
mode = MODES[choice][0]
a, b = st.columns(2)
name = a.text_input("Dataset name", "My dataset")
language = b.selectbox("Language spoken", list(LANGUAGES), format_func=language_name)
if language not in ("en", "es", "hi"):
    st.caption("For this language, function words and number words are not listed, so those error categories only detect digits.")

files, table_file = [], None
if mode != "text_only":
    files = st.file_uploader("Audio files", type=["wav", "flac", "mp3", "ogg"], accept_multiple_files=True,
                             max_upload_size=LIMITS["max_file_mb"] if HOSTED else None) or []
if mode != "audio_only":
    table_file = st.file_uploader("Transcript table (.csv, .tsv or .xlsx)", type=["csv", "tsv", "xlsx"],
                                  help="One row per recording. Column names are up to you: you match them in the next step.")
    example = "file,transcript,accent\nclip01.wav,the meeting starts at nine,Indian English\n" if mode == "scored" else \
        "reference,hypothesis\nthe meeting starts at nine,the meeting starts at night\n"
    st.caption("The table needs one row per recording: " + ("the audio file name and what was said in it." if mode == "scored" else "what was said and what the system wrote."))
    st.download_button("Download an example table", example, f"example_{mode}.csv", "text/csv")

rows, issues, audio = None, [], {}
try:
    names = [f.name for f in files]
    if len(set(names)) < len(names):
        raise UploadError("Two audio files have the same name. Rename one of them.")
    for f in files:
        measured, issue = check_audio(f.name, f.getvalue())
        if issue:
            issues.append(issue)
        else:
            audio[f.name] = (f.getvalue(), measured)
    if table_file is not None:
        table = read_table(table_file.getvalue(), table_file.name)
        st.subheader("Match the columns")
        st.dataframe(table.head(5), hide_index=True, width="stretch")
        guess = guess_mapping(list(table.columns))
        fields = {"scored": [("file", "Audio file name"), ("reference", "Reference transcript"), ("group", "Group (optional: accent, device ...)")],
                  "text_only": [("reference", "Reference transcript"), ("hypothesis", "System output"), ("group", "Group (optional)")]}[mode]
        mapping = {}
        for column, (field, title) in zip(st.columns(len(fields)), fields):
            options = [None, *table.columns]
            mapping[field] = column.selectbox(title, options, index=options.index(guess.get(field)), format_func=lambda c: c or "Not chosen", key=f"map_{field}")
        if mode == "text_only" or audio:
            rows, found = validate_rows(table, mapping, list(audio), language, mode)
            issues += found
    elif mode == "audio_only" and audio:
        rows = pd.DataFrame([{"row": i, "audio": n, "reference": None, "hypothesis": "", "group": None} for i, n in enumerate(audio)])
except UploadError as exc:
    st.error(str(exc))
    st.stop()

if issues:
    errors = sum(i.level == "error" for i in issues)
    with st.expander(f"Checks: {errors} skipped, {len(issues) - errors} noted", expanded=errors > 0):
        ui.table(pd.DataFrame([{"Where": i.row, "Result": "Skipped" if i.level == "error" else "Note", "Reason": i.message} for i in issues]))
if rows is None:
    st.info({"scored": "Add audio files and a transcript table to continue.", "text_only": "Add a table to continue.",
             "audio_only": "Add audio files to continue."}[mode])
    st.stop()
if rows.empty:
    st.error("No usable row is left. Fix the problems listed above and upload again.")
    st.stop()

st.subheader("Run")
if mode == "text_only":
    system = st.text_input("Name of the system that produced the output", "External system")
    st.markdown(f"**{len(rows)} rows** are ready to be scored.")
else:
    models = st.multiselect("Whisper models", MODELS, ["whisper-base-int8"], format_func=model_name,
                            help="Choose two or more to compare them on your recordings. Larger models are more accurate and slower.")
    seconds = sum(audio[n][1]["duration_s"] for n in rows["audio"])
    st.markdown(f"**{len(rows)} recordings**, {seconds / 60:.1f} minutes of audio, are ready."
                + ("" if mode == "scored" else " **No accuracy will be reported.**"))
    if HOSTED and seconds > LIMITS["max_total_minutes"] * 60:
        st.error(f"This online copy accepts up to {LIMITS['max_total_minutes']} minutes of audio at a time. Remove some files.")
        st.stop()
if st.button("Start", type="primary"):
    try:
        if mode == "text_only" and not system.strip():
            raise UploadError("Enter the name of the system.")
        if mode != "text_only" and not models:
            raise UploadError("Choose at least one Whisper model.")
        prepare_changes()
        dataset = dataset_name(name)
        if mode == "text_only":
            register(dataset, rows, language, system=system.strip())
            pipeline.evaluate_all()
            failures = []
        else:
            failures = run_models(models, dataset, before=lambda: register(dataset, rows, language, audio))
    except (UploadError, EngineError) as exc:
        st.error(str(exc))
        st.stop()
    for f in failures:
        st.warning(f)
    show_done(dataset, language, mode != "audio_only")
