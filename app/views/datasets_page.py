import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts
from asr_analytics.datasets import FLEURS_CITATION
from asr_analytics.languages import language_name
from asr_analytics.uploads import remove

s = ui.page("Dataset explorer", "The recordings and reference transcripts behind every number.")
if s.dataset is None:
    ui.require_results(s)
base = s.all_recordings[s.all_recordings["dataset"] == s.dataset]
natural = base[base["condition"] == "natural"]
r = natural[natural["language"] == s.language]

if s.dataset == "FLEURS":
    st.markdown(f"**FLEURS** (Google Research): volunteers reading Wikipedia sentences. {FLEURS_CITATION}")
    st.caption("This project uses a random sample of the official test split: one recording per sentence, balanced by speaker gender where possible, "
               "up to 28 seconds. Audio is stored as FLAC at the original 16 kHz. Transcripts are unchanged.")
ui.tiles([
    ("Recordings", f"{len(r):,}", language_name(s.language)),
    ("Audio", f"{r['duration_s'].sum() / 60:.0f} min" if r["duration_s"].notna().any() else "None", ""),
    ("Reference words", f"{int(r['words'].sum()):,}", f"{r['words'].mean():.0f} per recording"),
    ("Without a transcript", f"{int(r['reference'].isna().sum())}", "Cannot be scored" if r["reference"].isna().any() else "All can be scored"),
    ("Artificial copies", f"{int((base['condition'] == 'artificial').sum())}", "Noise experiment, kept separate"),
])
a, b, c = st.columns([3, 2, 3])
text = a.text_input("Transcript contains")
groups = sorted(r["gender"].dropna().unique())
chosen = b.multiselect("Speaker group", groups) if groups else []
if r["duration_s"].notna().any() and r["duration_s"].min() < r["duration_s"].max():
    lo, hi = float(r["duration_s"].min()), float(r["duration_s"].max())
    span = c.slider("Duration (s)", lo, hi, (lo, hi), format="%.1f")
    r = r[r["duration_s"].between(*span)]
if text.strip():
    r = r[r["reference"].fillna("").str.contains(text.strip(), case=False, regex=False)]
if chosen:
    r = r[r["gender"].isin(chosen)]
st.caption(f"{len(r)} recordings match. Select a row to listen.")
event = ui.table(r[["recording_id", "reference", "gender", "duration_s", "words", "snr_db", "rms_dbfs", "sample_rate"]], height=360,
                 decimals={"duration_s": 1, "snr_db": 0, "rms_dbfs": 0}, on_select="rerun", selection_mode="single-row",
                 labels={"recording_id": "Recording", "reference": "Reference transcript", "gender": "Group", "duration_s": "Duration (s)", "words": "Words",
                         "snr_db": "SNR (dB)", "rms_dbfs": "Loudness (dBFS)", "sample_rate": "Rate (Hz)"})
if event.selection.rows and event.selection.rows[0] < len(r):
    row = r.iloc[event.selection.rows[0]]
    st.markdown(f"**{row['reference'] if pd.notna(row['reference']) else 'No reference transcript'}**")
    if pd.notna(row["audio_path"]):
        ui.play(row["audio_path"], "dataset")

if len(r) > 1 and r["duration_s"].notna().any():
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Recording length")
        ui.chart(charts.histogram(r["duration_s"], "Seconds"), "ds_len")
    with right:
        st.subheader("Reference length")
        ui.chart(charts.histogram(r["words"], "Words"), "ds_words")

if s.dataset != "FLEURS":
    with st.expander("Delete this dataset"):
        st.write("Removes its recordings, transcriptions and results, and the copies of the audio inside this project. Your original files are not touched.")
        if st.checkbox(f"Yes, delete '{s.dataset}'") and st.button("Delete dataset"):
            remove(s.dataset)
            st.rerun()
