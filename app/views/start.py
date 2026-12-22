import html

import streamlit as st
import ui

from asr_analytics.errors import classify
from asr_analytics.insights import model_label, pct
from asr_analytics.languages import language_name
from asr_analytics.metrics import evaluate_pair

EXAMPLE = "fleurs-en_us-7546471028199266685"      # a real recording and the real output of Whisper small
EXAMPLE_MODEL = "whisper-small-int8"

st.title("Find out where speech recognition goes wrong")
st.markdown('<p class="lede">Phones, call centres and captioning tools turn speech into text, and they get words wrong. This project measures how often, '
            'shows which words, and compares models, so that a team can choose one based on evidence.</p>', unsafe_allow_html=True)

recordings, results, errors = ui.tables()
natural = results[(results["dataset"] == "FLEURS") & (results["condition"] == "natural")] if len(results) else results
example = natural[(natural["recording_id"] == EXAMPLE) & (natural["model"] == EXAMPLE_MODEL)] if len(natural) else natural

if len(example):
    row = example.iloc[0]
    st.subheader("One real mistake")
    st.markdown("A person read the first line aloud. Whisper wrote the second. Press play to hear it.")
    ui.play(row["audio_path"], "start")
    ev = evaluate_pair(row["reference"], row["hypothesis"], row["language"])
    ui.aligned_transcript(ev.ops, {r.op_index: r.category for r in classify(ev, row["reference"], row["language"])})
    st.markdown(f"That is {ev.errors} errors in {ev.ref_words} words, a **word error rate (WER)** of {pct(ev.wer, 0)}. The project does this for "
                f"{natural['recording_id'].nunique()} recordings in {natural['language'].nunique()} languages and looks for patterns.")


def answer(question: str, text: str, target: str, link: str) -> None:
    left, right = st.columns([4, 1], vertical_alignment="center")
    left.markdown(f'<div class="finding"><div class="h">{html.escape(question)}</div><div class="e">{html.escape(text)}</div></div>', unsafe_allow_html=True)
    right.page_link(f"views/{target}.py", label=link, icon=":material/arrow_forward:")


if len(natural):
    st.subheader("Questions it answers")
    summary = ui.compute("summarize", natural, ["language", "model"])
    english = summary[summary["language"] == "en"].sort_values("wer")
    if len(english) > 1:
        best, worst = english.iloc[0], english.iloc[-1]
        answer("Which model should we use?",
               f"In English, Whisper {model_label(best['model'])} makes {best['wer'] * 100:.1f} errors per 100 words and Whisper {model_label(worst['model'])} makes "
               f"{worst['wer'] * 100:.1f}. Larger models need more memory, and the difference between languages is large.", "models", "Compare models")
    shown = errors[(errors["dataset"] == "FLEURS") & (errors["condition"] == "natural") & (errors["language"] == "en") & (errors["model"] == EXAMPLE_MODEL)]
    if len(shown):
        top = shown["category"].value_counts(normalize=True)
        answer("Which mistakes does it make?",
               f"For Whisper {model_label(EXAMPLE_MODEL)} in {language_name('en')}, the most common kinds are {top.index[0].lower()} ({pct(top.iloc[0], 0)}) and "
               f"{top.index[1].lower()} ({pct(top.iloc[1], 0)}).", "error_intelligence", "See the errors")
    curve = ui.compute("noise_curve", results[results["dataset"] == "FLEURS"])
    if len(curve):
        c = curve[(curve["model"] == EXAMPLE_MODEL) & (curve["noise_type"] == "babble")].set_index("level")["wer"]
        if {"Original", "10 dB"} <= set(c.index):
            answer("When should we not trust it?",
                   f"With other voices in the background (10 dB quieter than the speaker), the error rate of Whisper {model_label(EXAMPLE_MODEL)} rises from "
                   f"{pct(c['Original'])} to {pct(c['10 dB'])}. The noise was added by this project as an experiment.", "audio_quality", "See the noise test")
elif recordings.empty:
    st.info("The database is empty. Add your own recordings below, or follow 'Rebuild the data' in the README.")

st.subheader("Try it on your own recordings")
st.markdown("Add audio files and a table with what was said in each one. Every page then shows your results instead of the built-in FLEURS dataset.")
if st.button("Use your own dataset", type="primary", icon=":material/upload_file:"):
    st.switch_page("views/upload.py")
