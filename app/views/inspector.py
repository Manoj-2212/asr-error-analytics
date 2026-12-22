import pandas as pd
import streamlit as st
import ui

from asr_analytics.config import prepare_changes
from asr_analytics.errors import CATEGORIES, TAXONOMY, classify
from asr_analytics.insights import model_label, pct
from asr_analytics.metrics import evaluate_pair
from asr_analytics.store import connect, now, query

s = ui.page("Transcript inspector", "Compare what was said with what the model wrote, word by word, and listen to the recording.")
ui.require_results(s)

ORDERS = {"Highest WER": ("wer", False), "Most errors": ("errors", False), "Lowest WER": ("wer", True), "Longest": ("duration_s", False)}
a, b, c = st.columns([2, 3, 3])
order = a.selectbox("Sort by", list(ORDERS))
category = b.selectbox("Containing category", ["Any", *[c_ for c_ in CATEGORIES if c_ in set(s.errors["category"])]])
search = c.text_input("Containing text", placeholder="Word in the reference or the output")
view = s.results
if category != "Any":
    view = view[view["transcription_id"].isin(s.errors.loc[s.errors["category"] == category, "transcription_id"])]
if search.strip():
    needle = search.strip()
    view = view[view["reference"].str.contains(needle, case=False, regex=False) | view["hypothesis"].str.contains(needle, case=False, regex=False)]
if view.empty:
    st.info("No recording matches these filters.")
    st.stop()
view = view.sort_values(ORDERS[order][0], ascending=ORDERS[order][1])
labels = {r.recording_id: f"{pct(r.wer, 0)} WER, {r.errors} errors: {r.reference[:90]}" for r in view.itertuples()}
rid = st.selectbox(f"Recording ({len(view)} match)", list(labels), format_func=labels.get)
row = view[view["recording_id"] == rid].iloc[0]

ev = evaluate_pair(row.reference, row.hypothesis, row.language)
records = classify(ev, row.reference, row.language)
ui.tiles([
    ("WER", pct(ev.wer), f"{ev.errors} errors over {ev.ref_words} words"),
    ("CER", pct(ev.cer), f"{ev.char_edits} edits over {ev.ref_chars} characters"),
    ("Substituted / deleted / inserted", f"{ev.subs} / {ev.dels} / {ev.ins}", f"{ev.hits} words correct"),
    ("Duration", f"{row.duration_s:.1f} s" if row.duration_s == row.duration_s else "No audio", f"Speaker group: {row.gender}" if pd.notna(row.gender) else ""),
    ("Estimated SNR", f"{row.snr_db:.0f} dB" if row.snr_db == row.snr_db else "Not measurable", "Estimate from pauses"),
])
if pd.notna(row.audio_path):
    ui.play(row.audio_path, "inspector")
else:
    st.caption("This text-only dataset has no audio.")

ui.aligned_transcript(ev.ops, {r.op_index: r.category for r in records})
if row.runaway:
    st.warning("Decoder failure: this output repeats itself or is at least three times longer than the reference.")
left, right = st.columns(2, gap="large")
left.markdown("**Original reference**")
left.write(row.reference)
right.markdown(f"**Original output, {model_label(row.model)}**")
right.write(row.hypothesis or "(empty)")
st.caption("The aligned view shows normalized text, which is what WER is computed on.")

others = s.results_all_models[s.results_all_models["recording_id"] == rid]
if len(others) > 1:
    st.subheader("The same recording in every model")
    ui.table(others.assign(model=others["model"].map(model_label))[["model", "wer", "cer", "hypothesis"]], percent=("wer", "cer"),
             labels={"model": "Model", "wer": "WER", "cer": "CER", "hypothesis": "Output"})

if records:
    st.subheader("Word-level errors")
    saved = query("SELECT op_index, category FROM reviews WHERE transcription_id = ?", [int(row.transcription_id)]).set_index("op_index")["category"]
    ui.table(
        pd.DataFrame([{"Reference": r.ref_word, "Output": r.hyp_word, "Category": r.category, "Severity": r.severity,
                                         "Similarity": r.similarity, "Rule": r.rule, "Your review": saved.get(r.op_index)} for r in records]),
        percent=("Similarity",))
    with st.expander("Verify a category yourself"):
        st.caption("Categories are assigned by rules. Confirm or correct one here. Reviews are stored separately, never replace the automatic "
                   "label, and feed the agreement figure under Error intelligence.")
        with st.form("review", border=False):
            x, y = st.columns(2)
            pick = x.selectbox("Error", range(len(records)), format_func=lambda i: f"{records[i].ref_word or '(nothing)'} → {records[i].hyp_word or '(nothing)'}")
            verdict = y.selectbox("Correct category", ["Automatic label is right", *CATEGORIES])
            if st.form_submit_button("Save review"):
                rec = records[pick]
                final = rec.category if verdict == "Automatic label is right" else verdict
                prepare_changes()
                with connect() as con:
                    con.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                                (int(row.transcription_id), rec.op_index, rec.category, final, now()))
                st.toast("Review saved")
                st.rerun()
with st.expander("What the categories mean"):
    for name, (_, severity, rule) in TAXONOMY.items():
        st.markdown(f"**{name}** ({severity}): {rule}")
