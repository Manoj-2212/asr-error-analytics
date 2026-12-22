import streamlit as st
import ui

from asr_analytics import charts
from asr_analytics.insights import model_label, pct
from asr_analytics.languages import language_name

s = ui.page("Speech recognition error overview",
            "How many words the selected model got wrong, which kinds of mistakes it makes, and how the models compare.")
ui.require_results(s)

row = ui.compute("summarize", s.results, ["model"]).iloc[0]
top = s.errors["category"].value_counts()
ui.tiles([
    ("Recordings evaluated", f"{row.recordings:,}", f"{row.ref_words:,} reference words"),
    ("Word error rate", pct(row.wer), f"95% CI {pct(row.wer_low)} to {pct(row.wer_high)}. Mean per recording {pct(row.mean_wer)}"),
    ("Character error rate", pct(row.cer), f"95% CI {pct(row.cer_low)} to {pct(row.cer_high)}"),
    ("Word errors", f"{row.errors:,}", f"{row.subs:,} substituted, {row.dels:,} deleted, {row.ins:,} inserted"),
    ("Most common category", top.index[0] if len(top) else "None", f"{pct(top.iloc[0] / top.sum(), 0)} of errors" if len(top) else ""),
    ("Recordings without errors", pct(row.perfect_share, 0), f"{s.label}"),
])

st.subheader("Accuracy by model and language")
st.caption("Corpus word error rate with 95% bootstrap intervals. Lower is better. Axes differ between languages.")
summary = ui.compute("summarize", s.dataset_results, ["language", "model"])
ui.chart(charts.wer_by_model(summary), "ov_models")

left, right = st.columns([5, 4], gap="large")
with left:
    st.subheader("What the evidence says")
    ui.findings(ui.compute("generate", s.all_results[s.all_results["dataset"] == s.dataset],
                           s.all_errors[s.all_errors["dataset"] == s.dataset], s.model, s.language)[:6])
with right:
    st.subheader("Error categories")
    st.caption(f"{s.label}. Labels are assigned by rules, explained under Methodology.")
    if len(top):
        ui.chart(charts.ranked_bars(top.index, top.values, x_title="Word errors"), "ov_cat")
    speed = ui.compute("speed_table")
    if len(speed) and s.dataset == "FLEURS":
        st.subheader("Processing speed")
        st.caption(f"Median real-time factor: decoding time divided by audio length. Measured separately on an idle machine ({speed['machine'].iloc[0]}).")
        ui.chart(charts.ranked_bars([model_label(m) for m in speed["model"]], speed["rtf"], charts.AQUA, ".3f", "Real-time factor"), "ov_speed")

with st.expander("Table view: all models and languages"):
    ui.table(summary.assign(model=summary["model"].map(model_label), language=summary["language"].map(language_name))[
        ["language", "model", "recordings", "ref_words", "wer", "wer_low", "wer_high", "cer", "mean_wer", "median_wer", "perfect_share", "errors", "runaway"]],
        percent=("wer", "wer_low", "wer_high", "cer", "mean_wer", "median_wer", "perfect_share"),
        labels={"language": "Language", "model": "Model", "recordings": "Recordings", "ref_words": "Reference words", "wer": "WER",
                "wer_low": "CI low", "wer_high": "CI high", "cer": "CER", "mean_wer": "Mean WER", "median_wer": "Median WER",
                "perfect_share": "No errors", "errors": "Errors", "runaway": "Runaway outputs"})
