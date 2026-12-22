import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts, stats
from asr_analytics.analysis import model_config, shared_recordings
from asr_analytics.engine import model_disk_mb, model_spec
from asr_analytics.insights import model_label
from asr_analytics.languages import language_name

s = ui.page("Model evaluation", "Every model hears the same recordings and is scored against the same transcripts, so differences are paired.")
ui.require_results(s)

df = shared_recordings(s.results_all_models)
if df.empty:
    st.info("The models in this dataset share no recordings, so they cannot be compared fairly.")
    st.stop()
summary = ui.compute("summarize", df, ["model"])
n = df["recording_id"].nunique()
st.subheader(f"{language_name(s.language)}: {n} shared recordings")
view = summary.assign(label=summary["model"].map(model_label), ci=[f"{a:.1%} to {b:.1%}" for a, b in zip(summary["wer_low"], summary["wer_high"])])
ui.table(view[["label", "wer", "ci", "cer", "median_wer", "perfect_share", "subs", "dels", "ins", "runaway", "wer_no_runaway"]],
         percent=("wer", "cer", "median_wer", "perfect_share", "wer_no_runaway"),
         labels={"label": "Model", "wer": "WER", "ci": "95% CI", "cer": "CER", "median_wer": "Median WER",
                 "perfect_share": "No errors", "subs": "Substituted", "dels": "Deleted", "ins": "Inserted", "runaway": "Runaway outputs", "wer_no_runaway": "WER without them"})
if summary["runaway"].sum():
    st.caption("A runaway output repeats itself or is at least three times too long. How long it grows depends on the decoder's token limit, "
               "so for models with many of them, WER without runaways is the steadier figure.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Distribution of recording WER")
    st.caption("Averages hide the spread: many recordings are near zero and a few are very poor.")
    ui.chart(charts.distribution(df), "mo_dist")
with right:
    st.subheader("How the errors are made up")
    st.caption("Errors per reference word. The three parts add up to WER.")
    ui.chart(charts.error_mix(summary, share=False), "mo_mix")
    speed = ui.compute("speed_table")
    if len(speed) and s.dataset == "FLEURS":
        st.subheader("Speed against accuracy")
        merged = summary.drop(columns="rtf").merge(speed[["model", "rtf"]], on="model")
        st.caption("Median speed was measured on English recordings on an idle machine; accuracy is for the selected language.")
        ui.chart(charts.speed_accuracy(merged), "mo_speed")

if df["model"].nunique() > 1:
    st.subheader("Are the differences real?")
    pairs, omnibus = ui.compute("compare_models", df)
    if omnibus:
        st.markdown(f"Friedman test over {omnibus['models']} models: chi-squared {omnibus['chi2']:.1f}, {stats.format_p(omnibus['p_value'])}, "
                    f"Kendall's W {omnibus['kendalls_w']:.2f} (0 means models rank randomly, 1 means the same order on every recording).")
    out = pd.DataFrame({
        "Comparison": pairs["model_a"].map(model_label) + " vs " + pairs["model_b"].map(model_label),
        "WER difference": pairs["difference"], "CI low": pairs["ci_low"], "CI high": pairs["ci_high"],
        "First better": pairs["a_better"], "Second better": pairs["b_better"], "Tied": pairs["ties"],
        "Rank-biserial": pairs["rank_biserial"], "Adjusted p": pairs["p_holm"].map(lambda p: stats.format_p(p).replace("p = ", "").replace("p ", "")),
        "Verdict": ["Second is better" if a > 0 else "First is better" if b < 0 else "No clear difference"
                    for a, b in zip(pairs["ci_low"], pairs["ci_high"])]})
    ui.table(out, percent=("WER difference", "CI low", "CI high", "First better", "Second better", "Tied"), decimals={"Rank-biserial": 2})
    st.caption("Positive difference: the first model makes more errors. Intervals come from a paired bootstrap over recordings; "
               "p-values from Wilcoxon signed-rank tests with Holm correction. The verdict follows the interval.")

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Effect of text normalization")
    st.caption("The same transcripts scored three ways. The gap is formatting, not recognition.")
    ui.chart(charts.slope_normalization(ui.compute("normalization_effect", df)), "mo_norm")
with right:
    if len(speed) and s.dataset == "FLEURS":
        st.subheader("Resource requirements")
        rows = []
        for r in speed.itertuples():
            rows.append({"Model": model_label(r.model), "Parameters (M)": model_spec(r.model)["params_m"], "Real-time factor": r.rtf, "All audio pooled": r.rtf_pooled,
                         "Seconds per minute of audio": r.rtf * 60, "Load time (s)": r.load_seconds, "Memory (MB)": r.memory_mb,
                         "Disk (MB)": model_disk_mb(r.model)})
        ui.table(pd.DataFrame(rows), decimals={"Real-time factor": 3, "All audio pooled": 3, "Seconds per minute of audio": 1, "Load time (s)": 1, "Memory (MB)": 0, "Disk (MB)": 0})
        st.caption(f"{speed['recordings'].iloc[0]} recordings, {speed['repetitions'].iloc[0]} repetitions, {speed['machine'].iloc[0]}. "
                   "The first factor is the median recording; the pooled one also contains runaway outputs, which take longer. Your computer will differ: run `python -m asr_analytics.cli benchmark` to measure it. Disk size appears for downloaded models.")
with st.expander("Model configurations"):
    st.dataframe(model_config(s.results_all_models).astype(str), hide_index=True, width="stretch")
