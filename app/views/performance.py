import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts, stats
from asr_analytics.analysis import FEATURE_LABELS

s = ui.page("Performance analysis", "Does accuracy change with the speaker, the recording or the content? Groups are compared with intervals, effect sizes and tests.")
ui.require_results(s)
df = s.results.copy()

df["duration_group"] = pd.cut(df["duration_s"], [0, 6, 9, 12, 16, 1e9], labels=["Up to 6 s", "6 to 9 s", "9 to 12 s", "12 to 16 s", "Over 16 s"])
if df["words_per_s"].nunique() > 20:
    df["rate_group"] = pd.qcut(df["words_per_s"], 4, labels=["Slowest quarter", "Second", "Third", "Fastest quarter"])
options = {"Speaker gender" if s.dataset == "FLEURS" else "Group column": "gender", "Recording length": "duration_group",
           "Speaking rate": "rate_group", "Digits in the reference": "has_digit"}
options = {k: v for k, v in options.items() if v in df and df[v].nunique() > 1}
if not options:
    st.info("This dataset has no metadata with two or more groups.")
    st.stop()
choice = st.segmented_control("Compare by", list(options), default=list(options)[0]) or list(options)[0]
column = options[choice]
groups, test = ui.compute("compare_groups", df, column)
overall = df["errors"].sum() / df["ref_words"].sum()

left, right = st.columns([5, 4], gap="large")
with left:
    st.subheader(f"WER by {choice.lower()}")
    st.caption(f"{s.label}. Corpus WER with 95% bootstrap intervals.")
    ui.chart(charts.rate_intervals(groups.rename(columns={"wer": "error_rate"}), column, x_title="WER", count="n", fmt=".1%",
                                   reference=(overall, f"All {overall:.1%}")), "pe_groups")
with right:
    st.subheader("Is there a difference?")
    if test is None:
        st.markdown("Too few recordings per group for a test.")
    else:
        evidence = test["p_value"] < 0.05
        st.markdown(f"**{'The groups differ' if evidence else 'No clear difference'}.** {test['test']}: {stats.format_p(test['p_value'])}, "
                    f"{test['effect_name']} {test['effect']:.2f} ({test['effect_label']}), n = {test['n']}.")
        if test["difference"]:
            d, (a, b) = test["difference"], test["groups"]
            st.markdown(f"Corpus WER for {a} minus {b}: {100 * d.estimate:+.1f} points, 95% CI {100 * d.low:+.1f} to {100 * d.high:+.1f}.")
        st.markdown("The p-value says whether a difference is likely to be chance. The effect size says whether it is large enough to matter. "
                    "Groups were not randomly assigned, so other differences between them can explain the result.")
    mixed = ui.compute("confounders", df, column)
    if len(mixed):
        a, b = test["groups"] if test else ("the first group", "the second")
        st.markdown("**The groups also differ in their audio**, which can create or hide a WER difference:\n" + "\n".join(
            f"- {FEATURE_LABELS[m.feature]}: median {m.median_a:.1f} for {a}, {m.median_b:.1f} for {b} (Cliff's delta {m.delta:+.2f})"
            for m in mixed.head(3).itertuples()))
    if not groups["tested"].all():
        st.caption("Groups with fewer than 10 recordings are shown but left out of the test.")
    if column == "gender" and s.dataset == "FLEURS":
        st.caption("FLEURS does not identify speakers. Several recordings can come from one voice, so the real uncertainty is larger than shown.")
ui.table(groups, percent=("wer", "ci_low", "ci_high", "median_wer", "cer"),
         labels={column: choice, "n": "Recordings", "wer": "WER", "ci_low": "CI low", "ci_high": "CI high", "median_wer": "Median WER", "cer": "CER", "tested": "Tested"})

st.subheader("All models side by side")
st.caption("The same grouping for every model, to see whether the pattern is stable.")
wide = []
for model, g in s.results_all_models.assign(**{column: s.results_all_models["recording_id"].map(df.set_index("recording_id")[column])}).groupby("model", sort=False):
    t, _ = ui.compute("compare_groups", g, column)
    wide.append(t.set_index(column)["wer"].rename(charts.model_label(model)))
ui.table(pd.concat(wide, axis=1).reset_index().rename(columns={column: choice}), percent=tuple(w.name for w in wide))
