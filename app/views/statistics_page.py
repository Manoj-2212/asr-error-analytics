import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts, stats
from asr_analytics.analysis import FEATURE_LABELS
from asr_analytics.insights import model_label
from asr_analytics.languages import language_name

s = ui.page("Statistical insights", "Every conclusion with its sample size, uncertainty and the assumptions behind it.")
ui.require_results(s)
r = s.results
tab_find, tab_desc, tab_reg, tab_out, tab_assume = st.tabs(["Findings", "Descriptive statistics", "Regression", "Outliers", "Assumptions and limits"])

with tab_find:
    ui.findings(ui.compute("generate", s.all_results[s.all_results["dataset"] == s.dataset], s.all_errors[s.all_errors["dataset"] == s.dataset], s.model, s.language))
    st.caption("Sentences are generated from the computed results for the selected model and language. Inconclusive results are listed as such.")

with tab_desc:
    rows = [{"Model": model_label(m), **stats.describe(g["wer"])} for m, g in s.results_all_models.groupby("model", sort=False)]
    st.subheader(f"Recording WER in {language_name(s.language)}")
    ui.table(pd.DataFrame(rows), percent=("mean", "sd", "min", "q1", "median", "q3", "p90", "max", "zero_share"), decimals={"skewness": 2},
             labels={"n": "Recordings", "mean": "Mean", "sd": "SD", "min": "Min", "q1": "Q1", "median": "Median", "q3": "Q3", "p90": "90th pct",
                     "max": "Max", "skewness": "Skewness", "zero_share": "No errors"})
    st.markdown("WER is right-skewed with many zeros. The mean is pulled up by a few failures, which is why medians, rank tests and "
                "bootstrap intervals are used here rather than t-tests.")
    left, right = st.columns(2, gap="large")
    with left:
        ui.chart(charts.distribution(r), "st_wer")
    with right:
        ui.chart(charts.distribution(r, "cer", "CER"), "st_cer")

with tab_reg:
    st.subheader("Which factors matter when the others are held constant?")
    fit = ui.compute("error_rate_regression", r, ["duration_s", "words_per_s", "snr_db", "rms_dbfs"], ["gender", "has_digit"])
    if fit.empty:
        st.info("Not enough recordings, or not enough variation, for a regression with these factors.")
    else:
        def label(term: str) -> str:
            if term in FEATURE_LABELS:
                return f"{FEATURE_LABELS[term]}, per SD"
            column, _, level = term.partition(": ")
            return f"{ {'gender': 'Group', 'has_digit': 'Content'}.get(column, column)}: {level}"
        shown = fit.assign(label=fit["term"].map(label))
        reference = ", ".join(sorted(r[c].dropna().astype(str).min() for c in ("gender", "has_digit") if r[c].nunique() > 1))
        ui.chart(charts.rate_intervals(shown, "label", "rate_ratio", "Rate ratio (1 = no effect on WER)", count="n", fmt=".2f", reference=(1, "No effect")), "st_reg")
        clear = shown[(shown["ci_low"] > 1) | (shown["ci_high"] < 1)]
        for t in clear.itertuples():
            st.markdown(f"**{t.label}**: WER is multiplied by {t.rate_ratio:.2f} (95% CI {t.ci_low:.2f} to {t.ci_high:.2f}, {stats.format_p(t.p_value)}).")
        if clear.empty:
            st.markdown("No factor has an interval that excludes 1.")
        tangled = shown[shown["vif"] > 5]
        if len(tangled):
            st.warning("Cannot be separated in this sample, because they move together: " + ", ".join(tangled["label"])
                       + ". Their intervals are wide for that reason, not because the effect is known to be absent.")
        st.caption(f"Poisson regression of error counts with reference words as exposure and robust standard errors, n = {fit['n'].iloc[0]}. "
                   f"Pearson dispersion {fit.attrs.get('dispersion', float('nan')):.1f} (above 1: more spread than Poisson, which the robust errors allow for). "
                   f"Reference groups: {reference or 'none'}. Observational data: adjusted associations, not causes.")

with tab_out:
    out = ui.compute("outliers", r)
    st.subheader(f"{len(out)} recordings above the outlier fence" if len(out) else "No recording is an outlier")
    if len(out):
        st.caption(f"Fence: third quartile plus 1.5 times the interquartile range, here {out['fence'].iloc[0]:.0%} WER. Outliers stay in every figure; "
                   "look at them in the Transcript inspector before blaming the model.")
        ui.table(out[["recording_id", "wer", "errors", "ref_words", "snr_db", "runaway", "reference", "hypothesis"]], percent=("wer",), decimals={"snr_db": 0},
                 labels={"recording_id": "Recording", "wer": "WER", "errors": "Errors", "ref_words": "Words", "snr_db": "SNR (dB)", "runaway": "Runaway", "reference": "Reference", "hypothesis": "Output"})
        without = r[~r["recording_id"].isin(out["recording_id"])]
        st.markdown(f"Sensitivity check: corpus WER is {r['errors'].sum() / r['ref_words'].sum():.1%} with and "
                    f"{without['errors'].sum() / without['ref_words'].sum():.1%} without these recordings.")

with tab_assume:
    st.markdown("""
| Method | Used for | Assumes | Limit here |
|---|---|---|---|
| Percentile bootstrap over recordings | Intervals for corpus WER and CER | Recordings are independent | FLEURS hides speaker identity. Shared voices make intervals somewhat too narrow |
| Paired bootstrap, Wilcoxon signed-rank | Two models on the same recordings | Pairs are independent | The test uses recording WER, the interval uses pooled WER, so they can disagree at the margin |
| Friedman test | Several models at once | Recordings are independent blocks | Says that models differ, not which |
| Mann-Whitney, Kruskal-Wallis | Groups of recordings | Independent groups | Groups are observed, not randomized |
| Spearman correlation | Audio measurements and WER | A monotonic relation | Association only, false discovery rate controlled at 5% |
| Poisson regression, robust errors | Several factors together | Log-linear effects | Unmeasured factors such as accent remain |
| Wilson interval | Error rate of a word | Occurrences are independent | Slightly narrow when a word repeats in one recording |

**Multiple testing.** Model pairs use Holm correction and correlations use Benjamini-Hochberg. Group tests on the Performance page are uncorrected: treat them as exploratory.

**Generalization.** FLEURS is read speech from Wikipedia sentences. Results do not transfer to phone calls, meetings or spontaneous speech.
""")
