import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts, stats
from asr_analytics.errors import CATEGORIES, SEVERITIES, TAXONOMY
from asr_analytics.insights import model_label, pct

s = ui.page("Error intelligence", "Which errors happen, on which words, and how much they matter.")
ui.require_results(s)
e = s.errors
if e.empty:
    st.success(f"{s.label} made no errors on this dataset.")
    st.stop()

severity = e["severity"].value_counts(normalize=True).reindex(SEVERITIES).fillna(0)
review = ui.compute("review_agreement")
ui.tiles([
    ("Word errors", f"{len(e):,}", s.label),
    ("Critical", pct(severity["critical"], 0), "Numbers, wrong script, loops, cut-off endings"),
    ("Major", pct(severity["major"], 0), "Names and content words"),
    ("Minor", pct(severity["minor"], 0), "Spelling, word endings, function words"),
    ("Manually verified", f"{review['n']}", f"Rules agreed on {pct(review['rate'], 0)} (95% CI {pct(review['low'], 0)} to {pct(review['high'], 0)})"
     if review["n"] else "None yet. Review errors in the Transcript inspector"),
])
tab_types, tab_words, tab_pairs, tab_where = st.tabs(["Categories", "Difficult words", "Confused words", "Where errors occur"])

with tab_types:
    left, right = st.columns([4, 5], gap="large")
    with left:
        st.subheader("Error categories")
        counts = e["category"].value_counts()
        ui.chart(charts.ranked_bars(counts.index, counts.values, hover=[TAXONOMY[c][2] for c in counts.index], x_title="Word errors"), "ei_cat")
    with right:
        st.subheader("How the mix changes with the model")
        st.caption("Share of each model's own errors. Totals differ, so compare columns by shape.")
        order = [m for m in s.models if m in set(s.errors_all_models["model"])]
        mix = pd.crosstab(s.errors_all_models["category"], s.errors_all_models["model"], normalize="columns")[order]
        mix = mix.reindex([c for c in CATEGORIES if c in mix.index]).rename(columns=model_label)
        ui.chart(charts.category_heatmap(mix), "ei_heat")
        v = stats.category_association(s.errors_all_models, "model")
        if v:
            st.caption(f"Cramér's V {v['cramers_v']:.2f} over {v['n']:,} errors (0: identical mix, 1: completely different).")
    with st.expander("Rules and severity of every category"):
        ui.table(pd.DataFrame([{"Category": k, "Applies to": a, "Severity": sev, "Rule": r} for k, (a, sev, r) in TAXONOMY.items()]))

with tab_words:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Are some kinds of word harder?")
        classes = ui.compute("word_class_rates", s.results, e)
        ui.chart(charts.rate_intervals(classes, "word_class", x_title="Share of these words missed"), "ei_class")
        st.caption("Missed means substituted or deleted. Classes overlap. Names are found by capital letters inside a sentence, so they are "
                   "not available for Hindi. Intervals treat words as independent and are slightly too narrow.")
    with right:
        st.subheader("Words missed most reliably")
        minimum = st.slider("Minimum occurrences in the references", 3, 30, 5)
        words = ui.compute("word_error_rates", s.results, e, minimum)
        hard = words[words["errors"] > 0].head(12)
        if hard.empty:
            st.info("No word reaches this many occurrences with an error.")
        else:
            ui.chart(charts.rate_intervals(hard, "word", x_title="Share of occurrences missed"), "ei_words")
        st.caption("Ranked by the lower end of the interval, so a word missed 1 of 1 times does not outrank one missed 30 of 40 times.")
    with st.expander("Table view: every word"):
        ui.table(words, percent=("error_rate", "ci_low", "ci_high"), labels={"word": "Word", "occurrences": "Occurrences", "errors": "Missed",
                 "error_rate": "Rate", "ci_low": "CI low", "ci_high": "CI high"})

with tab_pairs:
    st.subheader("Substitution pairs")
    pairs = ui.compute("confusion_pairs", e)
    only = st.toggle("Only pairs seen in two or more recordings", value=bool((pairs["recordings"] > 1).any()) if len(pairs) else False)
    shown = pairs[pairs["recordings"] > 1] if only else pairs
    ui.table(shown.drop(columns="language"), percent=("similarity",), height=420,
             labels={"ref_word": "Said", "hyp_word": "Written", "count": "Times", "recordings": "Recordings", "category": "Category", "similarity": "Letter similarity"})
    st.caption("A pair that repeats across recordings points to a systematic confusion. A single occurrence is only an example.")
    persistent = s.errors_all_models[s.errors_all_models["kind"] != "ins"].groupby(["recording_id", "ref_word"])["model"].nunique()
    n_models = s.errors_all_models["model"].nunique()
    if n_models > 1:
        stubborn = persistent[persistent == n_models].reset_index()["ref_word"].value_counts().rename_axis("Word").reset_index(name="Recordings")
        st.subheader("Words that every model misses")
        st.caption(f"Missed in the same recording by all {n_models} models. A larger model did not solve these, so check the reference, the audio or the spelling convention.")
        ui.table(stubborn, height=300)

with tab_where:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Position in the sentence")
        ui.chart(charts.position_profile(e), "ei_pos")
        st.caption("Substitutions and deletions only. An even spread is 10% per bar.")
    with right:
        st.subheader("Concentration of errors")
        ui.chart(charts.lorenz({s.model: s.results["errors"].to_numpy()}), "ei_lorenz")
        c = stats.concentration(s.results["errors"])
        st.caption(f"The worst 10% of recordings hold {pct(c['top10_share'], 0)} of all errors.")
