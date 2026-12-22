import re

import streamlit as st
import ui

from asr_analytics import reports
from asr_analytics.languages import language_name

s = ui.page("Reports and exports", "Files built from the same stored results as the pages you just read.")
ui.require_results(s)
stem = re.sub(r"\W+", "_", s.dataset.lower()).strip("_")
natural_errors = s.all_errors[(s.all_errors["dataset"] == s.dataset) & (s.all_errors["condition"] == "natural")]


@st.cache_data(show_spinner="Building the file", max_entries=6, ttl="1h")
def build(kind: str, stamp: tuple, dataset: str, model: str, language: str) -> bytes:
    if kind == "pdf":
        return reports.to_pdf(s.dataset_results, natural_errors, s.all_results[s.all_results["dataset"] == dataset], model, language)
    return reports.to_excel(s.dataset_results, natural_errors)


def offer(kind: str, title: str, text: str, mime: str) -> None:
    st.subheader(title)
    st.write(text)
    if st.button(f"Prepare {title}", key=f"prepare_{kind}"):
        st.session_state[f"ready_{kind}"] = (s.dataset, s.model, s.language)
    if st.session_state.get(f"ready_{kind}") == (s.dataset, s.model, s.language):
        st.download_button(f"Download {title}", build(kind, ui._db_stamp(), s.dataset, s.model, s.language),
                           f"asr_{stem}_{s.language}.{kind}" if kind == "pdf" else f"asr_{stem}.{kind}", mime, type="primary", key=f"dl_{kind}")


left, right = st.columns(2, gap="large")
with left:
    offer("pdf", "PDF report", f"Method, dataset, metrics, findings, limitations and model configuration, with detail for {s.label}.", "application/pdf")
with right:
    offer("xlsx", "Excel workbook", "All models and languages: summary, model comparison, every recording, every word error, taxonomy and configurations.",
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

st.subheader("CSV files")
st.caption(f"{s.label} only.")
a, b, c = st.columns(3)
a.download_button("Recordings with metrics", reports.to_csv(reports.recordings_table(s.results)), f"recordings_{s.language}_{s.model}.csv", "text/csv", width="stretch")
b.download_button("Word errors", reports.to_csv(reports.errors_table(s.errors)), f"errors_{s.language}_{s.model}.csv", "text/csv", width="stretch")
c.download_button(f"Model comparison, {language_name(s.language)}", reports.to_csv(ui.compute("summarize", s.results_all_models, ["model"])),
                  f"models_{s.language}.csv", "text/csv", width="stretch")
