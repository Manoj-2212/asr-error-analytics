import streamlit as st

from asr_analytics.config import ROOT

st.title("Methodology")
names = {"How results are calculated": "METHODOLOGY.md", "Architecture": "ARCHITECTURE.md"}
for tab, file in zip(st.tabs(list(names)), names.values()):
    with tab:
        text = (ROOT / "docs" / file).read_text(encoding="utf-8")
        st.markdown(text.split("\n", 1)[1] if text.startswith("# ") else text)
