"""Entry point: streamlit run app/main.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "app"):       # works without installing the package
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import streamlit as st  # noqa: E402
import ui  # noqa: E402

st.set_page_config(page_title="ASR Error Analytics", page_icon=":material/graphic_eq:", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)
st.logo(str(ROOT / "app" / "static" / "logo.svg"), size="large")
ui.open_workspace()
V = "views"
st.navigation({
    "": [
        st.Page(f"{V}/start.py", title="Start here", icon=":material/home:", default=True),
        st.Page(f"{V}/upload.py", title="Use your own dataset", icon=":material/upload_file:"),
    ],
    "Results": [
        st.Page(f"{V}/overview.py", title="Overview", icon=":material/dashboard:"),
        st.Page(f"{V}/models.py", title="Model evaluation", icon=":material/compare_arrows:"),
        st.Page(f"{V}/performance.py", title="Performance analysis", icon=":material/groups:"),
    ],
    "Investigate": [
        st.Page(f"{V}/inspector.py", title="Transcript inspector", icon=":material/subject:"),
        st.Page(f"{V}/error_intelligence.py", title="Error intelligence", icon=":material/troubleshoot:"),
        st.Page(f"{V}/audio_quality.py", title="Audio quality lab", icon=":material/graphic_eq:"),
        st.Page(f"{V}/statistics_page.py", title="Statistical insights", icon=":material/query_stats:"),
    ],
    "Data": [
        st.Page(f"{V}/datasets_page.py", title="Dataset explorer", icon=":material/database:"),
        st.Page(f"{V}/reports_page.py", title="Reports and exports", icon=":material/download:"),
        st.Page(f"{V}/methodology.py", title="Methodology", icon=":material/menu_book:"),
    ],
}).run()
