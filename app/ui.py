"""Shared interface pieces: cached data, sidebar scope, tiles, tables and the aligned transcript."""
from __future__ import annotations

import html
import io
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import soundfile as sf
import streamlit as st

from asr_analytics import analysis, insights, stats
from asr_analytics.audio import AudioError, listening_copy, load_audio
from asr_analytics.charts import KIND_COLORS
from asr_analytics.config import hosted, path, use_workspace
from asr_analytics.datasets import resolve
from asr_analytics.insights import model_label
from asr_analytics.languages import language_name

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1320px;}
[data-testid="stSidebar"] {border-right: 1px solid #2a2d31;}
h1 {letter-spacing: -0.015em;} 
.lede {color: #a3a19c; font-size: 1.02rem; max-width: 72ch; margin: -0.4rem 0 1.4rem;}
.tiles {display: flex; flex-wrap: wrap; border: 1px solid #2a2d31;
        border-radius: 8px; background: #17191c; margin: 0.2rem 0 1.4rem; overflow: hidden;}
.tile {flex: 1 1 150px; padding: 1rem 1.05rem; box-shadow: 1px 1px 0 0 #2a2d31;}
.tile .k {color: #a3a19c; font-size: 0.86rem;} 
.tile .v {font-size: 1.75rem; font-weight: 600; line-height: 1.25; letter-spacing: -0.01em; overflow-wrap: anywhere;}
.tile .v.text {font-size: 1.15rem; line-height: 1.35; padding: 0.35rem 0;}
.tile .n {color: #a3a19c; font-size: 0.82rem; line-height: 1.35;}
.finding {padding: 0.95rem 0; border-top: 1px solid #2a2d31; max-width: 88ch;}
.finding .t {color: #a3a19c; font-size: 0.82rem;} .finding .h {font-weight: 600; font-size: 1.05rem; margin: 0.1rem 0;}
.finding .e {color: #c4c1bb; font-size: 0.92rem;} .finding .a {font-size: 0.92rem; margin-top: 0.25rem;}
.aligned {display: flex; flex-wrap: wrap; gap: 0.55rem 0.4rem; padding: 1.1rem; background: #17191c; border: 1px solid #2a2d31; border-radius: 8px; margin-bottom: 1.2rem;}
.pair {display: grid; grid-template-rows: auto auto auto; text-align: center; font-size: 1.02rem; line-height: 1.5;}
.pair span {padding: 0 0.35rem; border-radius: 4px; min-height: 1.55rem;}
.pair .tag {font-size: 0.72rem; color: #a3a19c; min-height: 1.1rem;}
.pair .hyp {color: #c4c1bb;} .pair .gap {color: #6d6b67;}
.pair.sub .hyp {background: rgba(210,142,5,.24); color: #fff; box-shadow: inset 0 -2px #d28e05;}
.pair.del .ref {background: rgba(226,77,139,.22); text-decoration: line-through; box-shadow: inset 0 -2px #e24d8b;}
.pair.ins .hyp {background: rgba(10,172,35,.22); color: #fff; box-shadow: inset 0 -2px #0aac23;}
.key {display: flex; flex-wrap: wrap; gap: 1.2rem; color: #a3a19c; font-size: 0.86rem; margin: 0.2rem 0 0.6rem;}
.key i {display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 0.4rem;}
</style>
"""


def is_hosted() -> bool:
    """True when the app is reached over the internet or a network instead of on the visitor's own computer."""
    host = urlparse(st.context.url or "").hostname
    return hosted() or host not in (None, "localhost", "127.0.0.1", "::1")


def open_workspace() -> None:
    """On a hosted copy, give each visitor a private folder. It is deleted when Streamlit discards their session."""
    if not is_hosted():
        use_workspace(None)
        return
    if "workspace" not in st.session_state:
        st.session_state["workspace"] = tempfile.TemporaryDirectory(prefix="asr_visitor_", ignore_cleanup_errors=True)
    use_workspace(Path(st.session_state["workspace"].name))


def _db_stamp() -> tuple:
    """Changes whenever the database file changes, which invalidates every cached table. The path keeps visitors apart."""
    p = path("database")
    if not p.exists():
        return (str(p), 0, 0)
    s = p.stat()
    return (str(p), s.st_mtime_ns, s.st_size)


@st.cache_data(show_spinner="Loading results", max_entries=6, ttl="1h")
def _tables(stamp: tuple) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return analysis.load_recordings(), analysis.load_results(), analysis.load_errors()


def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Recordings, scored results and word errors."""
    return _tables(_db_stamp())


@st.cache_data(show_spinner="Computing statistics", max_entries=300, ttl="1h")
def cached(name: str, stamp: tuple, *frames_and_args, **kwargs):
    func = getattr(analysis, name, None) or getattr(stats, name, None) or getattr(insights, name)
    return func(*frames_and_args, **kwargs)


def compute(name: str, *args, **kwargs):
    """Run an analysis function through the cache."""
    return cached(name, _db_stamp(), *args, **kwargs)


class Scope:
    """What the sidebar currently selects. `results` and `errors` hold natural recordings only."""

    def __init__(self):
        recordings, results, errors = tables()
        self.all_recordings, self.all_results, self.all_errors = recordings, results, errors
        names = sorted(recordings["dataset"].unique(), key=lambda d: (d != "FLEURS", d))
        with st.sidebar:
            if not names:
                self.dataset = None
                self.recordings = self.results = self.errors = pd.DataFrame()
                return
            self.dataset = _pick("Dataset", names)
            r = recordings[(recordings["dataset"] == self.dataset) & (recordings["condition"] == "natural")]
            langs = [x for x in ("en", "es", "hi") if x in set(r["language"])] + sorted(set(r["language"]) - {"en", "es", "hi"})
            self.language = _pick("Language", langs, language_name)
            d = results[(results["dataset"] == self.dataset) & (results["condition"] == "natural")]
            self.dataset_results = d
            self.recordings = r[r["language"] == self.language]
            self.results_all_models = d[d["language"] == self.language]
            self.models = analysis.model_order(self.results_all_models["model"])
            default = self.models.index("whisper-small-int8") if "whisper-small-int8" in self.models else 0
            self.model = _pick("Model", self.models, model_label, default) if self.models else None
        self.results = self.results_all_models[self.results_all_models["model"] == self.model]
        self.errors_all_models = errors[(errors["dataset"] == self.dataset) & (errors["condition"] == "natural")
                                        & (errors["language"] == self.language)]
        self.errors = self.errors_all_models[self.errors_all_models["model"] == self.model]

    @property
    def label(self) -> str:
        return f"{model_label(self.model)}, {language_name(self.language)}"


def _pick(label: str, options: list, fmt=str, default: int = 0):
    """Selectbox whose value survives page changes and a changed option list."""
    store = f"scope_{label}"
    saved = st.session_state.get(store)
    index = options.index(saved) if saved in options else default
    value = st.selectbox(label, options, index=index, format_func=fmt)
    st.session_state[store] = value
    return value


def page(title: str, lede: str) -> Scope:
    scope = Scope()
    st.title(title)
    st.markdown(f'<p class="lede">{html.escape(lede)}</p>', unsafe_allow_html=True)
    return scope


def require_results(scope: Scope) -> None:
    """Stop the page with directions when there is nothing scored to show."""
    if scope.dataset is None:
        st.info("The database is empty. Follow 'Rebuild the data' in the README, or add your own recordings under Use your own dataset.")
        st.stop()
    if scope.results.empty:
        st.info("This dataset has no scored transcriptions. WER and error analysis need reference transcripts. "
                "For audio-only uploads, see the Audio quality lab.")
        st.stop()


@st.cache_data(show_spinner=False, max_entries=30, ttl="1h")
def _louder(file: str, stamp: int) -> tuple[bytes, float]:
    samples, rate = load_audio(file)
    louder, gain = listening_copy(samples, rate)
    buffer = io.BytesIO()
    sf.write(buffer, louder, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue(), gain


def play(audio_path: str, key: str) -> None:
    """Audio player. Quiet recordings are amplified for listening only: the file itself never changes."""
    file = resolve(audio_path)
    if not file.exists():
        st.warning(f"The audio file is missing: {audio_path}")
        return
    try:
        data, gain = _louder(str(file), file.stat().st_mtime_ns)
    except AudioError as exc:
        st.error(str(exc))
        return
    slot = st.container()
    original = gain > 0 and st.toggle("Play at the original volume", key=f"original_{key}",
                                      help="Measurements and transcriptions always use the original recording.")
    if original:
        slot.audio(str(file))
        return
    slot.audio(data, format="audio/wav")
    if gain > 0:
        st.caption(f"Playback is amplified by {gain:.0f} dB to make the recording easier to hear. Background hiss gets louder too.")


def tiles(items: list[tuple[str, str, str]]) -> None:
    cells = "".join(f'<div class="tile"><div class="k">{html.escape(k)}</div>'
                    f'<div class="v{" text" if len(v) > 11 else ""}">{html.escape(v)}</div>'
                    f'<div class="n">{html.escape(n)}</div></div>' for k, v, n in items)
    st.markdown(f'<div class="tiles">{cells}</div>', unsafe_allow_html=True)


def chart(fig, key: str) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displayModeBar": False})


def findings(items: list) -> None:
    if not items:
        st.markdown("Too few recordings or errors to support a general statement. Look at the individual recordings instead.")
    for f in items:
        topic = f.topic if f.supported else f"{f.topic} (inconclusive)"
        action = f'<div class="a">{html.escape(f.action)}</div>' if f.action else ""
        st.markdown(f'<div class="finding"><div class="t">{html.escape(topic)}</div><div class="h">{html.escape(f.headline)}</div>'
                    f'<div class="e">{html.escape(f.evidence)}</div>{action}</div>', unsafe_allow_html=True)


KIND_KEY = ('<div class="key">' + "".join(f'<span><i style="background:{KIND_COLORS[k]}"></i>{n}</span>' for k, n in
            (("sub", "Substitution: a different word"), ("del", "Deletion: word missing from the output"),
             ("ins", "Insertion: word nobody said"))) + "</div>")


def aligned_transcript(ops: list, categories: dict[int, str]) -> None:
    """Reference on the first line, output on the second, one column per aligned word."""
    cells = []
    for k, op in enumerate(ops):
        ref = html.escape(op.ref) if op.ref else "&ndash;"
        hyp = html.escape(op.hyp) if op.hyp else "&ndash;"
        cells.append(f'<div class="pair {op.kind}" title="{html.escape(categories.get(k, "Correct"))}">'
                     f'<span class="ref{"" if op.ref else " gap"}">{ref}</span><span class="hyp{"" if op.hyp else " gap"}">{hyp}</span>'
                     f'<span class="tag">{html.escape(categories.get(k, ""))}</span></div>')
    st.markdown(KIND_KEY + f'<div class="aligned">{"".join(cells)}</div>', unsafe_allow_html=True)



def table(df: pd.DataFrame, percent: tuple = (), labels: dict | None = None, height: int | None = None, decimals: dict | None = None, **kwargs):
    """Data table. `percent` columns hold fractions and are shown as 12.3%."""
    df = df.copy()
    for c in df.columns:
        if c in percent:
            df[c] = df[c].astype(float) * 100
        elif not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), "")
    config = {c: st.column_config.NumberColumn((labels or {}).get(c, c), format="%.1f%%") for c in percent}
    config |= {c: st.column_config.NumberColumn((labels or {}).get(c, c), format=f"%.{d}f") for c, d in (decimals or {}).items()}
    config |= {c: st.column_config.Column(v) for c, v in (labels or {}).items() if c not in config}
    extra = {"height": height} if height else {}
    return st.dataframe(df, hide_index=True, width="stretch", column_config=config, **extra, **kwargs)
