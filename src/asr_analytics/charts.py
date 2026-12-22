"""Plotly charts. Colours follow the entity (a model keeps its colour everywhere) and were checked
for colour-vision deficiency on the app's dark surface."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .insights import model_label
from .languages import language_name
from .stats import concentration

SURFACE, INK, MUTED, GRID = "#17191c", "#eceae6", "#a3a19c", "#2a2d31"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef"
MODEL_COLORS = {"whisper-tiny-int8": BLUE, "whisper-base-int8": ORANGE, "whisper-small-int8": AQUA,
                "whisper-turbo-int8": VIOLET, "whisper-base-fp32": MAGENTA}
KIND_COLORS = {"sub": YELLOW, "del": MAGENTA, "ins": GREEN}
KIND_NAMES = {"sub": "Substitutions", "del": "Deletions", "ins": "Insertions"}
SEQUENTIAL = [[0, "#1c2733"], [0.35, "#1757ac"], [0.7, "#338ced"], [1, "#b6d5f8"]]
LABELLED = [[0, "#1c2733"], [0.5, "#1757ac"], [1, "#257de0"]]      # stays dark enough for white labels
FONT = "Plex, 'Plex Devanagari', 'Segoe UI', sans-serif"


def model_color(model: str) -> str:
    return MODEL_COLORS.get(model, YELLOW)


def style(fig: go.Figure, height: int = 340, legend: bool = True, **layout) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, size=13, color=MUTED), margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
                      hoverlabel=dict(bgcolor="#23262a", bordercolor=GRID, font=dict(family=FONT, color=INK, size=13)),
                      showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, xanchor="left",
                                                     font=dict(color=INK), title_text=""), bargap=0.35)
    fig.update_xaxes(title_font_size=13, gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, title_standoff=8)
    fig.update_yaxes(title_font_size=13, gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True, title_standoff=8)
    return fig.update_layout(**layout)


def reference_line(fig: go.Figure, value: float, text: str, axis: str = "x", **kwargs) -> None:
    line = dict(color=MUTED, width=1.5, dash="6px,4px")
    if axis == "x":
        fig.add_vline(x=value, line=line, **kwargs)
        fig.add_annotation(x=value, y=1, yref="paper", yanchor="bottom", showarrow=False, text=text, font=dict(color=INK, size=12))
    else:
        fig.add_hline(y=value, line=line, annotation_text=text, annotation_position="top right",
                      annotation_font_color=INK, **kwargs)


def wer_by_model(summary: pd.DataFrame, metric: str = "wer") -> go.Figure:
    """Dots with 95% intervals, one row per model, one panel per language."""
    languages = list(dict.fromkeys(summary["language"]))
    fig = make_subplots(1, len(languages), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[language_name(x) for x in languages])
    for c, lang in enumerate(languages, 1):
        for r in summary[summary["language"] == lang].itertuples():
            value, low, high = getattr(r, metric), getattr(r, metric + "_low"), getattr(r, metric + "_high")
            fig.add_trace(go.Scatter(
                x=[value], y=[model_label(r.model)], mode="markers+text", cliponaxis=False, text=[f"{value:.1%}"], textposition="top center",
                textfont=dict(color=INK, size=13), marker=dict(size=11, color=model_color(r.model)), showlegend=False,
                error_x=dict(type="data", symmetric=False, array=[high - value], arrayminus=[value - low], width=0,
                             thickness=2, color=model_color(r.model)),
                hovertemplate=f"{model_label(r.model)}, {language_name(lang)}<br>{metric.upper()} {value:.1%}"
                              f"<br>95% CI {low:.1%} to {high:.1%}<br>{r.recordings} recordings<extra></extra>"), 1, c)
        fig.update_xaxes(tickformat=".0%", rangemode="tozero", row=1, col=c)
    fig.update_yaxes(showgrid=False, tickfont=dict(color=INK))
    order = [model_label(m) for m in dict.fromkeys(summary["model"])]
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], range=[-0.5, len(order) - 0.15])
    fig.update_annotations(font=dict(color=INK, size=14))
    return style(fig, 90 + 52 * len(order), legend=False, margin=dict(l=8, r=16, t=36, b=8))


def error_mix(summary: pd.DataFrame, share: bool = True) -> go.Figure:
    """Substitutions, deletions and insertions per model, as rates per reference word or shares."""
    fig = go.Figure()
    base = summary["errors"] if share else summary["ref_words"]
    labels = [model_label(m) for m in summary["model"]]
    for kind, col in (("sub", "subs"), ("del", "dels"), ("ins", "ins")):
        v = summary[col] / base
        fig.add_bar(y=labels, x=v, orientation="h", name=KIND_NAMES[kind],
                    marker=dict(color=KIND_COLORS[kind], line=dict(color=SURFACE, width=2)), customdata=summary[col],
                    hovertemplate="%{y}<br>" + KIND_NAMES[kind] + ": %{x:.1%}<br>%{customdata:,} errors<extra></extra>")
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    fig.update_xaxes(tickformat=".0%", title="Share of errors" if share else "Errors as a share of reference words")
    return style(fig, 100 + 42 * len(labels))


def ranked_bars(labels, values, color: str = BLUE, fmt: str = ",", x_title: str = "", hover: list | None = None) -> go.Figure:
    labels, values = list(labels), list(values)
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker=dict(color=color, cornerradius=4), text=[format(v, fmt) for v in values],
        textposition="outside", cliponaxis=False, textfont=dict(color=INK), customdata=hover or [""] * len(labels),
        hovertemplate="%{y}: %{x:" + fmt + "}<br>%{customdata}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    fig.update_xaxes(title=x_title, tickformat=fmt, range=[0, max(values, default=1) * 1.14 or 1])
    if fmt == "," and max(values, default=0) <= 5:
        fig.update_xaxes(dtick=1)
    return style(fig, 60 + 32 * len(labels), legend=False)


def rate_intervals(df: pd.DataFrame, label: str, value: str = "error_rate", x_title: str = "", color: str = BLUE,
                   count: str = "occurrences", fmt: str = ".0%", reference: tuple[float, str] | None = None) -> go.Figure:
    """Estimates with confidence intervals, one row per item."""
    fig = go.Figure(go.Scatter(
        x=df[value], y=df[label].astype(str), mode="markers", marker=dict(size=10, color=color),
        error_x=dict(type="data", symmetric=False, array=df["ci_high"] - df[value], arrayminus=df[value] - df["ci_low"],
                     thickness=2, width=0, color=color),
        customdata=np.stack([df["ci_low"], df["ci_high"], df[count]], axis=-1),
        hovertemplate="%{y}: %{x:" + fmt + "}<br>95% CI %{customdata[0]:" + fmt + "} to %{customdata[1]:" + fmt +
                      "}<br>n = %{customdata[2]:,.0f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK), type="category")
    fig.update_xaxes(title=x_title, tickformat=fmt)
    if reference:
        reference_line(fig, *reference)
    return style(fig, 90 + 34 * len(df), legend=False, margin=dict(l=8, r=16, t=30, b=8))


def distribution(df: pd.DataFrame, column: str = "wer", label: str = "WER", cap: float = 1.5) -> go.Figure:
    """Histogram per model on a shared scale. Values beyond the cap are pooled in the last bin and counted."""
    models = list(dict.fromkeys(df["model"]))
    fig = make_subplots(len(models), 1, shared_xaxes=True, vertical_spacing=0.06)
    top = min(cap, max(0.2, float(np.ceil(df[column].max() * 10) / 10)))
    edges = np.linspace(0, top, 31)
    for i, m in enumerate(models, 1):
        v = df.loc[df["model"] == m, column]
        counts, _ = np.histogram(v.clip(upper=top), edges)
        fig.add_trace(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=counts, width=(edges[1] - edges[0]) * 0.92,
                             marker=dict(color=model_color(m), cornerradius=2), name=model_label(m),
                             customdata=np.stack([edges[:-1], edges[1:]], axis=-1),
                             hovertemplate=model_label(m) + "<br>" + label + " %{customdata[0]:.0%} to %{customdata[1]:.0%}"
                                           "<br>%{y} recordings<extra></extra>"), i, 1)
        over = int((v > top).sum())
        fig.add_annotation(x=1, y=1, xref="x domain", yref="y domain", xanchor="right", yanchor="top", showarrow=False, row=i, col=1,
                           text=f"{model_label(m)}   median {v.median():.1%}" + (f"   {over} above {top:.0%}" if over else ""),
                           font=dict(color=INK, size=13))
    fig.update_yaxes(title_text="", nticks=3)
    fig.update_xaxes(tickformat=".0%")
    fig.update_xaxes(title=f"Recording {label}", row=len(models), col=1)
    return style(fig, 60 + 105 * len(models), legend=False)


def category_heatmap(table: pd.DataFrame, x_title: str = "") -> go.Figure:
    """Share of each error category (rows) within each column."""
    text = [[f"{v:.0%}" if v >= 0.005 else "" for v in row] for row in table.to_numpy()]
    fig = go.Figure(go.Heatmap(z=table.to_numpy(), x=list(table.columns), y=list(table.index), colorscale=LABELLED, zmin=0, textfont=dict(color=INK),
                               xgap=2, ygap=2, text=text, texttemplate="%{text}", showscale=False,
                               hovertemplate="%{y}<br>%{x}: %{z:.1%} of errors<extra></extra>"))
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=INK))
    fig.update_xaxes(showgrid=False, side="top", tickfont=dict(color=INK), title=x_title)
    return style(fig, 60 + 30 * len(table), legend=False)


def scatter(df: pd.DataFrame, x: str, x_label: str, y: str = "wer", y_label: str = "WER") -> go.Figure:
    """Recording-level relationship with the median of five equal-sized groups as a guide."""
    d = df.dropna(subset=[x, y])
    shown = d[y].clip(upper=1.5)
    fig = go.Figure(go.Scatter(
        x=d[x], y=shown, mode="markers", name="Recording", marker=dict(size=8, color=BLUE, opacity=0.55, line=dict(color=SURFACE, width=1)),
        customdata=np.stack([d["recording_id"], d[y]], axis=-1),
        hovertemplate="%{customdata[0]}<br>" + x_label + " %{x:.2f}<br>" + y_label + " %{customdata[1]:.1%}<extra></extra>"))
    if d[x].nunique() >= 10:
        bins = pd.qcut(d[x], 5, duplicates="drop")
        g = d.groupby(bins, observed=True)
        fig.add_scatter(x=g[x].median(), y=g[y].median().clip(upper=1.5), mode="lines+markers", name="Median of each fifth",
                        line=dict(color=ORANGE, width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                        hovertemplate="Median WER %{y:.1%}<extra></extra>")
    fig.update_yaxes(tickformat=".0%", title=y_label, rangemode="tozero")
    fig.update_xaxes(title=x_label)
    return style(fig, 380)


def speed_accuracy(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for r in df.itertuples():
        fig.add_scatter(x=[r.rtf], y=[r.wer], mode="markers+text", text=[model_label(r.model)], textposition="middle right",
                        textfont=dict(color=INK), marker=dict(size=13, color=model_color(r.model)), showlegend=False,
                        error_y=dict(type="data", symmetric=False, array=[r.wer_high - r.wer], arrayminus=[r.wer - r.wer_low],
                                     width=0, thickness=2, color=model_color(r.model)),
                        hovertemplate=f"{model_label(r.model)}<br>RTF {r.rtf:.3f}<br>WER {r.wer:.1%}<extra></extra>")
    fig.update_xaxes(title="Real-time factor (lower is faster)", rangemode="tozero", range=[0, df["rtf"].max() * 1.25])
    fig.update_yaxes(title="WER", tickformat=".0%", rangemode="tozero")
    return style(fig, 360, legend=False)


def noise_lines(curve: pd.DataFrame, value: str = "wer") -> go.Figure:
    types = list(dict.fromkeys(curve["noise_type"]))
    fig = make_subplots(1, len(types), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[f"{t.capitalize()} noise" for t in types])
    for c, t in enumerate(types, 1):
        for m, g in curve[curve["noise_type"] == t].groupby("model", sort=False):
            fig.add_trace(go.Scatter(
                x=g["level"], y=g[value], mode="lines+markers", name=model_label(m), legendgroup=m, showlegend=c == 1,
                line=dict(color=model_color(m), width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                error_y=dict(type="data", symmetric=False, array=g[value + "_high"] - g[value], arrayminus=g[value] - g[value + "_low"],
                             width=0, thickness=1.5, color=model_color(m)),
                customdata=np.stack([g[value + "_low"], g[value + "_high"], g["recordings"]], axis=-1),
                hovertemplate=model_label(m) + ", %{x}<br>WER %{y:.1%} (95% CI %{customdata[0]:.1%} to %{customdata[1]:.1%})"
                              "<br>%{customdata[2]} recordings<extra></extra>"), 1, c)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(title="WER" if value == "wer" else "Median recording WER", row=1, col=1)
    fig.update_xaxes(title="Signal-to-noise ratio (louder noise to the right)", type="category")
    fig.update_annotations(font=dict(color=INK, size=14))
    return style(fig, 380, margin=dict(l=8, r=16, t=64, b=8), legend=True).update_layout(legend_y=1.1)


def snr_validation(noisy: pd.DataFrame) -> go.Figure:
    """Estimated SNR against the injected value: how far can the estimator be trusted?"""
    fig = go.Figure()
    for color, (noise, g) in zip((BLUE, ORANGE), noisy.dropna(subset=["snr_db"]).groupby("noise_type")):
        q = g.groupby("target_snr")["snr_db"].quantile([0.1, 0.5, 0.9]).unstack()
        fig.add_scatter(x=q.index, y=q[0.5], mode="lines+markers", name=f"{noise.capitalize()} noise", line=dict(color=color, width=2),
                        marker=dict(size=9), error_y=dict(type="data", symmetric=False, array=q[0.9] - q[0.5],
                                                          arrayminus=q[0.5] - q[0.1], width=0, thickness=1.5, color=color),
                        hovertemplate=noise.capitalize() + "<br>Injected %{x} dB<br>Estimated (median) %{y:.1f} dB<extra></extra>")
    fig.add_scatter(x=[0, 20], y=[0, 20], mode="lines", name="Perfect estimate", line=dict(color=MUTED, width=1.5, dash="6px,4px"),
                    hoverinfo="skip")
    fig.update_xaxes(title="Injected SNR (dB)")
    fig.update_yaxes(title="Estimated SNR (dB)")
    return style(fig, 360)


def lorenz(groups: dict[str, np.ndarray]) -> go.Figure:
    fig = go.Figure()
    for model, errors in groups.items():
        c = concentration(errors)
        fig.add_scatter(x=c["x"], y=c["y"], mode="lines", name=f"{model_label(model)} (Gini {c['gini']:.2f})",
                        line=dict(color=model_color(model), width=2),
                        hovertemplate="Best %{x:.0%} of recordings<br>hold %{y:.0%} of errors<extra></extra>")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Even spread", line=dict(color=MUTED, width=1.5, dash="6px,4px"), hoverinfo="skip")
    fig.update_xaxes(title="Share of recordings, fewest errors first", tickformat=".0%")
    fig.update_yaxes(title="Share of all errors", tickformat=".0%")
    return style(fig, 380).update_layout(margin_t=64)


def histogram(values: pd.Series, x_title: str, color: str = BLUE, bins: int = 30) -> go.Figure:
    v = values.dropna()
    counts, edges = np.histogram(v, bins)
    fig = go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=counts, width=np.diff(edges) * 0.92, marker=dict(color=color, cornerradius=2),
                           customdata=np.stack([edges[:-1], edges[1:]], axis=-1),
                           hovertemplate="%{customdata[0]:.2f} to %{customdata[1]:.2f}<br>%{y} recordings<extra></extra>"))
    if len(v):
        reference_line(fig, float(v.median()), f"Median {v.median():.1f}")
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title="Recordings")
    return style(fig, 280, legend=False, margin=dict(l=8, r=16, t=28, b=8))


def loudness(levels: np.ndarray, hop: float, threshold_db: float) -> go.Figure:
    """Loudness over time, with the silence threshold that the measurements use."""
    step = max(1, len(levels) // 1500)
    t = np.arange(len(levels))[::step] * hop
    fig = go.Figure(go.Scatter(x=t, y=levels[::step], mode="lines", line=dict(color=BLUE, width=1.5),
                               hovertemplate="%{x:.2f} s<br>%{y:.1f} dBFS<extra></extra>"))
    fig.update_yaxes(title="Level (dBFS)", range=[min(-90, float(levels.min())), 0])
    fig.update_xaxes(title="Time (s)")
    reference_line(fig, threshold_db, f"Silence threshold {threshold_db:.0f} dBFS", "y")
    return style(fig, 260, legend=False)


def spectrogram(samples: np.ndarray, rate: int) -> go.Figure:
    from scipy.signal import spectrogram as sg
    f, t, s = sg(samples, rate, nperseg=512, noverlap=256)
    step = max(1, len(t) // 600)
    db = 10 * np.log10(s[:, ::step] + 1e-12)
    top = float(np.percentile(db, 99.5))
    fig = go.Figure(go.Heatmap(x=t[::step], y=f / 1000, z=np.round(db, 1), zmin=max(top - 60, float(np.percentile(db, 40))), zmax=top, colorscale=SEQUENTIAL,
                               colorbar=dict(title="dB", thickness=10, outlinewidth=0),
                               hovertemplate="%{x:.2f} s, %{y:.1f} kHz<br>%{z:.0f} dB<extra></extra>"))
    fig.update_xaxes(title="Time (s)", showgrid=False)
    fig.update_yaxes(title="Frequency (kHz)", showgrid=False)
    return style(fig, 280, legend=False)


def position_profile(errors: pd.DataFrame) -> go.Figure:
    """Where in the sentence errors fall, in tenths of the reference."""
    e = errors[errors["kind"] != "ins"]
    counts = np.histogram(e["ref_position"], np.linspace(0, 1, 11))[0]
    fig = go.Figure(go.Bar(x=[f"{i * 10}-{i * 10 + 10}" for i in range(10)], y=counts / max(1, counts.sum()), customdata=counts,
                           marker=dict(color=BLUE, cornerradius=4),
                           hovertemplate="%{x}% of the way<br>%{y:.1%} of missed words (%{customdata})<extra></extra>"))
    fig.update_yaxes(tickformat=".0%", title="Share of missed words")
    fig.update_xaxes(title="Position in the reference sentence (% of the way through)", tickangle=0, showgrid=False)
    return style(fig, 300, legend=False)


def slope_normalization(table: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for model, row in table.iterrows():
        fig.add_scatter(x=list(table.columns), y=row, mode="lines+markers", name=model_label(model),
                        line=dict(color=model_color(model), width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                        hovertemplate=model_label(model) + ", %{x}<br>WER %{y:.1%}<extra></extra>")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero", title="WER")
    fig.update_xaxes(showgrid=False)
    return style(fig, 340)
