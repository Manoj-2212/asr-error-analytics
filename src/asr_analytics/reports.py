"""CSV, Excel and PDF exports, built from the same functions as the application pages."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

import pandas as pd

from . import __version__, analysis, stats
from .errors import TAXONOMY
from .insights import generate, model_label, model_name, pct
from .languages import language_name

RECORDING_COLUMNS = ["recording_id", "dataset", "language", "model", "gender", "reference", "hypothesis", "ref_norm", "hyp_norm", "ref_words",
                     "hits", "subs", "dels", "ins", "errors", "wer", "cer", "wer_basic", "runaway", "seconds", "rtf", "duration_s", "sample_rate",
                     "snr_db", "rms_dbfs", "clipping_pct", "silence_pct", "bandwidth_hz"]
ERROR_COLUMNS = ["recording_id", "dataset", "language", "model", "kind", "ref_word", "hyp_word", "category", "severity", "rule", "ref_position",
                 "is_proper_noun", "is_number", "is_short", "is_function_word", "similarity", "reviewed_category"]
LIMITATIONS = [
    "FLEURS is read speech from Wikipedia sentences. Results do not transfer to conversations, calls or meetings.",
    "FLEURS has no speaker, accent or device labels. Several recordings may share a voice, so intervals are somewhat too narrow.",
    "Error categories are assigned by fixed rules from text. They describe patterns, not verified causes.",
    "The signal-to-noise ratio is an estimate based on pauses in the recording.",
    "Models run with greedy decoding and int8 weights unless stated. OpenAI's temperature fallback is not used, which leaves more repetition loops, mainly in the smaller models.",
]
METHOD = [
    "Reference and output are normalized identically (case, punctuation, digits; for English also spelled-out numbers and UK/US spelling).",
    "Words are aligned by minimum edit distance. WER = (substitutions + deletions + insertions) / reference words. CER is the same on characters, spaces included.",
    "Corpus rates pool counts over recordings. 95% intervals come from a percentile bootstrap that resamples whole recordings.",
    "Models are compared on identical recordings: paired bootstrap for the difference, Wilcoxon signed-rank test with Holm correction.",
]


def _safe(df: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet programs from running text such as '=1+1' as a formula."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v)
    return out


def to_csv(df: pd.DataFrame) -> bytes:
    """UTF-8 with a byte-order mark, which Excel on Windows needs to show Hindi and Spanish correctly."""
    return _safe(df).to_csv(index=False).encode("utf-8-sig")


def recordings_table(results: pd.DataFrame) -> pd.DataFrame:
    return results[RECORDING_COLUMNS]


def errors_table(errors: pd.DataFrame) -> pd.DataFrame:
    return errors[ERROR_COLUMNS]


def pairwise_all(results: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for lang, g in results.groupby("language"):
        table, _ = stats.compare_models(analysis.shared_recordings(g))
        if len(table):
            parts.append(table.assign(language=lang))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def to_excel(results: pd.DataFrame, errors: pd.DataFrame) -> bytes:
    """Workbook for one dataset. `results` and `errors` contain natural recordings only."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    about = pd.DataFrame([("Generated", datetime.now().strftime("%Y-%m-%d %H:%M")), ("Version", __version__),
                          ("Dataset", ", ".join(sorted(results["dataset"].unique()))), ("Recordings", results["recording_id"].nunique()),
                          *[("Method", m) for m in METHOD], *[("Limitation", x) for x in LIMITATIONS]], columns=["Item", "Value"])
    about["Value"] = about["Value"].astype(str)
    categories = errors.groupby(["language", "model", "category", "severity"]).size().rename("errors").reset_index()
    sheets = {"About": about, "Summary": analysis.summarize(results, ["language", "model"]), "Model comparison": pairwise_all(results),
              "Error categories": categories, "Confused words": analysis.confusion_pairs(errors).head(2000), "Recordings": recordings_table(results),
              "Word errors": errors_table(errors), "Taxonomy": pd.DataFrame([(k, *v) for k, v in TAXONOMY.items()], columns=["category", "applies_to", "severity", "rule"]),
              "Model configurations": analysis.model_config(results).astype(str)}
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df = _safe(df)
            df.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "A2"
            if len(df):
                ws.auto_filter.ref = ws.dimensions
            for i, col in enumerate(df.columns, 1):
                ws.cell(1, i).font = Font(bold=True, color="FFFFFF")
                ws.cell(1, i).fill = PatternFill("solid", fgColor="1F4E5F")
                width = max([len(str(col)), *df[col].head(200).astype(str).str.len()])
                ws.column_dimensions[get_column_letter(i)].width = min(60, width + 3)
                if any(k in col for k in ("wer", "cer", "share", "difference", "ci_", "similarity", "_better", "ties")):
                    for row in range(2, len(df) + 2):
                        ws.cell(row, i).number_format = "0.0%"
    return buffer.getvalue()


def _figure(summary: pd.DataFrame) -> io.BytesIO:
    """WER with intervals per language and model, for print."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    languages = list(dict.fromkeys(summary["language"]))
    order = [m for m in analysis.model_order(summary["model"])]
    fig = Figure(figsize=(7.2, 0.7 + 0.36 * len(order)), dpi=200)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(languages), squeeze=False, sharey=True)[0]
    for ax, lang in zip(axes, languages):
        g = summary[summary["language"] == lang].set_index("model")
        for y, m in enumerate(order):
            if m in g.index:
                r = g.loc[m]
                ax.errorbar(r.wer * 100, y, xerr=[[max(0, (r.wer - r.wer_low) * 100)], [max(0, (r.wer_high - r.wer) * 100)]], fmt="o", color="#1b64be", ms=5, lw=1.6)
                ax.annotate(f"{r.wer:.1%}", (r.wer * 100, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_yticks(range(len(order)), [model_label(m) for m in order], fontsize=8)
        ax.set_ylim(len(order) - 0.5, -0.7)
        ax.set_xlim(left=0)
        ax.margins(x=0.12)
        ax.set_title(language_name(lang), fontsize=9, loc="left")
        ax.set_xlabel("WER (%)", fontsize=8)
        ax.tick_params(labelsize=8, length=0)
        ax.grid(axis="x", color="#dddddd", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    out = io.BytesIO()
    fig.savefig(out, format="png")
    out.seek(0)
    return out


def to_pdf(results: pd.DataFrame, errors: pd.DataFrame, all_results: pd.DataFrame, model: str, language: str) -> bytes:
    """Evaluation report for a dataset, with detail for one model and language."""
    from pathlib import Path

    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

    fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"      # ships with matplotlib, covers accents
    pdfmetrics.registerFont(TTFont("Body", str(fonts / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("Body-Bold", str(fonts / "DejaVuSans-Bold.ttf")))
    body = ParagraphStyle("body", fontName="Body", fontSize=9, leading=13.5, spaceAfter=4)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=11.5, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", parent=body, fontName="Body-Bold", fontSize=18, leading=23, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=body, keepWithNext=1, fontName="Body-Bold", fontSize=12, leading=16, spaceBefore=12, spaceAfter=5)
    bold = ParagraphStyle("bold", parent=body, fontName="Body-Bold", spaceAfter=1)
    cell, head = ParagraphStyle("cell", parent=body, fontSize=8, leading=10.5, spaceAfter=0), ParagraphStyle("head", parent=bold, fontSize=8, leading=10.5, spaceAfter=0)

    def grid(rows: list[list], widths: list[float]) -> Table:
        data = [[Paragraph(escape(str(v)), head if i == 0 else cell) for v in row] for i, row in enumerate(rows)]
        t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#333333")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#dddddd")), ("LEFTPADDING", (0, 0), (-1, -1), 2)]))
        return t

    summary = analysis.summarize(results, ["language", "model"])
    focus = summary[(summary["model"] == model) & (summary["language"] == language)].iloc[0]
    e = errors[(errors["model"] == model) & (errors["language"] == language)]
    dataset = ", ".join(sorted(results["dataset"].unique()))
    story = [Paragraph("Speech recognition error analysis", h1),
             Paragraph(escape(f"{dataset}. {results['recording_id'].nunique()} recordings, {results['model'].nunique()} models. "
                              f"Detail for {model_label(model)} on {language_name(language)}. Generated {datetime.now():%d %B %Y}."), small),
             Paragraph("Result", h2),
             Paragraph(escape(f"{model_name(model)} reaches a word error rate of {pct(focus.wer)} (95% CI {pct(focus.wer_low)} to {pct(focus.wer_high)}) and a character "
                              f"error rate of {pct(focus.cer)} on {focus.recordings} {language_name(language)} recordings with {focus.ref_words:,} reference words. "
                              f"It made {focus.errors:,} word errors: {focus.subs:,} substitutions, {focus.dels:,} deletions and {focus.ins:,} insertions. "
                              f"{pct(focus.perfect_share, 0)} of the recordings contain no error."), body),
             Paragraph("Accuracy of all models", h2)]
    fig_h = 0.7 + 0.36 * summary["model"].nunique()
    story += [Image(_figure(summary), width=174 * mm, height=174 * mm * fig_h / 7.2), Paragraph("Corpus WER with 95% bootstrap intervals. Axes differ between languages.", small),
              grid([["Language", "Model", "Recordings", "WER", "95% CI", "CER", "Median WER", "Runaway"]] +
                   [[language_name(r.language), model_label(r.model), r.recordings, pct(r.wer), f"{pct(r.wer_low)} to {pct(r.wer_high)}", pct(r.cer), pct(r.median_wer), r.runaway]
                    for r in summary.itertuples()], [22, 24, 21, 17, 34, 17, 22, 18]),
              Paragraph("Findings", h2)]
    for f in generate(all_results, errors, model, language):
        story.append(KeepTogether([Paragraph(escape(f.headline + ("" if f.supported else " (inconclusive)")), bold),
                                   Paragraph(escape(" ".join(filter(None, (f.evidence, f.action)))), body)]))
    if len(e):
        counts = e["category"].value_counts()
        story += [Paragraph(escape(f"Error categories: {model_label(model)}, {language_name(language)}"), h2),
                  grid([["Category", "Errors", "Share", "Severity", "Rule"]] +
                       [[c, f"{n:,}", pct(n / len(e), 0), TAXONOMY[c][1], TAXONOMY[c][2]] for c, n in counts.items()], [36, 15, 14, 18, 92])]
        pairs = analysis.confusion_pairs(e).head(12)
        if language in ("hi", "mr", "ta", "te", "bn"):
            story.append(Paragraph("Confused words in this script are listed in the Excel export. The PDF fonts cannot shape them correctly.", small))
        elif len(pairs):
            story += [Paragraph("Most repeated substitutions", h2),
                      grid([["Said", "Written", "Times", "Recordings", "Category"]] +
                           [[r.ref_word, r.hyp_word, r.count_, r.recordings, r.category] for r in pairs.rename(columns={"count": "count_"}).itertuples()], [40, 40, 16, 24, 50])]
    speed = analysis.speed_table() if "FLEURS" in dataset else pd.DataFrame()
    if len(speed):
        story += [Paragraph("Processing speed", h2),
                  grid([["Model", "Median real-time factor", "Load time (s)", "Memory (MB)"]] +
                       [[model_label(r.model), f"{r.rtf:.3f}", f"{r.load_seconds:.1f}", f"{r.memory_mb:,.0f}"] for r in speed.itertuples()], [36, 36, 30, 30]),
                  Paragraph(escape(f"{speed['recordings'].iloc[0]} English recordings, {speed['repetitions'].iloc[0]} repetitions, {speed['machine'].iloc[0]}."), small)]
    story.append(Paragraph("Method", h2))
    story += [Paragraph(escape(m), body) for m in METHOD]
    story.append(Paragraph("Limitations", h2))
    story += [Paragraph(escape(x), body) for x in LIMITATIONS]
    configs = analysis.model_config(results)
    if "engine" in configs:
        c = configs.dropna(subset=["engine"]).iloc[0]
        story += [Paragraph("Model configuration", h2),
                  Paragraph(escape(f"{c['engine']}, {c['decoding']}, language forced, at most {c['max_context_tokens']} tokens per {c['max_chunk_seconds']} s chunk. Models: "
                                   + ", ".join(sorted(configs["model"].unique())) + "."), body)]
    if "FLEURS" in dataset:
        from .datasets import FLEURS_CITATION
        story += [Paragraph("Data source", h2), Paragraph(escape(FLEURS_CITATION), body)]

    def footer(canvas, doc):
        canvas.setFont("Body", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(18 * mm, 10 * mm, f"ASR Error Analytics {__version__}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, str(doc.page))

    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                      title="Speech recognition error analysis", author="ASR Error Analytics").build(story, onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
