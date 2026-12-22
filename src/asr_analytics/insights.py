"""Findings in plain sentences, written only from computed results.

A finding is dropped, or worded as "no clear difference", when its interval or test does not
support it. Nothing here is fixed text about a particular dataset.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import stats
from .analysis import (
    FEATURE_LABELS,
    QUALITY_FEATURES,
    confounders,
    model_order,
    noise_effects,
    shared_recordings,
    summarize,
)
from .config import load_config
from .languages import language_name
from .metrics import corpus_rate


@dataclass
class Finding:
    topic: str
    headline: str
    evidence: str
    action: str = ""
    supported: bool = True         # False: reported as inconclusive


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def points(x: float) -> str:
    return f"{100 * abs(x):.1f} points"


def model_label(name: str) -> str:
    return name.removeprefix("whisper-").replace("-int8", "").replace("-fp32", " (fp32)")


def model_name(name: str) -> str:
    """Name for running text, where 'small' alone would read as an adjective."""
    return f"Whisper {model_label(name)}" if name.startswith("whisper-") else name


def _models(results: pd.DataFrame, language: str) -> list[Finding]:
    df = shared_recordings(results[results["language"] == language])
    if df["model"].nunique() < 2:
        return []
    table, _ = stats.compare_models(df)
    if table.empty:
        return []
    rates = summarize(df, ["model"]).set_index("model")["wer"].sort_values()
    best, second = rates.index[:2]
    row = table[((table.model_a == best) & (table.model_b == second)) | ((table.model_a == second) & (table.model_b == best))].iloc[0]
    clear = row.ci_low > 0 or row.ci_high < 0
    low, high = sorted([abs(row.ci_low), abs(row.ci_high)])
    if clear:
        headline = f"{model_name(best)} is the most accurate model for {language_name(language)} at {pct(rates[best])} WER."
        evidence = (f"It beats {model_name(second)} by {points(row.difference)} (95% CI {100 * low:.1f} to {100 * high:.1f}) "
                    f"on the same {row.n} recordings; {stats.format_p(row.p_holm)} after Holm correction.")
    else:
        headline = f"{model_name(best)} and {model_name(second)} cannot be separated on {language_name(language)}."
        evidence = (f"WER is {pct(rates[best])} and {pct(rates[second])} on {row.n} recordings, and the 95% CI of the "
                    f"difference includes zero."
                    + "".join(f" {model_name(m)} includes {k} runaway output{'s' if k > 1 else ''}." for m, k in
                              df[df["model"].isin([best, second])].groupby("model")["runaway"].sum().items() if k))
    worst = rates.index[-1]
    pair = df[df["model"].isin([best, second])]
    steady = {m: corpus_rate(g["errors"], g["ref_words"]) for m, g in pair[pair["runaway"] == 0].groupby("model")}
    if not clear and pair["runaway"].any() and len(steady) == 2:
        action = (f"Leaving runaway outputs out, WER is {pct(steady[best])} and {pct(steady[second])}. Loop detection matters more here "
                  "than the choice of model.")
        return [Finding("Models", headline, evidence, action, clear)]
    action = ("Choose between them on speed." if not clear else
              f"Avoid {model_name(worst)} for this language: {pct(rates[worst])} WER." if rates[worst] > 2 * rates[best] else "")
    return [Finding("Models", headline, evidence, action, clear)]


def _categories(results: pd.DataFrame, errors: pd.DataFrame, model: str, language: str) -> list[Finding]:
    e = errors[(errors["model"] == model) & (errors["language"] == language)]
    r = results[(results["model"] == model) & (results["language"] == language)]
    if len(e) < 20:
        return []
    share = e["category"].value_counts(normalize=True)
    kinds = e["kind"].value_counts(normalize=True)
    names = {"sub": "substitutions", "del": "deletions", "ins": "insertions"}
    conc = stats.concentration(r["errors"])
    out = [Finding("Error types",
                   f"'{share.index[0]}' is the largest error category for {model_name(model)} on {language_name(language)}, "
                   f"at {pct(share.iloc[0], 0)} of errors.",
                   f"{len(e):,} errors in {len(r)} recordings; {pct(kinds.iloc[0], 0)} are {names[kinds.index[0]]}. "
                   f"Second: '{share.index[1]}' ({pct(share.iloc[1], 0)})." if len(share) > 1 else f"{len(e):,} errors.")]
    if conc["top10_share"] >= 0.25:
        out.append(Finding("Concentration",
                           f"The worst 10% of recordings hold {pct(conc['top10_share'], 0)} of all errors.",
                           f"{model_name(model)}, {language_name(language)}, {len(r)} recordings; Gini {conc['gini']:.2f}; "
                           f"{pct((r['errors'] == 0).mean(), 0)} of recordings have no error at all.",
                           "Review those recordings first: they are listed under Statistical insights, Outliers."))
    minor = float((e["severity"] == "minor").mean())
    if minor >= 0.2:
        out.append(Finding("Severity", f"{pct(minor, 0)} of errors are rated minor, so WER overstates the damage to meaning.",
                           "Minor means spelling variants, word boundaries, word endings and function words. "
                           "The rating follows fixed rules, not a human judgement."))
    return out


def _audio(results: pd.DataFrame, model: str, language: str) -> list[Finding]:
    r = results[(results["model"] == model) & (results["language"] == language)]
    table = stats.correlations(r, QUALITY_FEATURES)
    if table.empty:
        return []
    hits = table[table["p_adjusted"] < load_config()["statistics"]["alpha"]]
    if hits.empty:
        top = table.iloc[0]
        return [Finding("Audio", f"No audio measurement is clearly related to WER for {model_name(model)} on {language_name(language)}.",
                        f"{len(table)} measurements screened on {len(r)} recordings; the strongest, {FEATURE_LABELS[top.feature]}, "
                        f"has Spearman rho {top.rho:+.2f} and does not survive correction.", supported=False)]
    top = hits.iloc[0]
    direction = "higher" if top.rho > 0 else "lower"
    return [Finding("Audio", f"{FEATURE_LABELS[top.feature]} is the audio measurement most associated with WER: "
                    f"larger values go with {direction} WER.",
                    f"{model_name(model)}, {language_name(language)}: Spearman rho {top.rho:+.2f} (95% CI {top.ci_low:+.2f} to {top.ci_high:+.2f}), "
                    f"n = {top.n}, {stats.format_p(top.p_adjusted)} after FDR correction. This is an association, not a cause.")]


def _gender(results: pd.DataFrame, model: str, language: str) -> list[Finding]:
    r = results[(results["model"] == model) & (results["language"] == language)]
    if r["gender"].nunique() != 2:
        return []
    _, test = stats.compare_groups(r, "gender")
    if not test:
        return []
    d, clear = test["difference"], test["p_value"] < 0.05
    a, b = test["groups"]
    if clear and (d.low > 0 or d.high < 0):
        headline = f"WER is {points(d.estimate)} {'higher' if d.estimate > 0 else 'lower'} for {a} than for {b} speakers in {language_name(language)}."
    else:
        headline, clear = f"No clear WER difference between {a} and {b} speakers in {language_name(language)}.", False
    mixed = confounders(r, "gender")
    action = ""
    if len(mixed):
        m = mixed.iloc[0]
        action = (f"The groups also differ in audio: {FEATURE_LABELS[m.feature]} has a median of {m.median_a:.0f} for {a} and "
                  f"{m.median_b:.0f} for {b}. The comparison cannot separate voice from recording conditions.")
    return [Finding("Speakers", headline,
                    f"Difference {100 * d.estimate:+.1f} points (95% CI {100 * d.low:+.1f} to {100 * d.high:+.1f}), "
                    f"{test['effect_name']} {test['effect']:+.2f} ({test['effect_label']}), n = {test['n']}, {stats.format_p(test['p_value'])}. "
                    "FLEURS has no speaker IDs, so a few individual voices could drive this.", action, clear)]


def _noise(all_results: pd.DataFrame, model: str) -> list[Finding]:
    table = noise_effects(all_results)
    if table.empty:
        return []
    m = table[table["model"] == model]
    if m.empty:
        m = table[table["model"] == model_order(table["model"])[-1]]
    model = m["model"].iloc[0]
    worst = m[m["target_snr"] == m["target_snr"].min()].sort_values("wer_increase", ascending=False)
    if len(worst) < 2:
        return []
    a, b = worst.iloc[0], worst.iloc[1]
    return [Finding("Noise experiment",
                    f"At {a.target_snr:.0f} dB SNR, {a.noise_type} noise adds {points(a.wer_increase)} of WER to {model_name(model)}; "
                    f"{b.noise_type} noise adds {points(b.wer_increase)}.",
                    f"Same {a.n} English recordings with and without added noise; 95% CI {100 * a.ci_low:.1f} to {100 * a.ci_high:.1f} and "
                    f"{100 * b.ci_low:.1f} to {100 * b.ci_high:.1f}. Only the noise changed, so here the effect is causal.",
                    "", bool(a.ci_low > 0))]


def _decoder(results: pd.DataFrame) -> list[Finding]:
    g = results.groupby(["model", "language"]).agg(runaway=("runaway", "sum"), n=("runaway", "size"),
                                                   ins=("ins", "sum"), words=("ref_words", "sum")).reset_index()
    g["rate"] = g["runaway"] / g["n"]
    worst = g.sort_values("rate", ascending=False).iloc[0]
    if worst["runaway"] < 3:
        return []
    return [Finding("Decoder failures",
                    f"{model_name(worst['model'])} runs away on {pct(worst['rate'], 0)} of {language_name(worst['language'])} recordings.",
                    f"{int(worst['runaway'])} of {int(worst['n'])} outputs repeat themselves or are 3+ times too long. "
                    f"Insertions alone equal {pct(worst['ins'] / worst['words'], 0)} of the reference words.",
                    "Detect loops and retry with a larger model before using such output.")]


def generate(results: pd.DataFrame, errors: pd.DataFrame, model: str, language: str) -> list[Finding]:
    """Findings for one model and language, natural recordings only except the noise experiment."""
    natural = results[results["condition"] == "natural"]
    natural_errors = errors[errors["condition"] == "natural"]
    if natural.empty:
        return []
    found = (_models(natural, language) + _categories(natural, natural_errors, model, language) + _audio(natural, model, language)
             + _gender(natural, model, language) + _decoder(natural[natural["language"] == language]))
    return found + (_noise(results, model) if language == "en" else [])
