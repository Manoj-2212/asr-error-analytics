"""Turns stored results into analysis tables. The app, the exports and the report all use these
functions, so a number cannot differ between them."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from .config import load_config
from .errors import SHORT_WORD_MAX, is_number, proper_noun_tokens
from .languages import LANGUAGES
from .metrics import corpus_rate, evaluate_pair
from .quality import QUALITY_COLUMNS
from .store import query

_SIZE_ORDER = list(load_config()["models"])


def model_order(models) -> list[str]:
    known = [m for m in _SIZE_ORDER if m in set(models)]
    return known + sorted(set(models) - set(known))


def load_recordings(db: Path | None = None) -> pd.DataFrame:
    df = query("SELECT * FROM recordings ORDER BY recording_id", db=db)
    return df.assign(words=df["reference"].fillna("").str.split().str.len())


def load_results(db: Path | None = None) -> pd.DataFrame:
    """One row per scored transcription, with recording and quality columns."""
    df = query("""SELECT t.transcription_id, t.model, t.hypothesis, t.seconds, t.config, t.created_at, e.*, r.*
                  FROM transcriptions t JOIN evaluations e USING (transcription_id) JOIN recordings r USING (recording_id)""", db=db)
    df = df.loc[:, ~df.columns.duplicated()]
    df["errors"] = df["subs"] + df["dels"] + df["ins"]
    df["rtf"] = df["seconds"] / df["duration_s"]
    df["words_per_s"] = df["ref_words"] / df["duration_s"]
    df["has_digit"] = np.where(df["reference"].str.contains(r"\d", regex=True), "Contains digits", "No digits")
    df["model"] = pd.Categorical(df["model"], model_order(df["model"]), ordered=True)
    return df.sort_values(["language", "model", "recording_id"], ignore_index=True).astype({"model": str})


def load_errors(db: Path | None = None) -> pd.DataFrame:
    """One row per word error. Manual reviews, where present, are joined but never overwrite the rule."""
    df = query("""SELECT er.*, t.model, r.recording_id, r.dataset, r.language, r.condition, r.gender, r.noise_type, r.target_snr,
                         rv.category AS reviewed_category
                  FROM errors er JOIN transcriptions t USING (transcription_id) JOIN recordings r USING (recording_id)
                  LEFT JOIN reviews rv ON rv.transcription_id = er.transcription_id AND rv.op_index = er.op_index""", db=db)
    df["reviewed_category"] = df["reviewed_category"].astype(object)
    return df


def audio_only(db: Path | None = None) -> pd.DataFrame:
    return query("""SELECT r.*, t.model, t.hypothesis, t.seconds FROM recordings r JOIN transcriptions t USING (recording_id)
                    WHERE r.reference IS NULL""", db=db)


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Headline metrics per group. Corpus rates pool counts; mean_wer averages recordings."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        wer, cer = stats.bootstrap_rate(g["errors"], g["ref_words"]), stats.bootstrap_rate(g["char_edits"], g["ref_chars"])
        timed = g.dropna(subset=["seconds"])
        rows.append({**dict(zip(by, key)), "recordings": len(g), "ref_words": int(g["ref_words"].sum()),
                     "wer": wer.estimate, "wer_low": wer.low, "wer_high": wer.high,
                     "cer": cer.estimate, "cer_low": cer.low, "cer_high": cer.high,
                     "mean_wer": g["wer"].mean(), "median_wer": g["wer"].median(),
                     "perfect_share": float((g["errors"] == 0).mean()),
                     "subs": int(g["subs"].sum()), "dels": int(g["dels"].sum()), "ins": int(g["ins"].sum()),
                     "errors": int(g["errors"].sum()),
                     "wer_no_runaway": corpus_rate(g.loc[g["runaway"] == 0, "errors"], g.loc[g["runaway"] == 0, "ref_words"]), "runaway": int(g["runaway"].sum()),
                     "rtf": timed["seconds"].sum() / timed["duration_s"].sum() if len(timed) else np.nan})
    return pd.DataFrame(rows)


def shared_recordings(df: pd.DataFrame) -> pd.DataFrame:
    """Keep recordings that every model in the frame has transcribed: the fair comparison set."""
    counts = df.groupby("recording_id")["model"].nunique()
    return df[df["recording_id"].isin(counts[counts == df["model"].nunique()].index)]


def normalization_effect(df: pd.DataFrame) -> pd.DataFrame:
    """Corpus WER under the three normalization profiles."""
    g = df.groupby("model", sort=False)
    return pd.DataFrame({"Raw text": g["errors_raw"].sum() / g["words_raw"].sum(),
                         "Basic": g["errors_basic"].sum() / g["words_basic"].sum(),
                         "Standard": g["errors"].sum() / g["ref_words"].sum()})


def word_error_rates(results: pd.DataFrame, errors: pd.DataFrame, min_count: int = 5) -> pd.DataFrame:
    """Share of a reference word's occurrences that were substituted or deleted, with Wilson intervals.

    Raw error counts mostly rank common words. The rate, with its interval, shows which words are hard.
    """
    occurrences = results["ref_norm"].str.split().explode().value_counts()
    missed = errors[errors["kind"].isin(["sub", "del"])]["ref_word"].value_counts()
    df = pd.DataFrame({"occurrences": occurrences}).join(missed.rename("errors")).fillna({"errors": 0})
    df = df[df["occurrences"] >= min_count].astype(int)
    df["error_rate"] = df["errors"] / df["occurrences"]
    bounds = [stats.wilson(e, n) for e, n in zip(df["errors"], df["occurrences"])]
    df["ci_low"], df["ci_high"] = [b[0] for b in bounds], [b[1] for b in bounds]
    return df.rename_axis("word").sort_values(["ci_low", "errors"], ascending=False).reset_index()


def confusion_pairs(errors: pd.DataFrame) -> pd.DataFrame:
    """Substitution pairs, with the number of different recordings they come from."""
    subs = errors[errors["kind"] == "sub"]
    out = subs.groupby(["ref_word", "hyp_word", "language"]).agg(
        count=("error_id", "size"), recordings=("recording_id", "nunique"), category=("category", "first"),
        similarity=("similarity", "first"))
    return out.sort_values(["recordings", "count"], ascending=False).reset_index()


def word_class_rates(results: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """Error rate of reference words by class. Classes overlap: a word can be short and a function word."""
    rows = {k: [0, 0] for k in ("All words", "Short words (up to 3 letters)", "Longer words", "Function words",
                                "Numbers", "Names (mid-sentence capitals)")}
    missed = errors[errors["kind"].isin(["sub", "del"])]
    lookup = set(zip(missed["transcription_id"], missed["op_index"]))
    for r in results.itertuples():
        names = proper_noun_tokens(r.reference, r.language)
        function = LANGUAGES[r.language].function_words
        for k, op in enumerate(evaluate_pair(r.reference, r.hypothesis, r.language).ops):
            if op.ref is None:
                continue
            miss, word = (r.transcription_id, k) in lookup, op.ref
            short = len(word) <= SHORT_WORD_MAX
            for label, member in (("All words", True), ("Short words (up to 3 letters)", short), ("Longer words", not short),
                                  ("Function words", word in function), ("Numbers", is_number(word, r.language)),
                                  ("Names (mid-sentence capitals)", word in names)):
                if member:
                    rows[label][0] += miss
                    rows[label][1] += 1
    out = pd.DataFrame([{"word_class": k, "errors": e, "occurrences": n, "error_rate": e / n,
                         "ci_low": stats.wilson(e, n)[0], "ci_high": stats.wilson(e, n)[1]} for k, (e, n) in rows.items() if n])
    return out


def confounders(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Audio measurements in which two compared groups also differ clearly (|Cliff's delta| >= 0.33).

    Any of these could explain a WER difference, or hide one, so they are shown with the comparison.
    """
    groups = [g for _, g in df.dropna(subset=[column]).groupby(column, observed=True) if len(g) >= 10]
    if len(groups) != 2:
        return pd.DataFrame()
    rows = []
    for f in QUALITY_FEATURES:
        a, b = groups[0][f].dropna(), groups[1][f].dropna()
        if len(a) < 10 or len(b) < 10 or pd.concat([a, b]).nunique() < 2:
            continue
        delta = stats.cliffs_delta(a, b)
        if abs(delta) >= 0.33:
            rows.append({"feature": f, "median_a": a.median(), "median_b": b.median(), "delta": delta})
    return pd.DataFrame(rows).sort_values("delta", key=abs, ascending=False, ignore_index=True) if rows else pd.DataFrame()


def noise_curve(results: pd.DataFrame) -> pd.DataFrame:
    """WER by injected SNR, including the untouched originals of exactly the same recordings."""
    noisy = results[results["condition"] == "artificial"]
    if noisy.empty:
        return pd.DataFrame()
    parts = [noisy]
    clean = results[results["recording_id"].isin(noisy["parent_id"]) & results["model"].isin(noisy["model"])]
    for noise_type in noisy["noise_type"].unique():
        parts.append(clean.assign(noise_type=noise_type, target_snr=np.inf))
    long = pd.concat(parts)
    df = summarize(long, ["model", "noise_type", "target_snr"])
    medians = [stats.bootstrap_median(g["wer"]) for _, g in long.groupby(["model", "noise_type", "target_snr"], sort=False)]
    df["median_wer_low"], df["median_wer_high"] = [m.low for m in medians], [m.high for m in medians]
    df["level"] = np.where(np.isinf(df["target_snr"]), "Original", df["target_snr"].map(lambda v: f"{v:.0f} dB"))
    return df.sort_values(["model", "noise_type", "target_snr"], ascending=[True, True, False], ignore_index=True)


def noise_effects(results: pd.DataFrame) -> pd.DataFrame:
    """Paired WER change between each noisy copy and its own original."""
    noisy = results[results["condition"] == "artificial"]
    clean = results[results["condition"] == "natural"].set_index(["recording_id", "model"])["errors"]
    rows = []
    for (model, noise, snr), g in noisy.groupby(["model", "noise_type", "target_snr"]):
        base = clean.reindex(pd.MultiIndex.from_arrays([g["parent_id"], g["model"]]))
        ok = base.notna().to_numpy()
        if ok.sum() < 2:
            continue
        ci = stats.paired_rate_difference(g["errors"][ok], base[ok], g["ref_words"][ok])
        rows.append({"model": model, "noise_type": noise, "target_snr": snr, "n": ci.n, "wer_increase": ci.estimate,
                     "ci_low": ci.low, "ci_high": ci.high})
    return pd.DataFrame(rows)


def speed_table(db: Path | None = None) -> pd.DataFrame:
    df = query("SELECT * FROM speed_benchmark", db=db)
    if df.empty:
        return df
    g = df.groupby(["model", "language", "num_threads", "machine"])
    out = g.agg(recordings=("recording_id", "nunique"), repetitions=("repetition", "nunique"), seconds=("seconds", "sum"),
                audio=("duration_s", "sum"), load_seconds=("load_seconds", "first"), memory_mb=("peak_memory_mb", "first")).reset_index()
    per = df.assign(rtf=df["seconds"] / df["duration_s"]).groupby("model")["rtf"]
    # The median describes a typical recording. The pooled figure also contains runaway outputs, which take long.
    out["rtf"], out["rtf_pooled"] = out["model"].map(per.median()), out["seconds"] / out["audio"]
    out["rtf_p10"], out["rtf_p90"] = out["model"].map(per.quantile(0.1)), out["model"].map(per.quantile(0.9))
    order = {m: i for i, m in enumerate(model_order(out["model"]))}
    return out.sort_values("model", key=lambda s: s.map(order), ignore_index=True)


def review_agreement(db: Path | None = None) -> dict:
    df = query("SELECT * FROM reviews", db=db)
    if df.empty:
        return {"n": 0}
    agree = int((df["auto_category"] == df["category"]).sum())
    low, high = stats.wilson(agree, len(df))
    return {"n": len(df), "agree": agree, "rate": agree / len(df), "low": low, "high": high}


def model_config(results: pd.DataFrame) -> pd.DataFrame:
    rows = [{**json.loads(c)} for c in results.drop_duplicates(["model", "language"])["config"]]
    return pd.DataFrame(rows).drop(columns=["sha256"], errors="ignore")


QUALITY_FEATURES = [c for c in QUALITY_COLUMNS if c != "peak_dbfs"] + ["words_per_s"]
FEATURE_LABELS = {**QUALITY_COLUMNS, "words_per_s": "Speaking rate (words/s)"}
