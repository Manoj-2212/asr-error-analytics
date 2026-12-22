"""Statistical methods.

The recording is the unit of analysis. Word errors inside one recording are not independent, so
intervals come from resampling whole recordings. WER is skewed and bounded below, so group
tests are rank based and every p-value is reported next to an effect size and a sample size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import load_config


def _cfg(key: str):
    return load_config()["statistics"][key]


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    n: int


def _weights(n: int, samples: int, seed: int) -> np.ndarray:
    """How often each recording is drawn in each bootstrap resample."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=samples).astype(float)


def _bounds(draws: np.ndarray, confidence: float) -> tuple[float, float]:
    tail = 100 * (1 - confidence) / 2
    return tuple(float(v) for v in np.percentile(draws, [tail, 100 - tail]))


def bootstrap_rate(errors, totals, samples: int | None = None, confidence: float | None = None,
                   seed: int | None = None) -> Interval:
    """Percentile bootstrap interval for a pooled rate (corpus WER or CER), resampling recordings."""
    e, t = np.asarray(errors, float), np.asarray(totals, float)
    if len(e) == 0:
        return Interval(np.nan, np.nan, np.nan, 0)
    if len(e) == 1:
        return Interval(float(e[0] / t[0]), np.nan, np.nan, 1)
    w = _weights(len(e), samples or _cfg("bootstrap_samples"), _cfg("seed") if seed is None else seed)
    return Interval(float(e.sum() / t.sum()), *_bounds((w @ e) / (w @ t), confidence or _cfg("confidence")), len(e))


def bootstrap_median(values, samples: int | None = None, seed: int | None = None) -> Interval:
    """Percentile bootstrap interval for a median. A few extreme recordings cannot move it."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return Interval(float(v[0]) if len(v) else np.nan, np.nan, np.nan, len(v))
    idx = np.random.default_rng(_cfg("seed") if seed is None else seed).integers(len(v), size=(samples or _cfg("bootstrap_samples"), len(v)))
    return Interval(float(np.median(v)), *_bounds(np.median(v[idx], axis=1), _cfg("confidence")), len(v))


def paired_rate_difference(errors_a, errors_b, totals, samples: int | None = None, seed: int | None = None) -> Interval:
    """Interval for pooled rate A - B on the same recordings: both are resampled together."""
    a, b, t = (np.asarray(v, float) for v in (errors_a, errors_b, totals))
    w = _weights(len(t), samples or _cfg("bootstrap_samples"), _cfg("seed") if seed is None else seed)
    return Interval(float((a - b).sum() / t.sum()), *_bounds((w @ (a - b)) / (w @ t), _cfg("confidence")), len(t))


def group_rate_difference(errors_a, totals_a, errors_b, totals_b, seed: int | None = None) -> Interval:
    """Interval for pooled rate A - B between two separate groups of recordings."""
    ea, ta, eb, tb = (np.asarray(v, float) for v in (errors_a, totals_a, errors_b, totals_b))
    seed, samples = _cfg("seed") if seed is None else seed, _cfg("bootstrap_samples")
    wa, wb = _weights(len(ea), samples, seed), _weights(len(eb), samples, seed + 1)
    draws = (wa @ ea) / (wa @ ta) - (wb @ eb) / (wb @ tb)
    return Interval(float(ea.sum() / ta.sum() - eb.sum() / tb.sum()), *_bounds(draws, _cfg("confidence")), len(ea) + len(eb))


def wilson(successes: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion; stays sensible for small counts."""
    if n == 0:
        return (np.nan, np.nan)
    z = sps.norm.ppf(0.5 + confidence / 2)
    p, d = successes / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def holm(pvalues) -> np.ndarray:
    """Holm step-down adjustment: controls the chance of any false positive."""
    p = np.asarray(pvalues, float)
    order, m = np.argsort(p), len(p)
    adjusted = np.minimum(1.0, np.maximum.accumulate(p[order] * (m - np.arange(m))))
    out = np.empty(m)
    out[order] = adjusted
    return out


def benjamini_hochberg(pvalues) -> np.ndarray:
    """False discovery rate adjustment, used when many correlations are screened."""
    p = np.asarray(pvalues, float)
    return sps.false_discovery_control(p, method="bh") if len(p) else p


def cliffs_delta(a, b) -> float:
    """P(a > b) - P(a < b). 0 means complete overlap, +/-1 means complete separation."""
    u = sps.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def delta_label(delta: float) -> str:
    d = abs(delta)     # thresholds from Romano et al. (2006)
    return "negligible" if d < 0.147 else "small" if d < 0.33 else "medium" if d < 0.474 else "large"


def rank_biserial(diff) -> float:
    """Matched-pairs effect size: share of rank sum favouring positive minus negative differences."""
    d = np.asarray(diff, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def describe(values) -> dict:
    v = np.asarray(values, float)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": len(v), "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan, "min": v.min(), "q1": q1,
            "median": med, "q3": q3, "p90": np.percentile(v, 90), "max": v.max(),
            "skewness": float(sps.skew(v)) if len(v) > 2 and v.std() > 0 else np.nan,
            "zero_share": float(np.mean(v == 0))}


def compare_models(df: pd.DataFrame) -> tuple[pd.DataFrame, dict | None]:
    """Paired comparison of every pair of models on recordings that all of them transcribed.

    Returns the pairwise table (paired bootstrap difference, Wilcoxon signed-rank with Holm
    correction, rank-biserial effect) and the Friedman omnibus test when there are 3+ models.
    """
    errors = df.pivot(index="recording_id", columns="model", values="errors").dropna()
    words = df.drop_duplicates("recording_id").set_index("recording_id")["ref_words"].loc[errors.index]
    wer = errors.div(words, axis=0)
    models = [m for m in df["model"].drop_duplicates() if m in errors]
    if len(errors) < 2 or len(models) < 2:
        return pd.DataFrame(), None
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            ci, diff = paired_rate_difference(errors[a], errors[b], words), (wer[a] - wer[b]).to_numpy()
            p = float(sps.wilcoxon(diff, zero_method="pratt").pvalue) if np.any(diff != 0) else 1.0
            rows.append({"model_a": a, "model_b": b, "n": ci.n, "wer_a": errors[a].sum() / words.sum(),
                         "wer_b": errors[b].sum() / words.sum(), "difference": ci.estimate, "ci_low": ci.low,
                         "ci_high": ci.high, "a_better": float(np.mean(diff < 0)), "b_better": float(np.mean(diff > 0)),
                         "ties": float(np.mean(diff == 0)), "rank_biserial": rank_biserial(diff), "p_value": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p_value"])
    omnibus = None
    if len(models) >= 3:
        chi2, p = sps.friedmanchisquare(*[wer[m] for m in models])
        omnibus = {"chi2": float(chi2), "p_value": float(p), "kendalls_w": float(chi2 / (len(wer) * (len(models) - 1))),
                   "n": len(wer), "models": len(models)}
    return table, omnibus


def compare_groups(df: pd.DataFrame, column: str) -> tuple[pd.DataFrame, dict | None]:
    """Corpus WER per group with intervals, plus a rank test between groups.

    Two groups: Mann-Whitney U and Cliff's delta. More: Kruskal-Wallis and epsilon squared.
    Groups below the configured minimum size are shown but not tested.
    """
    rows, samples, usable = [], [], []
    for name, g in df.dropna(subset=[column]).groupby(column, observed=True):
        ci = bootstrap_rate(g["errors"], g["ref_words"])
        enough = len(g) >= _cfg("min_group_size")
        rows.append({column: name, "n": len(g), "wer": ci.estimate, "ci_low": ci.low, "ci_high": ci.high,
                     "median_wer": g["wer"].median(), "cer": g["char_edits"].sum() / g["ref_chars"].sum(), "tested": enough})
        if enough:
            samples.append(g["wer"].to_numpy())
            usable.append((name, g))
    test = None
    if len(samples) == 2 and np.ptp(np.concatenate(samples)) > 0:
        (na, ga), (nb, gb) = usable
        delta = cliffs_delta(*samples)
        diff = group_rate_difference(ga["errors"], ga["ref_words"], gb["errors"], gb["ref_words"])
        test = {"test": "Mann-Whitney U", "p_value": float(sps.mannwhitneyu(*samples).pvalue), "effect": delta,
                "effect_name": "Cliff's delta", "effect_label": delta_label(delta), "groups": (na, nb),
                "difference": diff, "n": sum(map(len, samples))}
    elif len(samples) > 2 and np.ptp(np.concatenate(samples)) > 0:
        h, p = sps.kruskal(*samples)
        n = sum(map(len, samples))
        eps = float(h / (n - 1))
        label = "negligible" if eps < 0.01 else "small" if eps < 0.08 else "medium" if eps < 0.26 else "large"
        test = {"test": "Kruskal-Wallis", "p_value": float(p), "effect": eps, "effect_name": "epsilon squared",
                "effect_label": label, "groups": tuple(u[0] for u in usable), "difference": None, "n": n}
    return pd.DataFrame(rows), test


def correlations(df: pd.DataFrame, features: list[str], target: str = "wer") -> pd.DataFrame:
    """Spearman rank correlation with bootstrap intervals and false-discovery adjustment."""
    rows, rng = [], np.random.default_rng(_cfg("seed"))
    for f in features:
        pair = df[[f, target]].dropna().to_numpy(float)
        if len(pair) < 20 or np.ptp(pair[:, 0]) == 0 or np.ptp(pair[:, 1]) == 0:
            continue
        rho, p = sps.spearmanr(pair[:, 0], pair[:, 1])
        ranks = np.column_stack([sps.rankdata(pair[:, 0]), sps.rankdata(pair[:, 1])])
        idx = rng.integers(len(pair), size=(1000, len(pair)))      # ranks are kept, recordings resampled
        x, y = ranks[idx, 0], ranks[idx, 1]
        x, y = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))
        low, high = _bounds(draws[np.isfinite(draws)], _cfg("confidence"))
        rows.append({"feature": f, "n": len(pair), "rho": float(rho), "ci_low": low, "ci_high": high, "p_value": float(p)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_adjusted"] = benjamini_hochberg(out["p_value"])
        out = out.sort_values("rho", key=abs, ascending=False, ignore_index=True)
    return out


def error_rate_regression(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Quasi-Poisson regression of the error count with log(reference words) as offset.

    exp(coefficient) is a rate ratio: the factor by which WER changes per standard deviation of a
    numeric feature, or against the reference group, with the other features held constant.
    Robust (HC1) standard errors allow for more spread than a Poisson model expects.
    """
    import statsmodels.api as sm

    data = df[["errors", "ref_words", *numeric, *categorical]].dropna()
    numeric = [c for c in numeric if data[c].std() > 0]
    categorical = [c for c in categorical if data[c].nunique() > 1]
    k = len(numeric) + sum(data[c].nunique() - 1 for c in categorical)
    if not k or len(data) < 10 * (k + 1) or data["errors"].sum() == 0:
        return pd.DataFrame()
    x = (data[numeric] - data[numeric].mean()) / data[numeric].std()
    for c in categorical:
        x = x.join(pd.get_dummies(data[c].astype(str), prefix=c, prefix_sep=": ", drop_first=True, dtype=float))
    fit = sm.GLM(data["errors"], sm.add_constant(x), family=sm.families.Poisson(),
                 offset=np.log(data["ref_words"])).fit(cov_type="HC1")
    ci = np.exp(fit.conf_int())
    out = pd.DataFrame({"term": fit.params.index, "rate_ratio": np.exp(fit.params.to_numpy()), "ci_low": ci[0].to_numpy(),
                        "ci_high": ci[1].to_numpy(), "p_value": fit.pvalues.to_numpy(), "n": len(data)})
    # Variance inflation: how much of a factor the other factors already explain. Above 5 it cannot be separated.
    inflation = np.diag(np.linalg.pinv(np.corrcoef(x.to_numpy(), rowvar=False).reshape(k, k)))
    out["vif"] = [np.nan, *inflation]
    out.attrs["dispersion"] = float(fit.pearson_chi2 / fit.df_resid)
    return out[out["term"] != "const"].reset_index(drop=True)


def outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Recordings above Tukey's upper fence (Q3 + 1.5 IQR) within their language and model."""
    parts = []
    for _, g in df.groupby(["language", "model"]):
        q1, q3 = g["wer"].quantile([0.25, 0.75])
        parts.append(g[g["wer"] > q3 + 1.5 * (q3 - q1)].assign(fence=q3 + 1.5 * (q3 - q1)))
    return pd.concat(parts).sort_values("wer", ascending=False) if parts else df.head(0)


def concentration(errors) -> dict:
    """How unevenly errors are spread over recordings: Lorenz curve, Gini and top-decile share."""
    e = np.sort(np.asarray(errors, float))
    if e.sum() == 0:
        return {"gini": 0.0, "top10_share": 0.0, "x": np.array([0, 1.0]), "y": np.array([0, 1.0])}
    n, y = len(e), np.concatenate([[0], np.cumsum(e) / e.sum()])
    x = np.arange(n + 1) / n
    top = max(1, int(round(0.1 * n)))
    return {"gini": float(1 - np.sum((y[1:] + y[:-1]) / n)), "top10_share": float(e[-top:].sum() / e.sum()), "x": x, "y": y}


def category_association(errors: pd.DataFrame, group: str) -> dict | None:
    """Do error categories occur in different proportions between groups? Descriptive Cramer's V only:
    errors in one recording are dependent, so a chi-square p-value would overstate the evidence."""
    table = pd.crosstab(errors["category"], errors[group])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2 = sps.chi2_contingency(table, correction=False).statistic
    return {"cramers_v": float(np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))), "n": int(table.to_numpy().sum())}


def format_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
