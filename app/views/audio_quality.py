import pandas as pd
import streamlit as st
import ui

from asr_analytics import charts, stats
from asr_analytics.analysis import FEATURE_LABELS, QUALITY_FEATURES, audio_only
from asr_analytics.audio import AudioError, load_audio
from asr_analytics.datasets import resolve
from asr_analytics.insights import model_label
from asr_analytics.quality import HOP_SECONDS, QUALITY_COLUMNS, frame_db, silence_threshold

s = ui.page("Audio quality lab", "Signal measurements of every recording, how they relate to accuracy, and a controlled noise experiment.")
if s.dataset is None:
    ui.require_results(s)
r = s.recordings.dropna(subset=["duration_s"])
if r.empty:
    st.info("This dataset has no audio.")
    st.stop()
names = ["Natural recordings", "Relation to accuracy", "Noise experiment", "Single recording"]
tab_dist, tab_rel, tab_noise, tab_one = st.tabs(names)

with tab_dist:
    st.caption(f"{len(r)} recordings as published or uploaded, without any processing.")
    ui.tiles([
        ("Median duration", f"{r['duration_s'].median():.1f} s", f"{r['duration_s'].min():.1f} to {r['duration_s'].max():.1f} s"),
        ("Sampling rate", ", ".join(f"{x / 1000:g} kHz" for x in sorted(r["sample_rate"].unique())[:3]), "Whisper uses 16 kHz"),
        ("Median estimated SNR", f"{r['snr_db'].median():.0f} dB", f"Not measurable for {int(r['snr_db'].isna().sum())} recordings"),
        ("With clipping", f"{int((r['clipping_pct'] > 0).sum())}", "Flat peaks near full scale"),
        ("Very quiet", f"{int((r['rms_dbfs'] < -40).sum())}", "Loudness below -40 dBFS"),
    ])
    cols = st.columns(2, gap="large")
    for i, key in enumerate(("snr_db", "rms_dbfs", "silence_pct", "duration_s")):
        with cols[i % 2]:
            st.subheader(QUALITY_COLUMNS[key])
            ui.chart(charts.histogram(r[key], QUALITY_COLUMNS[key]), f"aq_{key}")
    st.dataframe(r[list(QUALITY_COLUMNS)].rename(columns=QUALITY_COLUMNS).describe().T.round(2), width="stretch")

with tab_rel:
    if s.results.empty:
        st.info("Relating audio to accuracy needs reference transcripts. This dataset has none, so no accuracy is shown.")
        only = audio_only()
        ui.table(only[only["dataset"] == s.dataset][["recording_id", "model", "hypothesis"]], labels={"recording_id": "Recording", "model": "Model", "hypothesis": "Transcription (not scored)"})
    else:
        table = ui.compute("correlations", s.results, QUALITY_FEATURES)
        if table.empty:
            st.info("At least 20 recordings are needed to estimate a relationship.")
        else:
            left, right = st.columns([4, 5], gap="large")
            with left:
                st.subheader("Rank correlation with WER")
                st.caption(f"{s.label}. Spearman rho with 95% bootstrap intervals.")
                shown = table.assign(label=table["feature"].map(FEATURE_LABELS))
                ui.chart(charts.rate_intervals(shown, "label", "rho", "Spearman rho", count="n", fmt="+.2f", reference=(0, "No relation")), "aq_rho")
            with right:
                feature = st.selectbox("Measurement", table["feature"], format_func=FEATURE_LABELS.get)
                ui.chart(charts.scatter(s.results, feature, FEATURE_LABELS[feature]), "aq_scatter")
                hit = table.set_index("feature").loc[feature]
                st.markdown(f"Rho {hit.rho:+.2f} (95% CI {hit.ci_low:+.2f} to {hit.ci_high:+.2f}), n = {int(hit.n)}, "
                            f"{stats.format_p(hit.p_adjusted)} after false-discovery correction.")
            st.info("These recordings were not manipulated. A correlation here can come from the speaker, the microphone or the sentence, "
                    "so it is not proof that the measurement causes errors. The noise experiment tests one cause directly.")

with tab_noise:
    curve = ui.compute("noise_curve", s.all_results[s.all_results["dataset"] == s.dataset])
    if curve.empty:
        st.info("No artificially modified recordings exist for this dataset. The experiment ships with FLEURS.")
    else:
        n = int(curve["recordings"].max())
        st.warning(f"Artificial recordings: noise was added by this project to {n} English FLEURS recordings. They are excluded from every other page.",
                   icon=":material/science:")
        st.subheader("Accuracy as noise gets louder")
        st.caption("Pink noise resembles steady room noise. Babble is six other FLEURS voices talking at once. 95% bootstrap intervals.")
        measure = st.radio("Measure", ["Median recording", "Corpus WER"], horizontal=True,
                           captions=["Typical recording. Not moved by a few runaway outputs.", "All words pooled. Runaway outputs dominate it."])
        ui.chart(charts.noise_lines(curve, "wer" if measure == "Corpus WER" else "median_wer"), "aq_noise")
        effects = ui.compute("noise_effects", s.all_results[s.all_results["dataset"] == s.dataset])
        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Corpus WER added by noise")
            ui.table(effects.assign(model=effects["model"].map(model_label)), percent=("wer_increase", "ci_low", "ci_high"),
                     labels={"model": "Model", "noise_type": "Noise", "target_snr": "SNR (dB)", "n": "Pairs", "wer_increase": "WER increase", "ci_low": "CI low", "ci_high": "CI high"})
            st.caption("Each noisy copy is compared with its own original. Noise is the only thing that changed, so an interval above zero is an effect of noise. Where the interval includes zero, the experiment cannot tell. Runaway outputs in the originals or the copies make some intervals very wide.")
        with right:
            st.subheader("Can the SNR estimate be trusted?")
            rec = s.all_recordings
            ui.chart(charts.snr_validation(rec[(rec["dataset"] == s.dataset) & (rec["condition"] == "artificial")]), "aq_snr")
            st.caption("Median and 10th to 90th percentile of the estimate on recordings whose true SNR is known. "
                       "Read SNR as a ranking where the lines rise, not as an exact value.")

with tab_one:
    pool = s.all_recordings[(s.all_recordings["dataset"] == s.dataset) & (s.all_recordings["language"] == s.language)].dropna(subset=["duration_s"])
    artificial = st.toggle("Show artificial noise copies", disabled=not (pool["condition"] == "artificial").any())
    pool = pool[pool["condition"] == ("artificial" if artificial else "natural")]
    names = {x.recording_id: (f"{x.noise_type}, {x.target_snr:.0f} dB: " if artificial else "") + str(x.reference if pd.notna(x.reference) else x.recording_id)[:100] for x in pool.itertuples()}
    rid = st.selectbox("Recording", list(names), format_func=names.get)
    rec = pool[pool["recording_id"] == rid].iloc[0]
    try:
        samples, rate = load_audio(resolve(rec["audio_path"]))
    except AudioError as exc:
        st.error(str(exc))
        st.stop()
    ui.play(rec["audio_path"], "quality")
    levels = frame_db(samples, rate)
    st.markdown("**Loudness over time**")
    ui.chart(charts.loudness(levels, HOP_SECONDS, silence_threshold(levels)), "aq_level")
    st.markdown("**Spectrogram**")
    ui.chart(charts.spectrogram(samples, rate), "aq_spec")
    ui.tiles([(QUALITY_COLUMNS[k], "Not measurable" if rec[k] != rec[k] or rec[k] is None else f"{rec[k]:,.1f}", "") for k in QUALITY_COLUMNS])
