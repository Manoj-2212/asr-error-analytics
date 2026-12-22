# Methodology

## Data

**FLEURS** (Google Research, CC BY 4.0) contains volunteers reading Wikipedia sentences in 102 languages. This project uses the official *test* split of three languages: US English, Latin American Spanish and Hindi.

| Decision | Reason |
|---|---|
| FLEURS instead of LibriSpeech | LibriSpeech covers English audiobooks only and its transcripts have no capitals, digits or punctuation. FLEURS has the same sentences across languages, original formatting and speaker gender, so names and numbers can be analysed. |
| One recording per sentence | Several people read each FLEURS sentence. Counting the same text repeatedly would make intervals too narrow. |
| Balanced speaker gender, where possible | Needed for a fair group comparison. |
| Up to 28 seconds | Whisper sees at most 30 seconds at a time. |
| Fixed random seed | The sample can be rebuilt exactly. |

FLEURS does **not** label accent, speaker identity or recording device. The application therefore makes no accent claims about FLEURS. If your own upload has an accent, speaker or device column, choose it as the group column and the Performance page compares those groups.

## Transcription

Whisper runs through sherpa-onnx, which executes the original OpenAI weights converted to ONNX. The language is always given to the model, never detected, so a language-detection mistake cannot look like a transcription mistake. Decoding is greedy.

**The token limit matters.** sherpa-onnx stops after 6 output tokens per second of audio by default. That is enough for English. Hindi characters take several tokens each, so the default cut Hindi transcripts in the middle and would have produced false deletions. The limit is raised in `config/default.yaml` to 440 tokens per chunk.

**No fallback decoding.** OpenAI's own package retries with other settings when output repeats itself. This engine does not. Small models can therefore fall into loops. The application counts these runaway outputs and reports WER with and without them. How long a loop runs depends on the token limit, so for models with many loops the figure without them is steadier.

## Text normalization

WER compares words, so formatting differences must be removed first. Both texts pass through the same steps:

1. Unicode NFKC, lower case, punctuation and symbols removed.
2. Digits of any script become 0 to 9. Thousands separators are removed.
3. English only: spelled-out numbers become digits, UK spelling becomes US spelling, contractions are expanded. The number and spelling tables come from OpenAI's Whisper repository (MIT licence).

Two steps differ from OpenAI's normalizer on purpose:

- **Vowel signs are kept.** OpenAI's basic normalizer replaces combining marks with spaces. In Hindi that cuts words apart at each vowel sign and changes the word count that WER divides by.
- **Text in parentheses is kept.** FLEURS speakers read it aloud. Removing it from the reference only would create false insertions.

The Model evaluation page shows WER for raw text, basic and standard normalization, so the effect is visible.

Spanish and Hindi number words are *not* converted to digits. "25" against "veinticinco" counts as an error there and is labelled Number.

## Alignment and metrics

Words are aligned by minimum edit distance (dynamic programming). Every operation costs 1.

- **WER** = (substitutions + deletions + insertions) / reference words. It can exceed 100%, because a model can insert any number of words.
- **CER** = the same on characters, spaces included.
- **Corpus WER** adds up errors and words over all recordings, then divides. This is the headline figure.
- **Mean WER** averages the recordings' own rates. Short recordings weigh as much as long ones.
- **Real-time factor** = decoding time / audio length. Below 1 is faster than real time.

Often several alignments have the same number of errors. WER is the same for all of them, but the word pairs differ. Ties are broken by letter similarity, so "a farm" heard as "form" pairs *form* with *farm* and counts *a* as deleted. Tests check the edit counts against an exhaustive search and against the jiwer library.

## Error taxonomy

Each error gets one category: the first matching rule from this list. The label describes what the text shows. It is not a verified cause.

| # | Category | Rule | Severity |
|---|---|---|---|
| 1 | Repetition loop | The word lies in a stretch where the output repeats itself: 1-2 words at least 4 times in a row, or a phrase of 3-60 words at least 3 times. | critical |
| 2 | Wrong script | The output word is written in a different alphabet than the language uses (Latin letters in Hindi, for example). | critical |
| 3 | Word boundary | Neighbouring errors contain the same letters once spaces are removed ('every one' / 'everyone'). | minor |
| 4 | Truncated ending | The word is one of 3 or more consecutive deletions that reach the end of the reference. | critical |
| 5 | Number | Either word contains a digit or is in the language's list of number words. | critical |
| 6 | Spelling variant | The words are identical after accents, nukta and nasal marks are removed. | minor |
| 7 | Name or proper noun | The reference word is capitalised in the middle of a sentence. Only for languages where capitals mark names. | major |
| 8 | Function word swap | Both words are in the language's list of articles, prepositions and similar words ('in' / 'and'). | minor |
| 9 | Word ending | The words share their first 3+ letters, covering at least 60% of the longer word, and differ only after that. | minor |
| 10 | Similar sound or form | English: same Metaphone code. All languages: at least 60% character similarity. | major |
| 11 | Different word | A substitution that none of the rules above explains. | major |
| 12 | Repeated word | The missing or extra word equals the word right next to it. | minor |
| 13 | Missing function word | A deleted word from the language's list of articles, prepositions and similar words. | minor |
| 14 | Missing content word | Any other deleted word. | major |
| 15 | Extra function word | An inserted word from the function-word list. | minor |
| 16 | Extra content word | Any other inserted word. | major |

Known weaknesses of the rules:

- Capital letters reveal names only inside a sentence, and also mark other words, such as "Internet" or titles. Hindi has no capitals, so names are not detected there.
- "Similar sound or form" uses Metaphone for English and letter similarity elsewhere. Letter similarity is not the same as sound.
- Severity is a fixed rating per category, not a human judgement of each error.

**Automatic and manual labels are kept apart.** In the Transcript inspector you can confirm or correct a label. Reviews are stored in their own table and yield an agreement rate with an interval. No manual reviews ship with the project.

## Audio measurements

| Measurement | Definition |
|---|---|
| Loudness, peak | RMS and maximum level relative to digital full scale (dBFS) |
| Silence | Share of 25 ms frames more than 35 dB below the loud speech level (95th percentile of the recording) |
| Clipping | Runs of 3 or more samples at the file's own peak, when that peak is near full scale |
| Bandwidth | Frequency below which 99% of the energy lies |
| Estimated SNR | Power of speech frames against the quietest 10% of frames |

The silence threshold is relative, because many FLEURS recordings are very quiet. A fixed threshold would call soft speech silence.

SNR is an **estimate**. It needs pauses. The noise experiment provides recordings with a known SNR, and the Audio quality lab plots the estimate against it. It ranks recordings correctly but reads too high when noise is strong.

## Noise experiment

40 English recordings are mixed with pink noise and with babble (six other FLEURS voices) at 20, 10, 5 and 0 dB SNR. The same noise is used at every level, so only loudness changes. These 320 files are stored as `artificial` and appear only in the noise experiment.

This is the only place where the project speaks of a cause: each noisy copy is compared with its own original, and noise is the only difference. Correlations in natural recordings are described as associations.

## Statistics

The recording is the unit of analysis, because errors inside one recording are not independent.

| Question | Method |
|---|---|
| How certain is a WER? | Percentile bootstrap, 2,000 resamples of whole recordings |
| Is model A better than B? | Paired bootstrap for the difference, Wilcoxon signed-rank test, Holm correction, rank-biserial effect size |
| Do several models differ? | Friedman test, Kendall's W |
| Do groups differ? | Mann-Whitney U with Cliff's delta, or Kruskal-Wallis with epsilon squared |
| Does audio relate to WER? | Spearman correlation with bootstrap interval, false-discovery correction |
| Which factors matter together? | Poisson regression with reference words as exposure and robust errors |
| Which words are hard? | Error rate per word with Wilson interval, ranked by the lower bound |

t-tests are not used: WER per recording is skewed, bounded at zero and has many exact zeros.

## Limits

- Read sentences are easier than conversation. Do not transfer these numbers to calls or meetings.
- Whisper's training data is not public. It is unknown whether FLEURS sentences or their Wikipedia sources were in it.
- FLEURS hides speaker identity. Recordings can share a voice, so intervals are somewhat too narrow.
- int8 weights are used unless stated. The base model was also run with fp32 weights on English to measure the difference.
