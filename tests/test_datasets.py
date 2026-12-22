import pandas as pd
import pytest

from asr_analytics.datasets import read_fleurs_tsv, sample_fleurs


def test_sampling_is_unique_balanced_and_reproducible():
    df = pd.DataFrame({"sentence_id": [str(i // 3) for i in range(90)], "duration": [10.0] * 80 + [40.0] * 10,
                       "gender": ["male" if i % 3 == 0 else "female" for i in range(90)]})
    a, b = sample_fleurs(df, 20, 28, 1), sample_fleurs(df, 20, 28, 1)
    assert a.equals(b) and len(a) == 20 and a["sentence_id"].is_unique
    assert a["gender"].value_counts().to_dict() == {"male": 10, "female": 10} and a["duration"].max() <= 28
    assert len(sample_fleurs(df, 1000, 28, 1)) == 27


def test_tsv_keeps_quotes_and_rejects_gaps(tmp_path):
    f = tmp_path / "t.tsv"
    f.write_text('7\t1.wav\tHe said "hi".\the said hi\tx\t16000\tMALE\n', encoding="utf-8")
    row = read_fleurs_tsv(f).iloc[0]
    assert row["reference"] == 'He said "hi".' and row["duration"] == 1 and row["gender"] == "male"
    f.write_text("7\t1.wav\t\t\tx\t16000\tMALE\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without"):
        read_fleurs_tsv(f)
