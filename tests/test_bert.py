import cloudpickle
import numpy as np
import pytest

pytest.importorskip("transformers")
from fakeplays.bert import BertTitleScorer, fit_title_model, release  # noqa: E402


def test_bert_scorer_pickles_to_a_cpu_copy():
    pos = [f"Zq{i} Xylo Vrr" for i in range(20)]
    neg = [f"Love Song {i}" for i in range(40)]
    score = fit_title_model(pos, neg, seed=0, max_negative=40, epochs=1)
    assert isinstance(score, BertTitleScorer)
    fit_device = next(score.model.parameters()).device.type
    strings = pos[:3] + neg[:3]
    copy = cloudpickle.loads(cloudpickle.dumps(score))
    assert copy.device.type == "cpu" and next(copy.model.parameters()).device.type == "cpu"
    assert next(score.model.parameters()).device.type == fit_device  # the original stays put
    expected = score.to("cpu")(strings)
    assert np.allclose(copy(strings), expected, atol=1e-5)
    assert len(score([])) == 0
    # Per-string cache: same scores, repeats served from the dict, warm state survives pickling.
    score.enable_cache()
    first = score(strings + strings[:2])
    assert np.allclose(first, np.r_[expected, expected[:2]], atol=1e-5)
    st = score.cache_stats()
    assert st["cached_strings"] == 6 and st["misses"] == 6 and st["hits"] == 2
    score(strings)
    assert score.cache_stats()["hits"] == 8 and score.cache_stats()["hit_rate"] == 8 / 14
    warm = cloudpickle.loads(cloudpickle.dumps(score))
    assert warm.cache_stats()["cached_strings"] == 6
    assert np.allclose(warm(strings), expected, atol=1e-5) and warm.cache_stats()["misses"] == 6
    assert score.enable_cache(False).cache is None and len(score([])) == 0
    # A model pickled before the cache existed unpickles with the cache off.
    old = cloudpickle.loads(cloudpickle.dumps(score))
    for k in ["cache", "hits", "misses"]:
        del old.__dict__[k]
    legacy = cloudpickle.loads(cloudpickle.dumps(old))
    assert legacy.cache is None and legacy.cache_stats()["cached_strings"] == 0
    assert np.allclose(legacy(strings), expected, atol=1e-5)


def test_fit_title_model_caps_positives(monkeypatch):
    seen = {}
    import fakeplays.bert as b

    class Tok:
        def __call__(self, text, **kw):
            seen["n"] = len(text)
            raise RuntimeError("stop after tokenizing")
    monkeypatch.setattr(b.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    monkeypatch.setattr(b.AutoModelForSequenceClassification, "from_pretrained",
                        lambda *a, **k: type("M", (), {"to": lambda self, d: self})())
    pos = [f"Gen {i}" for i in range(50)]
    neg = [f"Real {i}" for i in range(30)]
    with pytest.raises(RuntimeError):
        fit_title_model(pos, neg, max_positive=10, max_negative=5)
    assert seen["n"] == 15  # 10 positives + 5 negatives reach the tokenizer


def test_release_drops_the_model():
    pos = [f"Zq{i} Xylo" for i in range(10)]
    neg = [f"Love Song {i}" for i in range(20)]
    score = fit_title_model(pos, neg, seed=0, max_negative=20, epochs=1)
    release(score)
    assert score.model is None
