import cloudpickle
import numpy as np
import pytest

pytest.importorskip("transformers")
from fakeplays.bert import BertTitleScorer, fit_title_model  # noqa: E402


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
