import functools

import numpy as np
import pandas as pd
import pytest

from fakeplays.detector import inject_monthly
from fakeplays.live import (child_rss_mb, ci95, experiment, fit, load_scorers, main, make_scorers,
                            pareto, recall_under_load, save_scorers, scorer_cost_ms,
                            threshold_at_fpr)
from fakeplays.serving import ProcessScorerPool


@pytest.fixture(scope="module")
def served(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    return fit(labeled, seed=0, split_at="2008-02-01")


def test_live_scorers_reproduce_offline_scores(served):
    test, models, requests = served
    cheap, full = make_scorers(models)
    for i in range(0, len(test), max(1, len(test) // 10)):
        assert cheap(requests[i]) == pytest.approx(test.loc[i, "p_behavioral"])
        assert full(requests[i]) == pytest.approx(test.loc[i, "p_combined"])


def test_recall_follows_which_scorer_served():
    test = pd.DataFrame({"label": [True, True, False, False], "fake_streams": [10, 30, 0, 0],
                         "p_behavioral": [0.9, 0.1, 0.2, 0.1], "p_combined": [0.9, 0.9, 0.2, 0.1]})
    full = recall_under_load(test, np.ones(4, bool), thr_cheap=0.5, thr_full=0.5)
    cheap = recall_under_load(test, np.zeros(4, bool), thr_cheap=0.5, thr_full=0.5)
    assert full == {"recall": 1.0, "stream_recall": 1.0, "fpr": 0.0}
    assert cheap["recall"] == 0.5 and cheap["stream_recall"] == 0.25


def test_threshold_keeps_fpr_within_target():
    rng = np.random.default_rng(0)
    label = rng.random(2000) < 0.2
    score = rng.random(2000) + label
    thr = threshold_at_fpr(label, score, 0.01)
    assert (score[~label] >= thr).mean() <= 0.01
    assert np.isnan(ci95([1.0])) and ci95([1.0, 1.0, 1.0]) == 0.0


def test_experiment_rows(served):
    test, models, requests = served
    cheap, full = make_scorers(models)
    runs = experiment(test, requests, cheap, full, loads=(0.5,), repeats=2, duration_s=0.3)
    assert len(runs) == 4 and set(runs["policy"]) == {"static", "backpressure"}
    assert runs["recall"].between(0, 1).all() and (runs.loc[runs["policy"] == "static", "full_share"] == 1).all()
    assert {"recall_100ms", "stream_recall_5000ms", "backend"} <= set(runs.columns)


def test_deadline_recall_counts_only_answers_in_time():
    test = pd.DataFrame({"label": [True, True, True, False], "fake_streams": [10, 30, 60, 0],
                         "p_behavioral": [0.9, 0.9, 0.9, 0.1], "p_combined": [0.9, 0.9, 0.9, 0.1]})
    lat = np.array([50.0, 700.0, np.nan, 10.0])  # the third request was dropped
    out = recall_under_load(test, np.ones(4, bool), 0.5, 0.5, latency_ms=lat, deadlines=(100, 1000))
    assert out["recall"] == 1.0
    assert out["recall_100ms"] == pytest.approx(1 / 3) and out["recall_1000ms"] == pytest.approx(2 / 3)
    assert out["stream_recall_100ms"] == pytest.approx(0.1)
    assert out["stream_recall_1000ms"] == pytest.approx(0.4)
    assert "recall_100ms" not in recall_under_load(test, np.ones(4, bool), 0.5, 0.5)


def test_pareto_marks_undominated_settings():
    runs = pd.DataFrame({"load": 1.5, "backend": ["thread", "thread", "thread", "process"],
                         "policy": ["static", "backpressure", "backpressure", "static"],
                         "high_ms": [50.0, 10.0, 50.0, 50.0],
                         "p99_ms": [9000.0, 300.0, 400.0, 200.0], "recall": [0.96, 0.6, 0.55, 0.9]})
    front = pareto(runs).set_index(["backend", "policy", "high_ms"])["pareto"].to_dict()
    assert front == {("thread", "static", 50.0): True, ("thread", "backpressure", 10.0): False,
                     ("thread", "backpressure", 50.0): False, ("process", "static", 50.0): True}


def test_process_pool_reproduces_offline_scores(served, tmp_path):
    test, models, requests = served
    path = tmp_path / "scorers.pkl"
    save_scorers(path, models, requests)
    with ProcessScorerPool(functools.partial(load_scorers, str(path)), workers=1) as pool:
        assert pool.n_requests == len(requests)
        for i in range(0, len(test), max(1, len(test) // 5)):
            assert pool.call(0, i, False) == pytest.approx(test.loc[i, "p_behavioral"])
            assert pool.call(0, i, True) == pytest.approx(test.loc[i, "p_combined"])
        cheap, full = make_scorers(models)
        runs = experiment(test, requests, cheap, full, loads=(0.5,), repeats=1, duration_s=0.3,
                          pool=pool, base_rps=20.0, deadlines=(100, 5000))
    assert set(runs["backend"]) == {"process"} and (runs["base_rps"] == 20.0).all()
    assert (runs["recall_100ms"] <= runs["recall_5000ms"]).all()
    assert (runs["recall_5000ms"] <= runs["recall"]).all()


def test_recall_reads_the_named_full_score_column():
    test = pd.DataFrame({"label": [True, True, False], "fake_streams": [10, 30, 0],
                         "p_behavioral": [0.1, 0.1, 0.1], "p_combined": [0.1, 0.1, 0.1],
                         "p_combined_bert": [0.9, 0.1, 0.1]})
    used = np.ones(3, bool)
    assert recall_under_load(test, used, 0.5, 0.5)["recall"] == 0.0
    out = recall_under_load(test, used, 0.5, 0.5, full_col="p_combined_bert")
    assert out["recall"] == 0.5 and out["stream_recall"] == 0.25


def test_scorer_cost_is_per_request():
    calls = []
    assert scorer_cost_ms(calls.append, list(range(10)), n=4) >= 0 and calls == [0, 1, 2, 3]


@pytest.fixture(scope="module")
def served_bert(real):
    two_months = pd.concat([real, real.assign(ts=real["ts"] + pd.Timedelta(days=31))], ignore_index=True)
    labeled = inject_monthly(two_months, "mixed", n_campaigns=4, streams_per_campaign=200, seed=0)
    return fit(labeled, seed=0, split_at="2008-02-01", bert=True)


def test_bert_full_scorer_on_cpu_reproduces_offline_scores(served_bert, tmp_path):
    test, models, requests = served_bert
    assert {"title", "stack", "title_bert", "stack_bert"} <= set(models)
    models["title_bert"].to("cpu")  # fit on MPS when present; MPS and CPU kernels differ slightly
    cheap, full = make_scorers(models, "bert")
    rows = range(0, len(test), max(1, len(test) // 5))
    for i in rows:
        assert cheap(requests[i]) == pytest.approx(test.loc[i, "p_behavioral"])
        assert full(requests[i]) == pytest.approx(test.loc[i, "p_combined_bert"], abs=2e-3)
    path = tmp_path / "scorers.pkl"
    save_scorers(path, models, requests, "bert")
    with ProcessScorerPool(functools.partial(load_scorers, str(path)), workers=1) as pool:
        assert all(r is not None and r > 100 for r in child_rss_mb(pool))
        for i in rows:
            assert pool.call(0, i, True) == pytest.approx(full(requests[i]), abs=1e-5)
        runs = experiment(test, requests, cheap, full, loads=(0.5,), repeats=1, duration_s=0.3,
                          pool=pool, base_rps=20.0, full_col="p_combined_bert", policies=("static",))
    # A short run may hold no bot request, so check the false-positive rate, which needs real ones.
    assert (runs["requests"] > 0).all() and (runs["full_share"] == 1).all()
    assert runs["fpr"].between(0, 1).all()


def test_main_serves_a_month_pair_without_trigger_sweep(parts, tmp_path, capsys):
    args = ["--parts", str(parts), "--pair", "2008-01", "--level", "crude", "--out", str(tmp_path),
            "--loads", "0.5", "--repeats", "1", "--duration", "0.2", "--trigger-loads",
            "--capacity-seconds", "0.3", "--fit-cache", str(tmp_path / "fit.pkl")]
    main(args)
    assert (tmp_path / "fit.pkl").exists() and "fit read from" not in capsys.readouterr().out
    main(args)  # the second run reads the fit instead of refitting
    assert "fit read from" in capsys.readouterr().out
    runs = pd.read_csv(tmp_path / "load_runs.csv")
    assert set(runs["policy"]) == {"static", "backpressure"} and set(runs["load"]) == {0.5}
    assert not (tmp_path / "pareto.csv").exists()
    costs = pd.read_csv(tmp_path / "costs.csv")
    assert list(costs["scorer"]) == ["cheap", "full_ngram"]
