import pandas as pd
import pytest

from fakeplays.pairs import inject_pair, load_pair, next_month, run_pair


def test_next_month_crosses_years():
    assert next_month("2008-12") == "2009-01" and next_month("2006-04") == "2006-05"


def test_load_pair_reads_only_the_two_months(real, parts):
    pair = load_pair(parts, "2008-01")
    assert set(pair["ts"].dt.strftime("%Y-%m")) == {"2008-01", "2008-02"}
    assert len(pair) == 2 * len(real) and pair["ts"].is_monotonic_increasing
    # A pair across a quarter boundary reads both quarters.
    assert set(load_pair(parts, "2008-03")["ts"].dt.strftime("%Y-%m")) == {"2008-04"}
    with pytest.raises(ValueError):
        load_pair(parts, "2008-05")


def test_run_pair_scores_the_later_month(parts):
    pair = load_pair(parts, "2008-01")
    t = run_pair(pair, "2008-01", "crude", seed=0, n_campaigns=3, stream_share=0.03)
    assert {"behavioral", "textual", "combined"} <= set(t["scorer"])
    assert (t["test_month"] == "2008-02").all()
    assert (t["streams_per_campaign"] == round(0.03 * len(pair) / 2)).all()
    combined = t.set_index("scorer").loc["combined"]
    assert combined["average_precision"] > 2 * combined["test_bots"] / combined["test_accounts"]


def test_inject_pair_splits_at_the_test_month(parts):
    pair = load_pair(parts, "2008-01")
    labeled, split_at = inject_pair(pair, "2008-01", "mixed", seed=0, n_campaigns=2, stream_share=0.03)
    assert split_at == "2008-02-01"
    months = labeled.loc[labeled["is_injected"], "ts"].dt.strftime("%Y-%m")
    assert set(months) == {"2008-01", "2008-02"}
