import pandas as pd
import pytest

from fakeplays.pairs import load_pair, next_month, run_pair


@pytest.fixture(scope="module")
def parts(real, tmp_path_factory):
    """``real`` (Jan 2008) and copies a month and three months later, as per-quarter parts."""
    root = tmp_path_factory.mktemp("quarters")
    for days, q in [(0, "2008Q1"), (31, "2008Q1"), (91, "2008Q2")]:
        (root / q).mkdir(exist_ok=True)
        real.assign(ts=real["ts"] + pd.Timedelta(days=days)).to_parquet(root / q / f"part-{days:03d}.parquet")
    return root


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
