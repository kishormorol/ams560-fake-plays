import pandas as pd

from fakeplays.full import load_quarter, partition, run_quarter
from fakeplays.inject import LEVELS


def test_partition_by_quarter_and_drop_bad_rows(real, tmp_path):
    rows = real.assign(ts=real["ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    late = rows.iloc[:10].assign(ts="2008-04-02T10:00:00Z")
    tsv = tmp_path / "plays.tsv"
    pd.concat([rows, late]).to_csv(tsv, sep="\t", header=False, index=False)
    with open(tsv, "a") as f:
        f.write("user_x\tnot-a-time\ta\tA\tt\tT\n")
    dropped = partition(tsv, tmp_path / "q", chunksize=500)
    assert dropped == 1
    q1, q2 = load_quarter(tmp_path / "q", "2008Q1"), load_quarter(tmp_path / "q", "2008Q2")
    assert len(q1) == len(real) and len(q2) == 10
    assert q1["ts"].is_monotonic_increasing


def test_run_quarter_scales_campaigns(real):
    rows = run_quarter(real, "2008Q1", stream_share=0.05, n_campaigns=2)
    assert [r["level"] for r in rows] == list(LEVELS)
    assert all(r["streams_per_campaign"] == max(round(0.05 * len(real)), 100) for r in rows)
    assert all(r["max_check_error"] < 1e-9 for r in rows)


def test_run_quarter_levels_and_spread_tracks(real):
    rows = run_quarter(real, "2008Q1", stream_share=0.05, n_campaigns=2, levels=["crude", "subtle"],
                       spread_tracks=True)
    assert [r["level"] for r in rows] == ["crude", "subtle"]
    assert all(r["max_check_error"] < 1e-9 for r in rows)
