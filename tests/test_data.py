import pytest

from fakeplays.data import load_events

ROWS = [
    "user_000001\t2009-04-08T01:57:47Z\taid1\tThe Dogs D'Amour\ttid1\tHow Do You Fall in Love Again",
    "user_000001\t2009-04-08T01:53:56Z\taid1\tThe Dogs D'Amour\ttid2\tWait Until I'm Dead",
    "user_000002\t2009-04-07T23:00:00Z\t\tNo MBID Artist\t\tUntitled \"quoted\" track",
    "user_000002\t2009-03-01T00:00:00Z\taid3\tOutside Window\ttid3\tToo Early",
    "user_000003\tnot-a-time\taid4\tBroken\ttid4\tBad Timestamp",
    "user_000003\t2009-04-08T00:00:00Z\taid5\t\ttid5\tMissing Artist",
    "user_000003\tonly\tthree",
]


@pytest.fixture
def tsv(tmp_path):
    path = tmp_path / "plays.tsv"
    path.write_text("\n".join(ROWS) + "\n")
    return path


def test_keeps_window_sorted_and_counts_dropped(tsv):
    df = load_events(tsv, "2009-04-07", "2009-04-09", chunksize=2)
    assert list(df["track"]) == ['Untitled "quoted" track', "Wait Until I'm Dead",
                                 "How Do You Fall in Love Again"]
    assert df["ts"].is_monotonic_increasing
    assert df["artist_id"].isna().sum() == 1  # missing MBID kept as NaN, not dropped
    assert df.attrs["dropped"] == 3  # bad timestamp, missing artist, short line


def test_end_is_exclusive(tsv):
    df = load_events(tsv, "2009-04-07T23:00:00", "2009-04-08T01:53:56")
    assert list(df["track"]) == ['Untitled "quoted" track']


def test_missing_file_and_empty_window(tmp_path, tsv):
    with pytest.raises(FileNotFoundError):
        load_events(tmp_path / "nope.tsv", "2009-01-01", "2009-02-01")
    with pytest.raises(ValueError):
        load_events(tsv, "2009-02-01", "2009-02-01")
