"""Load a time window of the Last.fm-1K listening log.

The raw file is ``userid-timestamp-artid-artname-traid-traname.tsv`` (19.15M rows, 992 users,
see the dataset README). It is sorted by user, newest first, so a time window has to be cut by
scanning the whole file; it is read in chunks to keep memory flat.
"""

import csv
from pathlib import Path

import pandas as pd

COLUMNS = ["user_id", "ts", "artist_id", "artist", "track_id", "track"]


def load_events(path, start, end, chunksize=1_000_000):
    """Return the plays with ``start <= ts < end``, sorted by time.

    ``start`` and ``end`` are anything ``pd.Timestamp`` accepts and are read as UTC.
    Rows whose timestamp cannot be parsed or that have no artist or track name (including short
    lines, which pandas pads with missing values) are dropped;
    the number dropped is returned in ``df.attrs["dropped"]`` so the slice can be reported
    honestly.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    if start >= end:
        raise ValueError(f"empty window: {start} >= {end}")

    kept, dropped = [], 0
    reader = pd.read_csv(
        path, sep="\t", header=None, names=COLUMNS, dtype=str, quoting=csv.QUOTE_NONE,
        on_bad_lines="skip", chunksize=chunksize, keep_default_na=False, na_values=[""],
    )
    for chunk in reader:
        chunk["ts"] = pd.to_datetime(chunk["ts"], utc=True, errors="coerce", format="%Y-%m-%dT%H:%M:%SZ")
        bad = chunk["ts"].isna() | chunk["artist"].isna() | chunk["track"].isna()
        dropped += int(bad.sum())
        chunk = chunk[~bad]
        kept.append(chunk[(chunk["ts"] >= start) & (chunk["ts"] < end)])

    df = pd.concat(kept, ignore_index=True).sort_values(["ts", "user_id"], kind="stable")
    df = df.reset_index(drop=True)
    df.attrs["dropped"] = dropped
    return df
