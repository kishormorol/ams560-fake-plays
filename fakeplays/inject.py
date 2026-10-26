"""Inject labeled bot campaigns into a real listening slice.

A campaign is one fraudulent artist with a handful of tracks, streamed by a set of bot accounts.
Three subtlety levels vary the behavioral and the textual signal together:

- ``crude``  — few bots, one synchronized burst, a play every ~32 s, only campaign tracks,
  templated titles ("Lofi Chill Beats 37").
- ``medium`` — more bots, staggered sessions at song-length pace, 30% cover plays of popular
  real tracks, titles made of real title words in random order.
- ``subtle`` — many bots whose gaps, session lengths and session start times are resampled
  from real users, 70% cover plays drawn by real popularity, titles from a word-level Markov
  chain trained on real titles.

Every injected row carries ``is_injected=True``, its ``campaign_id`` and ``level``; real rows
carry ``is_injected=False``. Bot and campaign ids never collide with real ids.
"""

import numpy as np
import pandas as pd

LEVELS = ("crude", "medium", "subtle")

# Behavior per level: bots per campaign, share of plays that are campaign tracks, and how the
# timing is drawn. Shares and bot counts are design choices for the subtlety sweep, not
# measurements.
PROFILES = {
    "crude": {"bots": 5, "campaign_share": 1.0},
    "medium": {"bots": 20, "campaign_share": 0.7},
    "subtle": {"bots": 50, "campaign_share": 0.3},
}
SESSION_GAP = pd.Timedelta(minutes=30)  # a pause longer than this starts a new session

_TEMPLATE_WORDS = ["Lofi", "Chill", "Sleep", "Study", "Relaxing", "Ambient", "Focus", "Rain"]
_TEMPLATE_NOUNS = ["Beats", "Vibes", "Sounds", "Music", "Waves", "Mix"]


def real_sessions(real):
    """Per-user within-session gaps (s), session lengths (plays) and session start times."""
    df = real.sort_values(["user_id", "ts"])
    gap = df.groupby("user_id")["ts"].diff()
    new_session = gap.isna() | (gap > SESSION_GAP)
    session_id = new_session.cumsum()
    gaps = gap[~new_session].dt.total_seconds().to_numpy()
    lengths = session_id.value_counts().to_numpy()
    starts = df.loc[new_session, "ts"].to_numpy()
    return gaps[gaps > 0], lengths, starts


def _markov_titles(titles, n, rng, max_words=6):
    chain = {}
    for title in titles:
        words = ["<s>"] + title.split() + ["</s>"]
        for a, b in zip(words, words[1:]):
            chain.setdefault(a, []).append(b)
    out = []
    while len(out) < n:
        word, words = "<s>", []
        while len(words) < max_words:
            word = chain[word][rng.integers(len(chain[word]))]
            if word == "</s>":
                break
            words.append(word)
        title = " ".join(words)
        if title and title not in titles:  # a copy of a real title is not a generated one
            out.append(title)
    return out


def generate_titles(level, n, real_titles, rng):
    """``n`` track titles whose realism rises with the subtlety level."""
    if level == "crude":
        return [f"{rng.choice(_TEMPLATE_WORDS)} {rng.choice(_TEMPLATE_WORDS)} "
                f"{rng.choice(_TEMPLATE_NOUNS)} {rng.integers(1, 100)}" for _ in range(n)]
    if level == "medium":
        vocab = sorted({w for t in real_titles for w in t.split() if w.isalpha()})
        return [" ".join(rng.choice(vocab, size=rng.integers(2, 5))) for _ in range(n)]
    if level == "subtle":
        return _markov_titles(set(real_titles), n, rng)
    raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")


def _bot_timestamps(level, n_plays, window, campaign_start, sessions, rng):
    start, end = window
    if level == "crude":
        gaps = rng.uniform(30, 35, n_plays)
        t0 = campaign_start
    elif level == "medium":
        gaps = rng.uniform(150, 260, n_plays)
        session_len = rng.integers(40, 121)
        breaks = np.arange(n_plays) % session_len == 0
        gaps[breaks] = rng.uniform(4, 12, breaks.sum()) * 3600
        t0 = campaign_start + pd.Timedelta(hours=rng.uniform(0, 2))
    else:
        real_gaps, real_lengths, real_starts = sessions
        gaps = rng.choice(real_gaps, n_plays)
        ts, i = [], 0
        while i < n_plays:
            length = int(rng.choice(real_lengths))
            s0 = pd.Timestamp(rng.choice(real_starts))
            offsets = np.concatenate([[0], np.cumsum(gaps[i:i + length - 1])])
            ts.extend(s0 + pd.to_timedelta(offsets, unit="s"))
            i += length
        ts = pd.DatetimeIndex(ts[:n_plays])
        return ts[(ts >= start) & (ts < end)]
    ts = t0 + pd.to_timedelta(np.cumsum(gaps), unit="s")
    return ts[(ts >= start) & (ts < end)]


def inject(real, level, n_campaigns=10, streams_per_campaign=5000, tracks_per_campaign=8, seed=0):
    """Return ``real`` plus injected campaigns at one subtlety level, labeled and time-sorted.

    ``streams_per_campaign`` is the target number of plays of the campaign's own tracks; the
    cover plays of real tracks come on top of it. Plays that would fall outside the slice's
    window are dropped, so a campaign can land a little under its target.
    """
    if level not in PROFILES:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    if real.empty:
        raise ValueError("cannot inject into an empty slice")
    rng = np.random.default_rng(seed)
    profile = PROFILES[level]
    window = (real["ts"].min(), real["ts"].max() + pd.Timedelta(seconds=1))
    sessions = real_sessions(real)
    real_titles = real["track"].drop_duplicates().tolist()
    popularity = real.groupby(["artist_id", "artist", "track_id", "track"], dropna=False).size()
    cover_pool = popularity.reset_index()[["artist_id", "artist", "track_id", "track"]]
    cover_p = (popularity / popularity.sum()).to_numpy()
    span = (window[1] - window[0]).total_seconds()

    rows = []
    for c in range(n_campaigns):
        cid = f"{level}_{c:02d}"
        artist = generate_titles(level, 1, real_titles, rng)[0]
        titles = generate_titles(level, tracks_per_campaign, real_titles, rng)
        # A crude campaign fires all bots at one moment, so it starts late enough to fit.
        campaign_start = window[0] + pd.Timedelta(seconds=rng.uniform(0, span * 0.5))
        per_bot = int(np.ceil(streams_per_campaign / profile["bots"] / profile["campaign_share"]))
        for b in range(profile["bots"]):
            ts = _bot_timestamps(level, per_bot, window, campaign_start, sessions, rng)
            is_campaign = rng.random(len(ts)) < profile["campaign_share"]
            pick = rng.integers(len(titles), size=len(ts))
            cover = cover_pool.iloc[rng.choice(len(cover_pool), size=len(ts), p=cover_p)]
            rows.append(pd.DataFrame({
                "user_id": f"bot_{cid}_{b:02d}",
                "ts": ts,
                "artist_id": np.where(is_campaign, f"fake_artist_{cid}", cover["artist_id"].to_numpy()),
                "artist": np.where(is_campaign, artist, cover["artist"].to_numpy()),
                "track_id": np.where(is_campaign, [f"fake_track_{cid}_{k}" for k in pick], cover["track_id"].to_numpy()),
                "track": np.where(is_campaign, [titles[k] for k in pick], cover["track"].to_numpy()),
                "campaign_id": cid,
                "campaign_track": is_campaign,
            }))

    fake = pd.concat(rows, ignore_index=True)
    fake["is_injected"], fake["level"] = True, level
    labeled = real.assign(is_injected=False, campaign_id=None, campaign_track=False, level=None)
    out = pd.concat([labeled, fake], ignore_index=True)
    return out.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)
