"""Inject labeled bot campaigns into a real listening slice.

A campaign is one fraudulent artist with a handful of tracks, streamed by a set of bot accounts.
Three subtlety levels vary the behavioral and the textual signal together:

- ``crude``  — few bots, one synchronized burst, a play every ~32 s, only campaign tracks,
  templated titles ("Lofi Chill Beats 37").
- ``medium`` — more bots, staggered sessions at song-length pace, 30% cover plays of popular
  real tracks, titles made of real title words in random order.
- ``subtle`` — each bot replays a real user's own listening from the slice, shifted by whole
  weeks, with a share of its plays switched to campaign tracks. That share is drawn from how much
  real users favor their top artist, so volume, timing, diversity and concentration all look like a
  real account. Titles come from a word-level Markov chain trained on real titles.
- ``mixed``  — the complementarity test: campaigns alternate between ``subtle`` behavior with
  ``crude`` titles and ``medium`` behavior with ``subtle`` titles (see ``MIXED``), so each
  signal alone can catch only half of them.
- ``llm``    — ``subtle`` behavior with titles from a pool an LLM wrote (``resources/llm_titles.txt``),
  so the text is the only thing that could give the bots away.

Every injected row carries ``is_injected=True``, its ``campaign_id`` and ``level``; real rows
carry ``is_injected=False``. Bot and campaign ids never collide with real ids.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ("crude", "medium", "subtle", "mixed", "llm")

# Behavior per level: bots per campaign and the share of their plays that are campaign tracks.
# These are design choices for the subtlety sweep, not measurements. ``subtle`` takes both from
# the real users instead (see ``_mimic_bots``).
PROFILES = {
    "crude": {"bots": 5, "campaign_share": 1.0},
    "medium": {"bots": 20, "campaign_share": 0.7},
    "subtle": None,
}
# ``mixed`` campaigns as (behavior level, title level): even-numbered campaigns take the first.
MIXED = (("subtle", "crude"), ("medium", "subtle"))
LLM_TITLES = Path(__file__).parent / "resources" / "llm_titles.txt"
MIN_TEMPLATE_PLAYS = 20  # real users with fewer plays in the slice are not copied

_TEMPLATE_WORDS = ["Lofi", "Chill", "Sleep", "Study", "Relaxing", "Ambient", "Focus", "Rain"]
_TEMPLATE_NOUNS = ["Beats", "Vibes", "Sounds", "Music", "Waves", "Mix"]


def _markov_titles(titles, n, rng, max_words=6):
    chain = {}
    for title in sorted(titles):  # a set's order changes per process; sorting keeps runs reproducible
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


@lru_cache(maxsize=1)
def _llm_pool():
    lines = (line.strip() for line in LLM_TITLES.read_text(encoding="utf-8").splitlines())
    return tuple(dict.fromkeys(line for line in lines if line and not line.startswith("#")))


def generate_titles(level, n, real_titles, rng, part=None):
    """``n`` track titles whose realism rises with the subtlety level.

    ``llm`` draws from the LLM-written pool without replacement. ``part`` picks one of two
    disjoint halves of that pool, so a train period and a test period never share a title.
    """
    if level == "crude":
        return [f"{rng.choice(_TEMPLATE_WORDS)} {rng.choice(_TEMPLATE_WORDS)} "
                f"{rng.choice(_TEMPLATE_NOUNS)} {rng.integers(1, 100)}" for _ in range(n)]
    if level == "medium":
        vocab = sorted({w for t in real_titles for w in t.split() if w.isalpha()})
        return [" ".join(rng.choice(vocab, size=rng.integers(2, 5))) for _ in range(n)]
    if level == "subtle":
        return _markov_titles(set(real_titles), n, rng)
    if level == "llm":
        pool = _llm_pool() if part is None else _llm_pool()[part % 2::2]
        if n > len(pool):
            raise ValueError(f"asked for {n} LLM titles; the pool has {len(pool)}")
        return [pool[k] for k in rng.choice(len(pool), n, replace=False)]
    raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")


def _bot_timestamps(level, n_plays, window, campaign_start, rng):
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
    ts = t0 + pd.to_timedelta(np.cumsum(gaps), unit="s")
    return ts[(ts >= start) & (ts < end)]


def _bot_frame(user_id, cid, ts, is_campaign, artist, titles, cover, rng):
    """One bot's plays: campaign tracks where ``is_campaign``, the ``cover`` plays elsewhere."""
    pick = rng.integers(len(titles), size=len(ts))
    return pd.DataFrame({
        "user_id": user_id,
        "ts": ts,
        "artist_id": np.where(is_campaign, f"fake_artist_{cid}", cover["artist_id"].to_numpy()),
        "artist": np.where(is_campaign, artist, cover["artist"].to_numpy()),
        "track_id": np.where(is_campaign, [f"fake_track_{cid}_{k}" for k in pick], cover["track_id"].to_numpy()),
        "track": np.where(is_campaign, [titles[k] for k in pick], cover["track"].to_numpy()),
        "campaign_id": cid,
        "campaign_track": is_campaign,
    })


def _mimic_bots(real, cid, artist, titles, target, window, rng):
    """Bots copied from real users until the campaign has ``target`` plays of its own tracks."""
    plays = real.groupby("user_id").size()
    templates = plays[plays >= MIN_TEMPLATE_PLAYS].index.to_numpy()
    if len(templates) == 0:
        raise ValueError(f"no real user has {MIN_TEMPLATE_PLAYS}+ plays to copy")
    top_share = (real.groupby(["user_id", "artist"]).size().groupby(level=0).max() / plays).to_numpy()
    by_user = {u: g for u, g in real.groupby("user_id")}
    start, span = window[0], window[1] - window[0]
    weeks = max(int(span / pd.Timedelta(weeks=1)), 1)

    rows, made, b = [], 0, 0
    while made < target:
        g = by_user[templates[rng.integers(len(templates))]]
        shift = pd.Timedelta(weeks=int(rng.integers(0, weeks)))
        ts = pd.DatetimeIndex(start + (g["ts"] - start + shift) % span)  # wrap past the window end
        is_campaign = rng.random(len(g)) < rng.choice(top_share)
        excess = made + is_campaign.sum() - target
        if excess > 0:  # stop the last bot once the campaign has its plays
            cut = np.flatnonzero(is_campaign)[-excess]
            ts, is_campaign, g = ts[:cut], is_campaign[:cut], g.iloc[:cut]
        rows.append(_bot_frame(f"bot_{cid}_{b:03d}", cid, ts, is_campaign, artist, titles, g, rng))
        made += int(is_campaign.sum())
        b += 1
    return rows


def inject(real, level, n_campaigns=10, streams_per_campaign=5000, tracks_per_campaign=8, seed=0,
           title_part=None):
    """Return ``real`` plus injected campaigns at one subtlety level, labeled and time-sorted.

    ``streams_per_campaign`` is the target number of plays of the campaign's own tracks; the
    cover plays of real tracks come on top of it. For ``crude`` and ``medium``, plays that would
    fall outside the slice's window are dropped, so a campaign can land a little under target.
    ``title_part`` is passed to ``generate_titles`` (only the ``llm`` titles use it).
    """
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    if real.empty:
        raise ValueError("cannot inject into an empty slice")
    rng = np.random.default_rng(seed)
    window = (real["ts"].min(), real["ts"].max() + pd.Timedelta(seconds=1))
    real_titles = real["track"].drop_duplicates().tolist()
    popularity = real.groupby(["artist_id", "artist", "track_id", "track"], dropna=False).size()
    cover_pool = popularity.reset_index()[["artist_id", "artist", "track_id", "track"]]
    cover_p = (popularity / popularity.sum()).to_numpy()
    span = (window[1] - window[0]).total_seconds()

    rows = []
    for c in range(n_campaigns):
        cid = f"{level}_{c:02d}"
        behavior, style = {"mixed": MIXED[c % 2], "llm": ("subtle", "llm")}.get(level, (level, level))
        artist = generate_titles(style, 1, real_titles, rng, title_part)[0]
        titles = generate_titles(style, tracks_per_campaign, real_titles, rng, title_part)
        if behavior == "subtle":
            rows += _mimic_bots(real, cid, artist, titles, streams_per_campaign, window, rng)
            continue
        # A crude campaign fires all bots at one moment, so it starts late enough to fit.
        campaign_start = window[0] + pd.Timedelta(seconds=rng.uniform(0, span * 0.5))
        profile = PROFILES[behavior]
        per_bot = int(np.ceil(streams_per_campaign / profile["bots"] / profile["campaign_share"]))
        for b in range(profile["bots"]):
            ts = _bot_timestamps(behavior, per_bot, window, campaign_start, rng)
            is_campaign = rng.random(len(ts)) < profile["campaign_share"]
            cover = cover_pool.iloc[rng.choice(len(cover_pool), size=len(ts), p=cover_p)]
            rows.append(_bot_frame(f"bot_{cid}_{b:03d}", cid, ts, is_campaign, artist, titles, cover, rng))

    fake = pd.concat(rows, ignore_index=True)
    fake["is_injected"], fake["level"] = True, level
    labeled = real.assign(is_injected=False, campaign_id=None, campaign_track=False, level=None)
    out = pd.concat([labeled, fake], ignore_index=True)
    return out.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)
