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
  real account. Titles come from a word-level Markov chain trained on real titles. Setting
  ``share_quantile=0.9`` draws that share from the top decile of real users instead (the lighter-bot
  variant), so a campaign needs fewer bots and cover plays for the same dilution;
  ``REPLAY_FRACTION`` can also thin the replayed plays (see ``_mimic_bots``).
- ``mixed``  — the complementarity test: campaigns alternate between ``subtle`` behavior with
  ``crude`` titles and ``medium`` behavior with ``subtle`` titles (see ``MIXED``), so each
  signal alone can catch only half of them.
- ``llm``    — ``subtle`` behavior with titles from a pool an LLM wrote (``resources/llm_titles.txt``),
  so the text is the only thing that could give the bots away.
- ``takeover`` — account takeover: no new accounts. Each campaign hijacks real users from the
  slice and streams its tracks from their accounts, while the owner is idle, at the owner's own
  rhythm (see ``_takeover``). Titles as in ``subtle``.

``spread_tracks=True`` (off by default) removes a leak all levels share: with 8 tracks and 5,000
plays, a campaign's tracks are far more played than almost any real track. With it on, a campaign
spreads the same plays over as many tracks as it takes for per-track play counts to follow the real
slice's track-popularity distribution (see ``_spread_tracks``). Campaign plays, and so dilution,
are unchanged.

Every injected row carries ``is_injected=True``, its ``campaign_id`` and ``level``; real rows
carry ``is_injected=False``. Bot and campaign ids never collide with real ids, except under
``takeover``, where the injected plays carry the hijacked real account's ``user_id``.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ("crude", "medium", "subtle", "mixed", "llm", "takeover")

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
# Mimic bots (``subtle``, ``llm``, half of ``mixed``) and hijacked accounts draw their campaign
# share from real users' top-artist shares at or above this quantile. 0 draws from every real user
# and, with REPLAY_FRACTION = 1, reproduces the injector before 2026-10-27, where a subtle bot
# replayed a real user's full volume and injected plays were 25% of the Sep-Oct 2008 slice.
SHARE_QUANTILE = 0.0
# Share of a template user's non-campaign plays a mimic bot replays (1 = all of them). Below 1 a
# bot is lighter but more concentrated than the user it copies, so the default keeps 1.
REPLAY_FRACTION = 1.0
TAKEOVER_SHARE_QUANTILE = 0.9  # a hijacked account's campaign share comes from the top decile
TAKEOVER_IDLE = 30 * 60  # seconds: a hijacker streams only this far from the owner's own plays

# ``spread_tracks`` needs about 1,400 titles per campaign; the LLM pool has 299. Past the plain
# titles it reuses each with a version tag, the most common parenthesized suffixes in real
# Last.fm-1K titles (Sep-Oct 2008 slice), so every (artist, track) pair stays distinct.
VERSION_TAGS = ("Live", "Radio Edit", "Remix", "Original Mix", "Demo", "Instrumental", "Acoustic",
                "Bonus Track", "Edit", "Album Version", "Reprise", "Single Version")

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


def unique_titles(style, n, real_titles, rng, part=None):
    """``n`` distinct titles in ``style``, for ``spread_tracks`` (which needs many per campaign).

    Titles are drawn with ``generate_titles`` and duplicates are redrawn, so two campaign tracks
    never share a name (the discriminator counts plays per (artist, track) name). ``llm`` uses every
    pool title once, in random order, then each again with a tag from ``VERSION_TAGS``.
    """
    if style == "llm":
        pool = _llm_pool() if part is None else _llm_pool()[part % 2::2]
        base = [pool[k] for k in rng.permutation(len(pool))]
        out = list(base)
        for tag in VERSION_TAGS:
            if len(out) >= n:
                break
            out += [f"{t} ({tag})" for t in base]
        if len(out) < n:
            raise ValueError(f"asked for {n} distinct LLM titles; the pool gives {len(out)}")
        return out[:n]
    out, seen = [], set()
    for _ in range(100):
        for t in generate_titles(style, n - len(out), real_titles, rng, part):
            if t not in seen:
                seen.add(t)
                out.append(t)
        if len(out) == n:
            return out
    raise ValueError(f"could not draw {n} distinct {style} titles")


def real_track_counts(real):
    """Plays per real track in the slice, a track being an (artist, track) name pair as the
    discriminator and the detector count them."""
    return real.groupby(["artist", "track"]).size().to_numpy()


def _spread_tracks(camp, cid, style, real_titles, counts, rng, title_part=None):
    """Reassign a campaign's own plays to tracks whose play counts are drawn from ``counts``.

    Track sizes are drawn i.i.d. from the real per-track counts until they cover the campaign's
    plays; the last is cut to fit, so it stays between 1 and the real maximum. Drawing per track
    (not per play) makes a campaign play's track count follow the same play-weighted distribution
    as a real play's. Plays are dealt to tracks bot by bot (each bot's campaign plays, in time
    order, take the next tracks in a shuffled list) and then shuffled within the bot, so a track's
    plays come from one or two accounts, as a niche real track's do, not from the whole campaign.
    Only ``track_id`` and ``track`` change; rows, times and artists stay as they were.
    """
    is_c = camp["campaign_track"].to_numpy(bool)
    n = int(is_c.sum())
    if n == 0:
        return camp
    sizes = np.empty(0, dtype=np.int64)
    while sizes.sum() < n:
        sizes = np.r_[sizes, rng.choice(counts, size=int(2 * (n - sizes.sum()) / counts.mean()) + 16)]
    k = int(np.searchsorted(np.cumsum(sizes), n)) + 1
    sizes = sizes[:k]
    sizes[-1] -= sizes.sum() - n
    titles = unique_titles(style, k, real_titles, rng, title_part)
    track = np.repeat(rng.permutation(k), sizes)

    idx = np.flatnonzero(is_c)
    order = np.lexsort((camp["ts"].to_numpy()[idx], camp["user_id"].to_numpy()[idx]))
    idx = idx[order]
    users = camp["user_id"].to_numpy()[idx]
    bounds = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        track[a:b] = rng.permutation(track[a:b])

    camp = camp.copy()
    col_id, col_name = camp.columns.get_loc("track_id"), camp.columns.get_loc("track")
    camp.iloc[idx, col_id] = [f"fake_track_{cid}_{j}" for j in track]
    camp.iloc[idx, col_name] = [titles[j] for j in track]
    return camp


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


def _share_pool(real, share_quantile):
    """Real users' top-artist shares (plays of their favorite artist / all their plays), keeping
    those at or above the ``share_quantile`` quantile."""
    plays = real.groupby("user_id").size()
    top_share = (real.groupby(["user_id", "artist"]).size().groupby(level=0).max() / plays).to_numpy()
    if share_quantile <= 0:
        return top_share
    return top_share[top_share >= np.quantile(top_share, share_quantile)]


def _mimic_bots(real, cid, artist, titles, target, window, rng, share_quantile=0.0,
                replay_fraction=1.0):
    """Bots copied from real users until the campaign has ``target`` plays of its own tracks.

    Each bot takes one real user's plays, shifted by whole weeks, and switches a share of them to
    campaign tracks. The share is drawn from ``_share_pool(real, share_quantile)``. Of the
    template's other plays, the bot replays each with probability ``replay_fraction``: lower
    values give lighter bots and fewer cover plays per campaign play. ``share_quantile=0`` and
    ``replay_fraction=1`` give the original full-volume copy, draw for draw.
    """
    if not 0 < replay_fraction <= 1:
        raise ValueError(f"replay_fraction must be in (0, 1], got {replay_fraction}")
    plays = real.groupby("user_id").size()
    templates = plays[plays >= MIN_TEMPLATE_PLAYS].index.to_numpy()
    if len(templates) == 0:
        raise ValueError(f"no real user has {MIN_TEMPLATE_PLAYS}+ plays to copy")
    shares = _share_pool(real, share_quantile)
    by_user = {u: g for u, g in real.groupby("user_id")}
    start, span = window[0], window[1] - window[0]
    weeks = max(int(span / pd.Timedelta(weeks=1)), 1)

    rows, made, b = [], 0, 0
    while made < target:
        g = by_user[templates[rng.integers(len(templates))]]
        shift = pd.Timedelta(weeks=int(rng.integers(0, weeks)))
        ts = pd.DatetimeIndex(start + (g["ts"] - start + shift) % span)  # wrap past the window end
        is_campaign = rng.random(len(g)) < rng.choice(shares)
        if replay_fraction < 1:  # no extra draws at 1, so the original injector is reproduced
            keep = is_campaign | (rng.random(len(g)) < replay_fraction)
            ts, is_campaign, g = ts[keep], is_campaign[keep], g[keep]
        excess = made + is_campaign.sum() - target
        if excess > 0:  # stop the last bot once the campaign has its plays
            cut = np.flatnonzero(is_campaign)[-excess]
            ts, is_campaign, g = ts[:cut], is_campaign[:cut], g.iloc[:cut]
        rows.append(_bot_frame(f"bot_{cid}_{b:03d}", cid, ts, is_campaign, artist, titles, g, rng))
        made += int(is_campaign.sum())
        b += 1
    return rows


def _takeover(real, cid, artist, titles, target, window, rng, taken, share_quantile=0.0):
    """Hijack real accounts until the campaign has ``target`` plays of its own tracks.

    For each hijacked account, the hijacker overlays the owner's own play times shifted by a
    whole number of weeks (at least one, wrapping past the window end), keeps only the times at least ``TAKEOVER_IDLE`` away
    from any of the owner's plays (it streams while the owner is idle, so the account never plays
    two things at once), and plays campaign tracks at a contiguous run of those times. The run is
    sized so the campaign becomes a share ``s`` of the account's plays, with ``s`` drawn from
    ``_share_pool(real, share_quantile)``: the campaign artist becomes the account's favorite
    about as strongly as a real listener's favorite. There are no cover plays; the owner's own
    plays play that part. ``taken`` holds accounts hijacked by earlier campaigns; each account is
    hijacked at most once.
    """
    plays = real.groupby("user_id").size()
    candidates = np.array(sorted(set(plays[plays >= MIN_TEMPLATE_PLAYS].index) - taken), dtype=object)
    shares = _share_pool(real, share_quantile)
    start, span = window[0], window[1] - window[0]
    # Shift by whole weeks so the hijacker keeps the owner's weekday rhythm; a window shorter
    # than two weeks (tests) falls back to whole days.
    unit = pd.Timedelta(weeks=1) if span >= pd.Timedelta(weeks=2) else pd.Timedelta(days=1)
    steps = int(span / unit)
    if steps < 2:
        raise ValueError("takeover needs a window of at least two days")
    by_user = real.groupby("user_id")["ts"]
    cover = pd.DataFrame(columns=["artist_id", "artist", "track_id", "track"])

    rows, made = [], 0
    for user in candidates[rng.permutation(len(candidates))]:
        if made >= target:
            break
        own = pd.DatetimeIndex(by_user.get_group(user)).sort_values()
        shift = unit * int(rng.integers(1, steps))
        shifted = pd.DatetimeIndex(start + (own - start + shift) % span).sort_values()
        pos = np.searchsorted(own.asi8, shifted.asi8)
        gap = np.full(len(shifted), np.inf)
        after, before = pos < len(own), pos > 0
        gap[after] = (own[pos[after]] - shifted[after]).total_seconds()
        gap[before] = np.minimum(gap[before], (shifted[before] - own[pos[before] - 1]).total_seconds())
        free = shifted[gap >= TAKEOVER_IDLE]
        s = rng.choice(shares)
        n = min(int(round(s / (1 - s) * len(own))) if s < 1 else len(free), len(free), target - made)
        if n == 0:
            continue
        first = int(rng.integers(len(free) - n + 1))
        blank = cover.reindex(range(n))
        rows.append(_bot_frame(user, cid, free[first:first + n], np.ones(n, bool), artist, titles,
                               blank, rng))
        taken.add(user)
        made += n
    if made < target:
        raise ValueError(f"campaign {cid}: ran out of real accounts to hijack ({made} of {target} plays)")
    return rows


def inject(real, level, n_campaigns=10, streams_per_campaign=5000, tracks_per_campaign=8, seed=0,
           title_part=None, share_quantile=SHARE_QUANTILE, replay_fraction=REPLAY_FRACTION,
           spread_tracks=False):
    """Return ``real`` plus injected campaigns at one subtlety level, labeled and time-sorted.

    ``streams_per_campaign`` is the target number of plays of the campaign's own tracks; the
    cover plays of real tracks come on top of it. For ``crude`` and ``medium``, plays that would
    fall outside the slice's window are dropped, so a campaign can land a little under target.
    ``title_part`` is passed to ``generate_titles`` (only the ``llm`` titles use it).
    ``share_quantile`` and ``replay_fraction`` set how heavy mimic bots are (see ``_mimic_bots``);
    A ``takeover`` campaign always draws its share from the top decile (``TAKEOVER_SHARE_QUANTILE``).
    ``spread_tracks`` spreads each campaign's plays over many tracks whose play counts follow the
    real slice's (see ``_spread_tracks``); ``tracks_per_campaign`` then only sets the titles drawn
    before the bots, and the number of tracks follows from the counts. Off, the output is the
    original injector's, draw for draw.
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

    counts = real_track_counts(real) if spread_tracks else None
    rows, taken = [], set()
    for c in range(n_campaigns):
        cid = f"{level}_{c:02d}"
        behavior, style = {"mixed": MIXED[c % 2], "llm": ("subtle", "llm"),
                           "takeover": ("takeover", "subtle")}.get(level, (level, level))
        artist = generate_titles(style, 1, real_titles, rng, title_part)[0]
        titles = generate_titles(style, tracks_per_campaign, real_titles, rng, title_part)
        if behavior == "subtle":
            camp = _mimic_bots(real, cid, artist, titles, streams_per_campaign, window, rng,
                               share_quantile, replay_fraction)
        elif behavior == "takeover":
            camp = _takeover(real, cid, artist, titles, streams_per_campaign, window, rng, taken,
                             TAKEOVER_SHARE_QUANTILE)
        else:
            # A crude campaign fires all bots at one moment, so it starts late enough to fit.
            campaign_start = window[0] + pd.Timedelta(seconds=rng.uniform(0, span * 0.5))
            profile = PROFILES[behavior]
            per_bot = int(np.ceil(streams_per_campaign / profile["bots"] / profile["campaign_share"]))
            camp = []
            for b in range(profile["bots"]):
                ts = _bot_timestamps(behavior, per_bot, window, campaign_start, rng)
                is_campaign = rng.random(len(ts)) < profile["campaign_share"]
                cover = cover_pool.iloc[rng.choice(len(cover_pool), size=len(ts), p=cover_p)]
                camp.append(_bot_frame(f"bot_{cid}_{b:03d}", cid, ts, is_campaign, artist, titles, cover, rng))
        if spread_tracks:
            camp = [_spread_tracks(pd.concat(camp, ignore_index=True), cid, style, real_titles,
                                   counts, rng, title_part)]
        rows += camp

    fake = pd.concat(rows, ignore_index=True)
    fake["is_injected"], fake["level"] = True, level
    labeled = real.assign(is_injected=False, campaign_id=None, campaign_track=False, level=None)
    out = pd.concat([labeled, fake], ignore_index=True)
    return out.sort_values(["ts", "user_id"], kind="stable").reset_index(drop=True)
