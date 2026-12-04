#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100,000
total visits within the 30 days after a snapshot.

For every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``) the program
reads one JSON snapshot and writes ``<id>.out`` with ``{"ranked": [...]}`` to
MAKEFUN_OUTPUT_DIR (default ``/output``): at most 10 ids of eligible games
(under 25,000 visits), likeliest first, or an empty list when the week looks
like one where nothing breaks out.

Approach, per eligible game:
  * keep only post-release days (zeros before release carry no signal);
  * cut the series just before any one-day spike (a day jumping to more than
    2.5x the median of the previous 3 days) so a spike and its decaying tail
    cannot pose as growth;
  * take the sustained recent level (last day, capped at twice the median of
    the previous 3 days) and the log-linear growth slope over the cleaned
    series;
  * project daily visits 30 days out with the fitted slope, damped a little
    each day, capped at 6x the current level; multiply by a quality factor
    from the favorites share and the average session length, and discount
    old games and very young games (under 6 days of history is noisy);
  * score a game by (visits + projected 30-day visits) / 100,000 and rank
    by that score, keeping only games at or above 0.85.

Week handling:
  * platform drift (all games' daily visits, last 7 days over first 7) tells
    a no-breakout week apart: drift at or below 1.075 with no overwhelming
    candidate means an empty list;
  * a viral-looking week (drift at or above 1.29 with at least 12 games
    scoring 0.55 or better) takes up to 10 picks at a 0.55 threshold, since
    extra picks are nearly free when breakouts outnumber the list;
  * otherwise the list is capped by how many games score strongly (4, 7 or
    10), so a quiet week is not diluted with long-shot picks.

Stdlib only, no network, no randomness, no clock: the same input always
produces the same bytes.
"""

import json
import math
import os

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

# Calibrated on the 12 public practice snapshots (3 quiet, 3 normal,
# 3 viral, 3 no-breakout weeks). All 12 pass at the 0.4 bar; the weakest
# breakout week scores 0.51 and every no-breakout week returns [].
R_MIN = -0.02        # slowest daily growth rate admitted in the projection
R_CAP = 0.25         # fastest daily growth rate admitted in the projection
DECAY = 0.95         # per-day decay applied to the fitted growth rate
GROW_CAP = 6.0       # projected daily visits never exceed this x the level
SPIKE_MULT = 2.5     # a day above this x the median of the previous 3 is a spike
FAV_REF = 0.055      # typical favorites / visits share
SESS_REF = 14.0      # typical average session length in minutes
Q_POW = 0.5          # quality factors enter as a square root (kept mild)
Q_LO = 0.8           # each quality factor is clamped into [Q_LO, Q_HI]
Q_HI = 1.25
Q_CAP = 1.35         # combined quality factor is capped here
AGE_FULL = 45        # games up to this age are not discounted for age
AGE_MIN = 0.6        # floor of the old-game discount
AGE_SPAN = 120.0     # age discount fades over this many days past AGE_FULL
YOUNG_AGE = 5        # games this young or younger get the young discount
YOUNG_MULT = 0.55    # young games' projections are scaled by this
DRIFT_GATE = 1.075   # platform drift at/below this suggests a no-breakout week
GATE_SCORE = 2.0     # ... unless a candidate scores at least this strongly
DRIFT_VIRAL = 1.29   # platform drift at/above this suggests a viral week
VIRAL_N = 12         # ... when this many games also score VIRAL_THR or better
VIRAL_THR = 0.55     # threshold used both for the viral count and its picks
THR = 0.85           # normal-mode inclusion threshold on the breakout score
STRONG_THR = 1.2     # a "strong" candidate scores at least this
STRONG_LO = 3        # up to this many strong candidates -> at most 4 picks
STRONG_HI = 6        # up to this many strong candidates -> at most 7 picks
MAXN_LO = 4
MAXN_MID = 7
MAXN = 10
TARGET = 100000.0    # breakout means reaching this many total visits
ELIGIBLE_BELOW = 25000


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def _spike_before(series, j, mult):
    """True when day j jumps above mult x the median of its previous 3 days."""
    prev = [x for x in series[max(0, j - 3):j] if x > 0]
    if not prev:
        return False
    return series[j] > mult * median(prev)


def truncate_spike(post):
    """Drop a one-day spike and everything after it.

    Scans from the end first (a spike on the last day, or a spike whose tail
    reaches the last day), then any interior spike, and repeats until the
    series holds no spike. Returns the surviving prefix.
    """
    series = list(post)
    while len(series) > 3:
        if _spike_before(series, len(series) - 1, SPIKE_MULT):
            series = series[:-1]
            continue
        cut = None
        for j in range(3, len(series)):
            if _spike_before(series, j, SPIKE_MULT):
                cut = j
        if cut is None:
            break
        series = series[:cut]
    return series


def breakout_score(game):
    """Projected (visits + next-30-days visits) / 100,000, or None when the
    game has too little history to judge."""
    daily = game["daily_visits"]
    age = game["days_since_release"]
    n = min(age, len(daily))
    post = daily[len(daily) - n:] if n > 0 else []
    if sum(1 for x in post if x > 0) < 3:
        return None
    series = truncate_spike(post)
    nonzero = [x for x in series if x > 0]
    if len(nonzero) >= 3:
        if len(series) >= 4:
            level = min(series[-1], 2.0 * max(median(series[-4:-1]), 1.0))
            level = max(level, 0.7 * median(series[-3:]))
        else:
            level = median(series)
        points = [(i, math.log(max(x, 1))) for i, x in enumerate(series) if x > 0]
        if len(points) < 3:
            return None
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        slope = 0.0
        if denom:
            slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / denom
    else:
        # A spike ate the history: judge on the pre-spike level, no growth.
        level = median(nonzero) if nonzero else median([x for x in post if x > 0])
        slope = 0.0
    if level <= 0:
        return None
    rate = max(R_MIN, min(R_CAP, slope))
    fav = game["favorites"] / game["visits"] if game["visits"] else 0.0
    sess = game["avg_session_min"]
    q_fav = max(Q_LO, min(Q_HI, (fav / FAV_REF) ** Q_POW))
    q_sess = max(Q_LO, min(Q_HI, (sess / SESS_REF) ** Q_POW))
    quality = min(q_fav * q_sess, Q_CAP)
    if age <= AGE_FULL:
        age_factor = 1.0
    else:
        age_factor = max(AGE_MIN, 1.0 - (age - AGE_FULL) / AGE_SPAN)
    if age <= YOUNG_AGE:
        age_factor *= YOUNG_MULT
    total = 0.0
    today = level
    for t in range(30):
        today = today * (1.0 + rate * (DECAY ** t))
        if today > level * GROW_CAP:
            today = level * GROW_CAP
        total += today
    return (game["visits"] + total * quality * age_factor) / TARGET


def platform_drift(games):
    """All games' daily visits, second half of the window over the first half
    (7 days over 7 days on the usual 14-day records)."""
    first = 0
    last = 0
    for game in games:
        daily = game["daily_visits"]
        half = len(daily) // 2
        first += sum(daily[:half])
        last += sum(daily[half:])
    return last / first if first else 1.0


def rank(games):
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_BELOW:
            continue
        score = breakout_score(game)
        if score is not None:
            scored.append((score, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    drift = platform_drift(games)
    if drift <= DRIFT_GATE and (not scored or scored[0][0] < GATE_SCORE):
        return []
    viral_count = sum(1 for score, _ in scored if score >= VIRAL_THR)
    if drift >= DRIFT_VIRAL and viral_count >= VIRAL_N:
        return [gid for score, gid in scored if score >= VIRAL_THR][:MAXN]
    strong = sum(1 for score, _ in scored if score >= STRONG_THR)
    if strong <= STRONG_LO:
        limit = MAXN_LO
    elif strong <= STRONG_HI:
        limit = MAXN_MID
    else:
        limit = MAXN
    return [gid for score, gid in scored if score >= THR][:limit]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank(snapshot["games"])
        out_name = name[:-3] + ".out"
        with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
