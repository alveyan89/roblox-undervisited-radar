"""Undervisited Radar: rank the next Roblox breakout.

For every snapshot /input/<id>.in this program writes /output/<id>.out holding
{"ranked": [...]}: the eligible games (under 25,000 total visits) most likely
to reach 100,000 visits within the 30 days after the snapshot, likeliest first.

Model (fitted offline on the 12 practice weeks):

* Every eligible game is scored by a logistic regression on 13 features of its
  growth signature: its recent daily level, the 30-day growth multiple it needs
  to reach 100k, 7-day and full-history log-slopes of daily visits, age, the
  favourites ratio, session length and the fade from its peak day -- plus a
  platform drift term shared by the whole snapshot: the median 14-day
  log-slope of the games released 60 or more days ago.
* Drift below -1.4% per day marks a week where nothing breaks out; those
  weeks are answered with an empty list. The drift is a median, trusted only
  when at least 20 established games can be measured.
* Otherwise the list length is chosen by Monte Carlo over the predicted
  probabilities: the prefix length whose expected score clears the 0.2 / 0.4
  / 0.6 bars most often wins.

Standard library only, deterministic (seeded RNG), one snapshot per case.
Malformed input never crashes; it just yields the best answer still possible.
"""

import json
import math
import os
import random
import sys

# ---------------------------------------------------------------- constants --

# Logistic-regression weights for the 13 features produced by game_features(),
# in that exact order, plus the intercept. Fitted offline; do not reshuffle.
W = [-0.1295, 0.72551, -0.62189, -8.05814, 15.35347, 2.10631, 0.36341,
     -0.36174, 14.63749, 1.34615, 52.16623, -2.74857, -26.39801]
B = -7.71215
# Platform drift below this (median 14-day log-slope of established games)
# marks a week where nothing breaks out.
DEAD = -0.014
# Score bars a week with breakouts must clear; the list length is chosen to
# maximise the expected number of bars cleared.
BARS = (0.2, 0.4, 0.6)

MAX_PICKS = 10            # answer format limit
ELIGIBLE_VISITS = 25000   # a game is eligible below this
TARGET_VISITS = 100000    # a breakout reaches this within 30 days
MIN_DRIFT_GAMES = 20      # measured games the drift needs before the
                          # dead-week verdict may fire


# ----------------------------------------------------------------- features --

def lslope(ys):
    """OLS slope of log(ys + 1) against the day index (0 for under 2 days)."""
    n = len(ys)
    if n < 2:
        return 0.0
    ly = [math.log(v + 1.0) for v in ys]
    mx = (n - 1) / 2.0
    my = sum(ly) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (ly[i] - my) for i in range(n)) / sxx


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def _is_num(x):
    """True for real numbers (bool excluded) -- JSON gives only these."""
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def drift(games):
    """Platform drift: the median 14-day log-slope of the established games
    (released 60+ days ago, every day positive), and how many games
    contributed. Games too broken to measure are skipped rather than allowed
    to sink the whole snapshot."""
    slopes = []
    for g in games:
        dsr = g.get("days_since_release", 0)
        dv = g.get("daily_visits")
        if not _is_num(dsr) or dsr < 60:
            continue
        if not isinstance(dv, list) or not dv:
            continue
        if not all(_is_num(d) and math.isfinite(d) for d in dv):
            continue
        if min(dv) > 0:
            slopes.append(lslope(dv))
    return median(slopes), len(slopes)


def eligible(g):
    """A game may be picked only under 25,000 visits (integers, as briefed)."""
    v = g.get("visits")
    return isinstance(v, int) and not isinstance(v, bool) and v < ELIGIBLE_VISITS


def game_features(g, dr):
    """The 13 fitted features of one game, or None when too broken to score.

    0  log(visits + 1)                    total volume so far
    1  log(mean(last 3 live days) + 1)    recent daily level
    2  required 30-day multiple to reach 100k, on a log scale
    3  7-day log-slope of daily visits
    4  full-history log-slope of daily visits
    5  live days / 14
    6  new-game flag (3 or fewer live days)
    7  log(days since release)
    8  favourites / visits
    9  average session length / 30
    10 platform drift (shared by every game in the snapshot)
    11 fade from the peak day
    12 7-day slope x platform drift interaction
    """
    dv = g.get("daily_visits")
    v = g.get("visits")
    if not isinstance(dv, list) or not dv:
        return None
    if not all(_is_num(d) and math.isfinite(d) for d in dv):
        return None
    if not _is_num(v):
        return None
    try:
        # Days since release: at least 1; a game younger than the window has
        # a 0 for each day before its release, so score only its live days.
        dsr = max(int(g.get("days_since_release", len(dv))), 1)
        live = dv[max(0, len(dv) - dsr):] or dv[-1:]
        n = len(live)
        l3 = sum(live[-3:]) / len(live[-3:])
        s7 = lslope(live[-7:]) if n >= 3 else 0.0
        s14 = lslope(live) if n >= 3 else 0.0
        req = math.log(max(TARGET_VISITS - v, 1) / (30.0 * max(l3, 1.0)))
        fav = g.get("favorites", 0)
        if not _is_num(fav):
            fav = 0
        fav = fav / max(v, 1)
        try:
            sess = float(g.get("avg_session_min", 0) or 0) / 30.0
        except (TypeError, ValueError):
            sess = 0.0
        peak = math.log((max(live) + 1.0) / (live[-1] + 1.0))
        return [math.log(v + 1), math.log(l3 + 1), req, s7, s14,
                min(n, 14) / 14.0, 1.0 if n <= 3 else 0.0, math.log(dsr),
                fav, sess, dr, peak, s7 * (1 if n >= 3 else 0) * dr]
    except (ArithmeticError, TypeError, ValueError):
        return None


def prob(f):
    """Logistic probability that an eligible game breaks out."""
    z = B + sum(w * x for w, x in zip(W, f))
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(-z))


# ------------------------------------------------------------------- policy --

def dcg_frac(k, hits, nb):
    """Score of the first k picks, hits[i] marking the breakouts among them,
    against nb breakouts in total."""
    n = max(k, min(nb, MAX_PICKS))
    num = sum(1.0 / math.log2(i + 2) for i in range(k) if hits[i])
    den = sum(1.0 / math.log2(i + 2) for i in range(n))
    return num / den


def simulate(ps, others, samples, rnd):
    """One (hit vector, breakout count) per Monte-Carlo sample. A candidate
    breaks out with its fitted probability; breakouts outside the candidates
    (probabilities summed into `others`) are drawn as a Poisson tail."""
    sims = []
    for _ in range(samples):
        hit = [rnd.random() < p for p in ps]
        extra = 0
        if others > 0:
            lim, q = math.exp(-others), rnd.random()
            while q > lim:
                extra += 1
                q *= rnd.random()
        sims.append((hit, sum(hit) + extra))
    return sims


def best_prefix(cands, sims):
    """The prefix of cands whose simulated scores clear the bars most often;
    ties keep the shorter list, which also decides the empty answer."""
    best_k, best_v = 0, -1.0
    for k in range(0, min(MAX_PICKS, len(cands)) + 1):
        tot = 0.0
        for hit, nb in sims:
            if nb == 0:
                tot += 1.0 if k == 0 else 0.0
            elif k > 0:
                s = dcg_frac(k, hit, nb)
                tot += sum(1 for b in BARS if s >= b - 1e-12) / len(BARS)
        if tot > best_v + 1e-9:
            best_k, best_v = k, tot
    return [i for i, _ in cands[:best_k]]


def choose(cands, others, samples=1500, seed=7):
    """Pick the prefix of cands (id, p), sorted by p desc, that maximises the
    expected number of score bars cleared. `others` is the summed probability
    of breakouts outside the candidates. Seeded, so the answer is the same on
    every run."""
    rnd = random.Random(seed)
    sims = simulate([p for _, p in cands], others, samples, rnd)
    return best_prefix(cands, sims)


def rank(snap):
    """Ranked breakout picks for one parsed snapshot."""
    if not isinstance(snap, dict):
        return []
    raw_games = snap.get("games")
    if not isinstance(raw_games, list):
        return []
    games = [g for g in raw_games if isinstance(g, dict)]

    dr, n_drift = drift(games)
    if dr < DEAD and n_drift >= MIN_DRIFT_GAMES:
        return []  # a week where nothing breaks out

    # The grader resolves a repeated id to its last record, so an id is only
    # safe to pick when every record carrying it is eligible.
    banned = set()
    for g in games:
        gid = g.get("id")
        if isinstance(gid, str) and not eligible(g):
            banned.add(gid)

    # Only games with a string id can appear in the answer; skip the rest
    # instead of letting one bad record sink the whole ranking.
    scored = []
    seen = set()
    for g in games:
        gid = g.get("id")
        if not isinstance(gid, str) or gid in seen or gid in banned:
            continue
        if not eligible(g):
            continue
        f = game_features(g, dr)
        if f is None:
            continue
        seen.add(gid)
        scored.append((gid, prob(f)))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[1], t[0]))

    if len(games) < 60:
        # Tiny (hand-written) snapshot: name the single best candidate.
        return [scored[0][0]]
    others = sum(p for _, p in scored[20:])
    return choose(scored[:20], others)


# ----------------------------------------------------------------------- io --

def solve(text):
    """Rank one snapshot given as text; any failure yields a valid answer."""
    try:
        snap = json.loads(text.lstrip("\ufeff"))
    except Exception:
        return []
    try:
        return rank(snap)
    except Exception:
        return []


def main():
    in_dir, out_dir = "/input", "/output"
    if len(sys.argv) == 3:  # optional: input dir, output dir (local testing)
        in_dir, out_dir = sys.argv[1], sys.argv[2]
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            text = ""
        try:
            with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": solve(text)}) + "\n")
        except OSError:
            pass  # no way to answer this case; keep going with the rest


if __name__ == "__main__":
    main()
