"""Undervisited Radar: rank the eligible Roblox games (< 25k visits) most likely
to pass 100k visits within the 30 days after the snapshot.

Reads every /input/<id>.in and writes /output/<id>.out as {"ranked": [...]};
optional argv: <input dir> <output dir> for local testing. The platform drift
(median 14-day log-slope of games released >= 60 days ago) reads the week's
kind — nothing breaks out, quiet (2-4 breakouts), normal (4-8) or viral
(11-18) — and picks the list length: empty, a seeded Monte Carlo over
per-game breakout probabilities from gradient-boosted trees (model.json,
fitted on the 12 public practice weeks stacked over five visit targets),
or 10 picks for a viral week.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 100000
ELIGIBLE = 25000
BARS = (0.2, 0.4, 0.6)
RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}


def slope(ys):
    """Least-squares slope of log(v + 1) against day index."""
    n = len(ys)
    if n < 2:
        return 0.0
    ly = [math.log(v + 1.0) for v in ys]
    mx, my = (n - 1) / 2.0, sum(ly) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (ly[i] - my) for i in range(n)) / den


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return 0.0
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def platform_drift(games):
    return median([slope(g["daily_visits"]) for g in games
                   if g["days_since_release"] >= 60 and g["daily_visits"] and min(g["daily_visits"]) > 0])


def week_kind(drift):
    if drift < -0.014:
        return "none"
    if drift < -0.002:
        return "quiet"
    if drift < 0.015:
        return "normal"
    return "viral"


def features(g, drift):
    """15 features in model.json order: level, required multiple, slopes, age,
    favourites ratio, session length, fade from peak, 30-day projection, drift."""
    dv, v = g["daily_visits"], g["visits"]
    dsr = max(g["days_since_release"], 1)
    live = dv[max(0, len(dv) - dsr):] or dv[-1:] or [0]
    n = len(live)
    l3 = sum(live[-3:]) / len(live[-3:])
    s7 = slope(live[-7:]) if n >= 3 else 0.0
    s14 = slope(live) if n >= 3 else 0.0
    need = max(TARGET - v, 1)
    fav = g["favorites"] / max(v, 1)
    peak = max(live)
    med = sorted(live)[n // 2]
    gr = max(min(s7, 0.25), -0.2)
    proj = sum(l3 * math.exp(gr * t) for t in range(1, 31))
    return [math.log(v + 1), math.log(l3 + 1), math.log(need / (30 * max(l3, 1))), s7, s14,
            min(n, 14) / 14, 1.0 if n <= 3 else 0.0, math.log(dsr), fav, g["avg_session_min"] / 30,
            drift, math.log((peak + 1) / (live[-1] + 1)), math.log((peak + 1) / (med + 1)),
            math.log(max(proj, 1e-9) / need), s7 * drift]


def load_models():
    with open(os.path.join(HERE, "model.json"), encoding="utf-8") as fh:
        return json.load(fh)["models"]


def probability(models, x):
    total = 0.0
    for m in models:
        z = m["base"]
        for tree in m["trees"]:
            i = 0
            node = tree[0]
            while len(node) > 1:  # leaf = [value], split = [feature, threshold, left, right]
                i = node[2] if x[node[0]] <= node[1] else node[3]
                node = tree[i]
            z += node[0]
        total += 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
    return total / len(models)


def list_length(probs, rest, kind, samples=2000, seed=20261207):
    """Prefix length of the ranked candidates that clears the most bars."""
    lo, hi = RANGE[kind]
    rnd = random.Random(seed)
    sims, tries, lim = [], 0, math.exp(-rest)
    while len(sims) < samples and tries < 60000:
        tries += 1
        hit = [rnd.random() < p for p in probs]
        extra, q = 0, rnd.random()
        while q > lim:  # Poisson count of breakouts outside the candidates
            extra += 1
            q *= rnd.random()
        nb = sum(hit) + extra
        if lo <= nb <= hi:
            sims.append((hit, nb))
    if not sims:
        return min(lo, 10)
    gain = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_v = 1, -1.0
    for k in range(1, min(11, len(probs) + 1)):  # more would overrun hit
        v = 0
        for hit, nb in sims:
            s = sum(gain[i] for i in range(k) if hit[i]) / sum(gain[:max(k, min(nb, 10))])
            v += sum(1 for b in BARS if s >= b - 1e-12)
        if v > best_v:
            best_k, best_v = k, v
    return best_k


def clean(games):
    """Coerce game records, dropping ones that do not parse."""
    out = []
    for g in games:
        try:
            dv = [max(int(c), 0) for c in g.get("daily_visits") or []]
            out.append({"id": str(g["id"]), "visits": int(g["visits"]),
                        "favorites": max(int(g.get("favorites") or 0), 0),
                        "avg_session_min": float(g.get("avg_session_min") or 0.0),
                        "days_since_release": max(int(g.get("days_since_release") or len(dv) or 1), 1),
                        "daily_visits": dv, "_ok": isinstance(g["id"], str)})
        except Exception:  # a record that does not parse cannot sink the snapshot
            continue
    return out


def rank(snapshot, models):
    games = clean(snapshot.get("games") or [])
    elig = [g for g in games if g["_ok"] and 0 <= g["visits"] < ELIGIBLE]
    if not elig:
        return []
    drift = platform_drift(games)
    scored = sorted(((probability(models, features(g, drift)), g["id"]) for g in elig),
                    key=lambda t: (-t[0], t[1]))
    ranked = list(dict.fromkeys(i for _, i in scored))  # an id repeats only in a malformed snapshot
    if sum(1 for g in games if g["days_since_release"] >= 60) < 20:
        return ranked[:1]  # tiny hand-made snapshot: no platform to read, name the best
    kind = week_kind(drift)
    if kind == "none":
        return []
    if kind == "viral":
        return ranked[:10]
    probs = [p for p, _ in scored[:20]]
    rest = sum(p for p, _ in scored[20:])
    return ranked[:list_length(probs, rest, kind)]


def main():
    ind, outd = ("/input", "/output") if len(sys.argv) < 3 else (sys.argv[1], sys.argv[2])
    os.makedirs(outd, exist_ok=True)
    try:
        models = load_models()
    except Exception:  # a broken model answers empty rather than not at all
        models = None
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(ind, name), encoding="utf-8-sig") as fh:
                snap = json.load(fh)
            ans = rank(snap, models) if models else []
        except Exception:
            ans = []
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ans}) + "\n")


if __name__ == "__main__":
    main()
