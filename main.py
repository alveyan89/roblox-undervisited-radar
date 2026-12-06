"""Undervisited Radar: rank the next Roblox breakout.

Reads every *.in snapshot in the input directory and writes one
{"ranked": [...]} answer per snapshot into the output directory.
"""
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def slope(ys):
    """Least-squares slope of log(y+1) against the index 0..n-1."""
    n = len(ys)
    if n < 2:
        return 0.0
    ly = [math.log(y + 1) for y in ys]
    sy = sum(ly)
    sx = (n - 1) * n // 2
    sxx = (n - 1) * n * (2 * n - 1) // 6
    sxy = sum(i * y for i, y in enumerate(ly))
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def median(xs):
    if not xs:
        return 0.0
    xs = sorted(xs)
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def normalise(rec):
    """One game record -> dict, or None when it cannot be normalised."""
    if not isinstance(rec, dict):
        return None
    try:
        raw_id = rec["id"]
        visits = int(rec["visits"])
        favs = max(int(rec.get("favorites") or 0), 0)
        session = float(rec.get("avg_session_min") or 0.0)
        daily = [max(int(c), 0) for c in rec["daily_visits"]]
        age_raw = rec.get("days_since_release")
        if age_raw is None:
            age_raw = len(daily) or 1
        return {
            "id": str(raw_id),
            "is_str": isinstance(raw_id, str),
            "visits": visits,
            "favs": favs,
            "session": session,
            "daily": daily,
            "age": max(int(age_raw), 1),
        }
    except Exception:
        return None


def features(g, drift):
    daily, age = g["daily"], g["age"]
    live = daily[max(0, len(daily) - age):]
    if not live:
        live = daily[-1:] or [0]
    n = len(live)
    l3 = sum(live[-3:]) / min(n, 3)
    s7 = slope(live[-7:]) if n >= 3 else 0.0
    s14 = slope(live) if n >= 3 else 0.0
    need = max(100000 - g["visits"], 1)
    peak = max(live)
    med = sorted(live)[n // 2]
    growth = min(0.25, max(-0.2, s7))
    proj = sum(l3 * math.exp(growth * t) for t in range(1, 31))
    return [
        math.log(g["visits"] + 1),
        math.log(l3 + 1),
        math.log(need / (30 * max(l3, 1))),
        s7,
        s14,
        min(n, 14) / 14,
        1.0 if n <= 3 else 0.0,
        math.log(age),
        g["favs"] / max(g["visits"], 1),
        g["session"] / 30,
        drift,
        math.log((peak + 1) / (live[-1] + 1)),
        math.log((peak + 1) / (med + 1)),
        math.log(max(proj, 1e-9) / need),
        s7 * drift,
    ]


def predict(models, x):
    total = 0.0
    for model in models:
        z = model["base"]
        for nodes in model["trees"]:
            node = nodes[0]
            while len(node) > 1:
                node = nodes[node[2]] if x[node[0]] <= node[1] else nodes[node[3]]
            z += node[0]
        z = min(40.0, max(-40.0, z))
        total += 1.0 / (1.0 + math.exp(-z))
    return total / len(models)


def list_length(probs, rest, lo, hi):
    """Best list length by Monte Carlo over plausible breakout counts."""
    rnd = random.Random(20261207)
    zero_tail = math.exp(-rest)  # P(no breakout outside the candidates)
    kept = []
    tries = 0
    while len(kept) < 2000 and tries < 60000:
        tries += 1
        hit = [rnd.random() < p for p in probs]
        extra = 0
        q = rnd.random()
        while q > zero_tail:
            extra += 1
            q *= rnd.random()
        nb = sum(hit) + extra
        if lo <= nb <= hi:
            kept.append((hit, nb))
    if not kept:
        return min(lo, 10)
    gain = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_total = 1, -1
    for k in range(1, 11):
        total = 0
        for hit, nb in kept:
            s = sum(gain[i] for i in range(min(k, len(hit))) if hit[i])
            s /= sum(gain[:max(k, min(nb, 10))])
            total += (s >= 0.2 - 1e-12) + (s >= 0.4 - 1e-12) + (s >= 0.6 - 1e-12)
        if total > best_total:
            best_k, best_total = k, total
    return best_k


def week_kind(drift):
    """The (kind, breakout-range) a platform drift of this size implies."""
    if drift < -0.014:
        return "none", 0, 0
    if drift < -0.002:
        return "quiet", 2, 4
    if drift < 0.015:
        return "normal", 4, 8
    return "viral", 11, 18


def solve(snapshot, models):
    games = []
    for rec in snapshot["games"]:
        g = normalise(rec)
        if g:
            games.append(g)
    mature = [g for g in games if g["age"] >= 60]
    drift = median([slope(g["daily"]) for g in mature
                    if g["daily"] and min(g["daily"]) > 0])
    kind, lo, hi = week_kind(drift)

    ranked = []
    for g in games:
        if g["is_str"] and 0 <= g["visits"] < 25000:
            g["p"] = predict(models, features(g, drift))
            ranked.append(g)
    ranked.sort(key=lambda g: (-g["p"], g["id"]))

    if len(mature) < 20:
        return [g["id"] for g in ranked[:1]]
    if not ranked or kind == "none":
        return []
    if kind == "viral":
        return [g["id"] for g in ranked[:10]]
    top = [g["p"] for g in ranked[:20]]
    rest = sum(g["p"] for g in ranked[20:])
    return [g["id"] for g in ranked[:list_length(top, rest, lo, hi)]]


def main():
    inp = sys.argv[1] if len(sys.argv) > 1 else "/input"
    out = sys.argv[2] if len(sys.argv) > 2 else "/output"
    os.makedirs(out, exist_ok=True)
    try:
        with open(os.path.join(HERE, "model.json"), encoding="utf-8") as f:
            models = json.load(f)["models"]
    except Exception:
        models = None
    for name in sorted(os.listdir(inp)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(inp, name), encoding="utf-8-sig") as f:
                snapshot = json.load(f)
            ids = solve(snapshot, models)
        except Exception:
            ids = []
        with open(os.path.join(out, name[:-3] + ".out"), "w") as f:
            f.write(json.dumps({"ranked": ids}) + "\n")


if __name__ == "__main__":
    main()
