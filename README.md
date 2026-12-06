# Undervisited Radar

An entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
from one snapshot of a week of Roblox games, name the under-visited games (under 25,000 total
visits) most likely to pass 100,000 visits within the next 30 days, likeliest first.

## How it works

- **Week kind from platform drift.** The slope of each established game's log daily visits is
  measured; the median slope over games at least 60 days old is the platform drift. The drift
  tells what kind of week the snapshot comes from (it drifts up in a viral week, sits flat in a
  normal week and drifts down in a quiet one) and how many breakouts to expect: none, 2-4, 4-8
  or 11-18. A week with no expected breakouts is answered with an empty list, a viral week with
  the top 10 picks, and a snapshot with too few established games to read (like the brief's own
  example) with the single likeliest pick.
- **Boosted trees from model.json.** Each eligible game is turned into 15 features — recent
  level and growth, how far it sits from 100,000 visits, favourite ratio, session length,
  age, peak-vs-now shape, a 30-day growth projection, and the platform drift — and scored by
  gradient-boosted trees (fitted offline on the 12 public practice weeks and shipped as
  `model.json`) into a single breakout probability. Games are ranked by probability, ties by id.
- **Monte Carlo list length.** For quiet and normal weeks, a seeded simulation breaks out the
  top 20 candidates plus a Poisson tail of the rest, keeps the draws that land in the week's
  expected breakout range, and picks the list length that passes the most bars (0.2 / 0.4 / 0.6)
  across those draws — so the list is long only when the picks are credible.

## How to run

Requires Python 3.13 (standard library only).

```
python3 main.py                # reads /input/*.in, writes /output/*.out
python3 main.py <in> <out>     # or with explicit directories
```

[![make.fun u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
