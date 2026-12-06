# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

Each snapshot lists every game in a platform catalogue with its total visits,
its visits on each of the 14 days before the snapshot, its age, its favourites
and its average session length. The task: rank the eligible games (under
25,000 visits) most likely to reach 100,000 visits within the next 30 days,
likeliest first.

## Approach

Every eligible game is scored by a logistic regression fitted offline on the
12 practice weeks, from per-game growth features:

- the recent daily level, and the 30-day growth multiple the game needs to
  reach 100k visits,
- 7-day and full-history log-slopes of daily visits,
- age, the favourites ratio (favourites over visits), session length, and the
  fade from the game's peak day.

The whole snapshot also gets a platform drift term: the median 14-day
log-slope of the games released 60 or more days ago. A drift below -1.4% per
day — a median measured over at least 20 established games — signals a week
where nothing breaks out, which is answered with an empty list. Otherwise
the length of the ranked list is chosen by Monte Carlo over the predicted
probabilities: the prefix length whose simulated score clears the
0.2 / 0.4 / 0.6 score bars most often wins.

The program is deterministic (seeded RNG), uses the standard library only,
and never crashes on malformed input: broken records are skipped so the rest
of the snapshot still gets a valid answer.

## Running

```bash
python3 main.py                  # reads /input/<id>.in, writes /output/<id>.out
python3 main.py <in_dir> <out_dir>   # local testing
```

[![make.fun u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
