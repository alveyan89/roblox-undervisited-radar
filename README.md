# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty on make.fun: rank the eligible Roblox games (under 25,000 visits) most likely to pass 100,000 visits within the 30 days after a snapshot, likeliest first.

## Method

The forecaster works in three steps:

1. **Week kind from platform drift.** The median 14-day log-slope of daily visits over games released 60+ days ago measures how the whole platform is moving. Below -1.4 %/day nothing breaks out, below -0.2 %/day it is a quiet week (2-4 breakouts), below 1.5 %/day a normal week (4-8), above that a viral week (11-18).
2. **Per-game breakout probability.** Each eligible game gets 15 features (visit level, the 30-day multiple required to break out, 7/14-day log-slopes, history length, age, favourites ratio, session length, fade from peak, a 30-day projection, platform drift and their interactions) and a probability from a gradient-boosted tree ensemble fitted on the 12 public practice weeks, stacked over five visit targets (50k/70k/100k/140k/200k) so every game's 30-day outcome informs the fit.
3. **List length.** A nothing week answers with an empty list; a viral week always picks 10 games (more than 10 break out, so extra picks cost nothing); quiet and normal weeks use a seeded Monte Carlo over the probabilities, conditioned on the week's breakout range, to choose the prefix length that clears the most of the 0.2/0.4/0.6 score bars.

## model.json

`model.json` holds the fitted data: one gradient-boosted tree ensemble (leaf = `[value]`, split = `[feature, threshold, left, right]`, go left when `x <= threshold`) over the 15 features, fitted offline on the 12 public practice weeks and validated leave-one-week-out (12/12/11 of 12 weeks passed at the 0.2/0.4/0.6 bars, versus 11/9/6 for a logistic baseline). The program loads it from its own directory.

## Run

```sh
python3 main.py
```

Reads each `/input/<id>.in` snapshot and writes `/output/<id>.out` as `{"ranked": [...]}` with at most 10 eligible game ids, likeliest breakout first. For local testing, pass the input and output directories: `python3 main.py <input dir> <output dir>`. Python 3.13, standard library only, deterministic, well under the 2-second cap per snapshot, and an unreadable case still gets a valid answer.

[![make.fun u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/alveyan89/roblox-undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
