# Undervisited Radar

Ranks the Roblox games in a snapshot most likely to pass 100,000 total
visits within the 30 days after the snapshot, from the games under 25,000
visits. Writes a ranked list of at most 10 game ids, likeliest first, or an
empty list when the week looks like one where nothing breaks out.

## Approach

Per eligible game the program keeps only post-release days, cuts any
one-day spike (and its decaying tail) out of the daily series, then takes
the sustained recent level and the log-linear growth slope and projects
daily visits 30 days out with the slope damped a little each day. The
projection is scaled by a quality factor from the favorites share and the
average session length, and discounted for very young games (under 6 days
of history is noisy) and for old games. Games are ranked by
(visits + projected 30-day visits) / 100,000.

A week-level gate uses platform drift (all games' daily visits, last 7 days
over first 7): a flat or falling platform with no overwhelming candidate
means an empty list, while a strongly rising platform with many plausible
candidates takes up to 10 picks, since extra picks are nearly free when
breakouts outnumber the list.

## Run locally

```sh
MAKEFUN_INPUT_DIR=examples/input MAKEFUN_OUTPUT_DIR=/tmp/out \
  python3 -P -s main.py
```

Python 3.13, standard library only, no network, no randomness, no clock:
the same input always produces the same bytes.

## Practice results

On the 12 public practice snapshots the program passes every case at the
0.4 bar (weakest breakout week 0.51; all three no-breakout weeks return an
empty list and score 1.0), and the brief's example scores 1.0.
