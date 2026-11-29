# Vibration Trend Classification and Onset Estimation

[![make.fun bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lerrboyy/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/lerrboyy/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A Python 3.13 standard-library-only classifier that reads a vibration amplitude series
and reports what trend it shows and when the change started: `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`.

## What it does

`main.py` reads one UTF-8 JSON line per `.in` file in `MAKEFUN_INPUT_DIR` (keys
`timestamps`, `values`) and writes one JSON line per matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (keys `label`, `onset_time`). For a change, `onset_time` is the
midpoint of the two active readings bracketing the true onset.

## Method

Everything is reasoned in log10(value), because level changes are multiplicative:

- **Floor split** — low inactive readings are separated from active ones at the largest
  gap in the sorted log-values, computed on glitch-kept readings so a lone glitch cannot
  bridge the gap. The split needs a tight low cluster and, for the cautious tiers, a floor
  that recurs in time — so a genuine step or spike is never cut off as floor.
- **Glitch removal** — a lone reading far from agreeing neighbours is dropped (its time
  is kept for the rule A/B counting); bursts of deviating readings are left alone.
- **Rules A and B** — fewer than 15 active readings, or an active span under 14 days,
  is `insufficient_data` before any shape reasoning.
- **Change scan** — three least-squares models scored from prefix sums (linear scan):
  two-level, kink (constant before, line after), and a continuity kink whose post line is
  pinned to the pre level at the kink, which locates gradual rises far better than a free
  line. A local 5-vs-5 jump score backs up short spikes, with a repetition guard so
  daily/weekly cycles (which repeat their jumps) cannot trigger it.
- **Onset refinement** — the first statistically significant sustained jump near the
  coarse splits, with a slope walk for rises and a kink-based walk-back for ramped steps.
- **Shape** — from robust medians before, just after (skipping the ramp/overshoot), at
  the peak, and at the end of the change: a spike has recovered most of its peak
  elevation, a rise keeps climbing after the early window by more than a cycle phase
  could explain, and a step is a level the series has not shown before. A shape measured
  across a long inactive gap is rejected outright.
- **Rule C** — a clear departure only at the very end (2–5 elevated readings, under
  7 days from the midpoint) is `insufficient_data`.

## Verification

- Dev phase: **8/8** public examples pass the house checker (label right, onset inside
  the 4-day bracket). Reference onsets matched exactly on the two steps (74.088, 50.9925).
- Synthetic stress suite built from the brief's generator description (floor gaps,
  glitches, restart transients, cycles, heavy tails, sparse sampling, rule A/B/C
  boundaries): **116/136** across four seeds. The misses are the known-hard cases — a
  rise whose early elevation sits below the noise floor (strongly accelerating, or a
  two-stage rise with a very slow first stage) and steps under ~1.25x.
- Deterministic: two runs produce byte-identical outputs. A 30,000-reading series runs
  in ~0.25 s (cap 1.2 s). Standard library only; no randomness, no clock, no network.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

The program clears only the `.out` files it is about to replace in the output
directory, never the directory itself.
