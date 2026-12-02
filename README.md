# Vibration Trend Classification and Onset Estimation

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xszee/vibration-trend-20261202-main/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xszee/vibration-trend-20261202-main/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the [make.fun](https://make.fun) bounty **Vibration Trend Classification and Onset Estimation** ($20, winner-take-all). Given an irregularly sampled vibration series, it identifies the underlying trend and estimates when the change began.

This is the v2 entry. It supersedes the v1 entry (submitted 30 Nov 2026): same dev score (8/8) and +7 cases on the harder synthetic suite (76/98 vs 69/98), driven by three changes — transient rejection, a safer glitch rule, and a two-segment fit that re-decides rise vs step. See `main.py` for the details.

## How v2 works

The classifier reads a series in three passes: clean, locate, then
decide. Cleaning comes first, because a single bad reading can move
the onset by days, so every cleaning step is deliberately narrow — it
only removes something the surrounding data itself contradicts.

A step claim is only trusted if the new level actually holds. v2 looks
at the entire stretch after the candidate onset and takes its median;
when that median is still sitting on the old baseline, the "step" was
just a burst that faded — a restart transient or part of a weekly
cycle — and the series is called `no_change` instead of
`step_stable`. Checking the whole segment, rather than the first few
readings, is what makes the rule catch transients that look convincing
for a day or two and then die away.

Sensor glitches get the same cautious treatment. A reading is thrown
out only when it stands apart from both of its immediate neighbours
at once — both the one before it and the one after it. If either
neighbour agrees with it, the reading stays, because a lone reading
that its neighbours back up is a real narrow event, not noise. This
replaced the earlier five-window median filter, which sometimes
swallowed genuine short spikes.

Once a change is located, v2 double-checks the rise-or-step call with
a fit instead of trusting the raw post-onset slope. It fits two pieces
at once: a flat line over the pre-change stretch and a line anchored
at the change point for everything after it, solved by least squares
with prefix sums so the whole fit stays linear in the number of
readings. The slope of that fitted second piece is what decides the
label — a clearly rising slope means `sustained_rise`, a slope near
zero means `step_stable`. The fit only votes on the label; it never
moves the onset and never cancels the change, because both of those
uses were tried on the synthetic suite and each one lost real cases.

The numbers behind v2: it passes all 8 dev cases, and on a harder
98-case synthetic suite built to stress the exact failure modes of
v1 — weekly cycles, slow drift, restart transients, ramps, small
steps, partial-recovery spikes, sparse sampling, boundary cases for
the data rules — it gets 76 right where v1 got 69. Combined that is
84 out of 106 against v1's 77. The classifier is fully deterministic
(same input, same output, every run), and even a 30,000-reading case
finishes in 0.15–0.30 seconds against a 1.2-second limit.

## Input / output

Each `.in` file is one JSON line:

```json
{"timestamps": [...], "values": [...]}
```

Each `.out` file is one JSON line:

```json
{"label": "sustained_rise", "onset_time": 42.0869}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`. `onset_time` is `null` for `no_change` and `insufficient_data`.

## Method (`main.py`, standard library only, deterministic)

1. **Floor removal** — drop low inactive floor readings (largest multiplicative gap in the sorted values below the 90th percentile, guarded so a genuine level is never mistaken for a floor).
2. **Glitch removal** — drop isolated sensor glitches (a reading far from BOTH immediate neighbours while its neighbours agree with each other; the old five-window median rule could eat a genuine narrow spike).
3. **Rules A/B** — fewer than 15 active readings, or an active span under 14 days, is `insufficient_data`.
4. **Departure detection** — first sustained departure of the median-smoothed (window 5) log series above a baseline threshold. A candidate must be a real change: enough readings before and after it, an elevation that persists, a level clearly above the pre-change level (a run that ends and returns to the baseline is a recurring operating level), and no strong decay inside a short run (a brief restart transient). A departure that only shows 2–5 elevated readings at the very end, too recent to judge, is `insufficient_data` (rule C).
5. **Classification** — elevation that later recovers toward the baseline is `spike_recovery`; a post-onset level that keeps climbing is `sustained_rise`; a flat elevated plateau is `step_stable`. Onset is the midpoint between the last pre-change reading and the first changed reading, pulled back through consecutive above-threshold raw readings. A second, lower-baseline pass catches small steps that sit below the first pass's threshold.
6. **Transient rejection (v2)** — a step candidate is rejected when the median of the whole post-onset segment sits at the baseline: that is a restart transient, not a step. This is what stops weekly cycles, slow drift and transients from being called steps.
7. **Fit label (v2)** — the rise/step label is re-decided with a two-segment least-squares fit (flat pre-change level plus an anchored post-change line, prefix sums, O(n)): a significant fitted post-onset slope means `sustained_rise`, otherwise `step_stable`. The fit does NOT set the onset and does NOT veto the change — both were tried and both cost real cases.

## Local verification

- **Dev cases (kit checker): 8/8 pass** — all 8 reference examples, including exact onset on the rise and step cases.
- **Synthetic stress test: 76/98 pass** (v1: 69/98) — 98 cases over 3 seeds: weekly cycles, drift, restart transients, ramps, small steps (+20–25%), partial-recovery spikes, rules A/B/C boundaries, sparse sampling. By label: `insufficient_data` 4/4, `no_change` 21/22 (v1: 14/22), `spike_recovery` 17/18, `step_stable` 24/30, `sustained_rise` 10/24. The remaining misses are mostly onset timing on very slow/accelerating rises (the label is right).
- **Runtime: 0.05s for all 8 dev cases**; worst-case 30,000-reading case 0.30s (limit 1.2s per case).

## Run it

```sh
MAKEFUN_INPUT_DIR=<kit>/examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

## License

MIT — see [LICENSE](LICENSE).
