# Vibration Trend Classification and Onset Estimation

Entry for make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3.13, standard library only) reads one irregularly
sampled vibration series per `.in` file and reports its underlying trend
plus the time its baseline first departed:

- `sustained_rise` — keeps rising through the end of the series
- `step_stable` — persistent step up to a higher plateau
- `spike_recovery` — genuine multi-reading elevation that recovers
- `no_change` — including negligible drift and temporary effects alone
- `insufficient_data` — fewer than 15 active readings, an active span
  under 14 days, or a departure that cannot be confirmed

Method, in short: work in log10 amplitude; split off low inactive
(floor) readings; apply the data rules; look for short spikes directly
on the raw active readings with a time-based donut baseline; otherwise
fit step / flat-then-rise / spike shapes on binned levels (bin median
and upper-half median, cross-checked so a mix shift of recurring
operating levels cannot pose as a change); refine the onset on the raw
readings; and require the change to be confirmed by enough readings on
both sides of the onset.

Deterministic, no network, no wall clock. Runs in well under the
1.2 s per-case cap, including a 30,000-reading series.

## Usage

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Each `*.in` file produces a matching `*.out` file with
`{"label": ..., "onset_time": ...}`.
