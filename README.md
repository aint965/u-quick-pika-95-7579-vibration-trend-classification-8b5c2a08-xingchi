# Vibration Trend Classification and Onset Estimation

[![Bounty](https://img.shields.io/badge/bounty-make.fun-8A2BE2)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/release/python-3130/)

Entry for the [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) bounty on make.fun.

`main.py` (Python 3.13 standard library only) reads one JSON line per `.in`
file in `MAKEFUN_INPUT_DIR` (`timestamps`, `values`) and writes one JSON line
per `.out` file in `MAKEFUN_OUTPUT_DIR` with keys `label` and `onset_time`.

How it works: inactive floor readings are detected (gap-split on sorted
values plus a local two-sided level check), the active count/span rules
(A/B) for `insufficient_data` are applied, isolated glitches are removed,
then a robust windowed level curve (70th percentile, immune to daily/weekly
cycles and recurring operating levels) is fitted with step and hinge
(constant-then-linear) models to tell `step_stable` from `sustained_rise`,
a middle-peak plus recovery test finds `spike_recovery`, and a tail-only
departure test implements rule C for `insufficient_data`. Rise onsets come
from a breakpoint fit (constant baseline, then a sqrt/linear/quadratic
segment, plus a two-stage fit when the extra kink clearly helps) on the
cleaned points, falling back to the level-curve crossing estimate when the
pre-onset readings interleave operating levels; step onsets walk back along
a fitted ramp edge when the transition is a finite ramp, and spike onsets
use a 30%-of-peak crossing. Rule C's "return to an earlier high regime"
check reads the pre-transient window levels, so regimes erased by transient
removal still count. Onsets are estimated from the first sustained crossing
(step/spike) or the fitted breakpoint (rise), using the midpoint of a
bracketing gap when the change falls across an inactive period. Fully
deterministic.
