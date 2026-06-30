# Online Change Point and Anomaly Detection for Streaming Time Series

A from-scratch implementation and empirical comparison of three online
(real-time, single-pass) change point detection methods — spanning
classical sequential statistics, Bayesian inference, and streaming
machine learning — evaluated on both controlled synthetic data and real
industrial sensor data.

Built as a portfolio project for a PhD application to the University of
Oslo (Department of Mathematics, Statistics and Data Science Section),
for a position on online anomaly detection in streaming maritime sensor
data. The project targets the specific gap between general machine
learning experience and the posting's emphasis on *online, real-time*
detection under computational efficiency constraints — see
[Why this project](#why-this-project) below for the reasoning.

## What's implemented

Three detectors, each processing data strictly one point at a time
(no batch access, no looking ahead, bounded memory):

| Method | Family | File |
|---|---|---|
| CUSUM | Classical sequential statistics (Page, 1954) | `src/cusum_detector.py` |
| BOCPD | Bayesian online inference (Adams & MacKay, 2007) | `src/bocpd_detector.py` |
| HalfSpaceTrees | Streaming ML / online Isolation Forest variant | `src/online_ml_detector.py` |

See [THEORY.md](THEORY.md) for the underlying math and derivations behind
each method.

## Why three different methods, not one

The goal wasn't just "implement an anomaly detector" — it was to cover
genuinely different detection philosophies under the same online
constraint, since they make different assumptions and fail in different,
informative ways:

- **CUSUM** assumes deviations are roughly Gaussian around a known
  baseline and explicitly tracks *how far* the mean has shifted, in
  standardized units. Cheapest by far (~0.001 ms/point), but only built
  to detect shifts in the mean.
- **BOCPD** makes no parametric commitment beyond a Normal-Gamma
  predictive model and instead reasons probabilistically about *how long
  it's been since the last change*. More expensive (~0.5 ms/point, a
  ~400x gap vs CUSUM — see [Results](#results)) but more naturally
  handles ambiguous, gradually-accumulating evidence.
- **HalfSpaceTrees** makes no distributional assumption at all — it asks
  whether a point is spatially novel relative to recently-seen data. This
  buys distribution-agnosticism but trades away CUSUM's sensitivity to
  the *magnitude* of a shift (see [Results](#results)).

## Results

### Synthetic data (controlled, ground-truth change points)

Four scenarios test different *kinds* of change a real sensor stream
might exhibit: a sudden level shift, a change in noise/spread with the
mean held constant, a gradual drift (changing slope), and all three
combined in sequence. Each (detector, scenario) pair was run across 15
independent noise realizations; results below are mean ± std.

| Scenario | Detector | Latency (steps) | Detection rate | False alarms /100 steps | ms/point |
|---|---|---|---|---|---|
| mean_shift | CUSUM | 2.3 ± 1.3 | 100% | 0.02 ± 0.04 | 0.0014 |
| mean_shift | BOCPD | 0.3 ± 0.6 | 90% | 0.03 ± 0.05 | 0.5307 |
| mean_shift | HalfSpaceTrees | 8.9 ± 11.5 | 97% | 0.12 ± 0.03 | 0.1312 |
| variance_shift | CUSUM | 7.1 ± 5.1 | 50% | 0.01 ± 0.04 | 0.0014 |
| variance_shift | BOCPD | 1.5 ± 1.8 | 43% | 0.01 ± 0.04 | 0.5416 |
| variance_shift | HalfSpaceTrees | 1.8 ± 1.9 | 50% | 0.93 ± 0.14 | 0.1305 |
| trend_shift | CUSUM | 31.4 ± 6.6 | 87% | 1.10 ± 0.03 | 0.0017 |
| trend_shift | BOCPD | 0.2 ± 0.4 | 50% | 0.06 ± 0.06 | 0.5418 |
| trend_shift | HalfSpaceTrees | 15.8 ± 8.7 | 50% | 0.79 ± 0.11 | 0.1324 |
| mixed | CUSUM | 10.1 ± 11.4 | 67% | 0.42 ± 0.09 | 0.0014 |
| mixed | BOCPD | 0.9 ± 0.8 | 51% | 0.04 ± 0.07 | 0.5387 |
| mixed | HalfSpaceTrees | 4.1 ± 5.5 | 64% | 0.63 ± 0.11 | 0.1281 |

Full numbers in [`results/evaluation_results.csv`](results/evaluation_results.csv),
reproducible via `python src/evaluation.py`.

A few results are worth reading carefully rather than at face value —
both are explained in full in the comments at the top of `evaluation.py`:

- **The variance_shift detection rate sits around 43–53% for every
  method.** This isn't a tuning failure — it's a consistent, convergent
  finding across three structurally unrelated detection approaches: all
  three reliably catch a jump to *higher* variance but struggle with a
  drop back to *lower* variance, since a calmer-than-recent point is only
  mildly surprising under any of these methods' learned sense of
  "normal." Detecting a variance *decrease* is genuinely harder than
  detecting an increase.
- **CUSUM's trend_shift false-alarm rate (1.10/100) is not 1.10
  independent false positives.** CUSUM is a mean-shift detector; applied
  to a continuously drifting trend, it correctly detects the onset with
  some delay, then keeps re-firing as the trend keeps moving further from
  each re-baselined reference point. These are repeated, mathematically
  expected re-detections of the *same* ongoing trend, not noise.

### Real data: SKAB (Skoltech Anomaly Benchmark)

The synthetic scenarios validate that each detector's underlying logic
is implemented correctly, but they can't show what happens on real
sensor data with real structure the synthetic generator doesn't produce.
For that, all three detectors were run — using the exact same
configurations validated on synthetic data, with no per-dataset
retuning — against [SKAB](https://github.com/waico/SKAB) (Katser &
Kozitsin, 2020), a published, citable benchmark of multivariate sensor
readings from a real water circulation testbed at Skoltech, with genuine
labeled changepoints induced via controlled valve operations.

![SKAB detector comparison](results/skab_detector_comparison.png)

The honest finding here: this sensor channel (`Current`, chosen after
checking which of SKAB's 8 channels showed the clearest signal at the
labeled changepoints) has a genuine, quantified ~80–93 step oscillation
even during normal operation — a real valve duty cycle, confirmed via
FFT-based periodogram, not noise. None of the three detectors model
seasonality; all assume deviations from a roughly stationary baseline.
This produces real false-alarm activity during "normal" periods across
all three methods (most for HalfSpaceTrees, least for the more
conservative BOCPD), and is reproducible via `python notebooks/skab_demo.py`.

This is the central takeaway of the real-data test: clean synthetic
benchmarks confirm detection logic is correctly implemented, but real
industrial data has structural properties — like genuine cyclicity —
that simple stationary-baseline detectors don't natively handle, and
that only becomes visible by testing against real labeled data.

## Project structure
src/

synthetic_data.py      - ground-truth scenario generator (4 change types)

cusum_detector.py       - CUSUM, with online re-baselining for multi-change streams

bocpd_detector.py       - Bayesian Online Change Point Detection

online_ml_detector.py   - River HalfSpaceTrees streaming ML baseline

evaluation.py           - 15-seed evaluation across all detectors x scenarios

notebooks/

skab_demo.py            - real-data validation against SKAB

data/skab/                - SKAB sensor data files (industrial testbed, labeled)

results/                  - generated plots and evaluation_results.csv

THEORY.md                 - derivations and math behind each method

## Reproducing the results

```bash
pip install river ruptures statsmodels numpy pandas matplotlib

python src/synthetic_data.py      # sanity-check the data generator
python src/cusum_detector.py      # CUSUM on the mean_shift scenario
python src/bocpd_detector.py      # BOCPD on mean_shift + variance_shift
python src/online_ml_detector.py  # HalfSpaceTrees on the same two
python src/evaluation.py          # full 15-seed evaluation, ~35-40s
python notebooks/skab_demo.py     # real SKAB data validation
```

## Why this project

The UiO posting calls for "trustworthy statistical and machine learning
methods for anomaly detection" in streaming maritime sensor data, with
explicit emphasis on online, real-time detection under strict
computational efficiency and latency constraints. My background going
into this (industrial BI/anomaly detection work at Asian Paints and Pure
Storage, modern ML portfolio work in self-supervised learning, GNNs, and
RL) was strong on general anomaly detection and modern ML, but
exclusively *batch/retrospective* — flagging anomalies after the fact in
dashboards and migration pipelines, never under an explicit online,
single-pass, bounded-latency constraint.

This project was built specifically to close that gap: to actually
implement, debug, and empirically stress-test detection methods under
the real constraint the posting describes, across both classical
statistical theory and modern streaming ML, rather than only describing
the gap in a cover letter.

## References

- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1-2), 100–115.
- Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint
  Detection. *arXiv:0710.3742*.
- Katser, I. D., & Kozitsin, V. O. (2020). Skoltech Anomaly Benchmark
  (SKAB). Kaggle. https://doi.org/10.34740/KAGGLE/DSV/1693952
  [github.com/waico/SKAB](https://github.com/waico/SKAB)