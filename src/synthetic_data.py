"""
synthetic_data.py

WHY THIS FILE EXISTS:
To measure things like "how many timesteps did it take the detector to notice
the change" or "how many false alarms did it raise," we need to know the TRUE
answer in advance. Real-world sensor data (like the SKAB files in data/skab/)
gives us realistic noise and shapes, but a human had to label it after the
fact -- we don't always know the *exact* timestep something changed, only
roughly which window.

Synthetic data lets us generate a series where WE decide exactly which
timestep is the true change point. That gives us perfect ground truth, which
is the only way to compute a clean "detection latency" number. This is
standard practice in the change-point detection literature (it's how CUSUM
and BOCPD were originally validated) -- not a shortcut.

WHAT THIS FILE PRODUCES:
A time series (just a 1D array of numbers, like a sensor reading over time)
built out of several "segments." Each segment has its own statistical
behavior (a mean, a noise level, maybe a trend). Between segments, we record
the exact index where the change happens -- that index is the ground truth
we'll test detectors against later.

THREE TYPES OF CHANGE WE SIMULATE:
1. Mean shift   -- the average level jumps (e.g. a sensor's baseline shifts)
2. Variance shift -- the noise/spread changes, even if the average stays put
3. Trend shift   -- the series starts drifting up/down instead of staying flat

Real anomalies aren't always "the number got bigger." A detector that only
catches mean shifts but misses variance shifts would fail in practice, so we
test against all three.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class Segment:
    """One stable 'regime' in the synthetic series.

    length     -- how many timesteps this segment lasts
    mean       -- the average value during this segment
    std        -- the noise level (standard deviation) during this segment
    trend      -- per-timestep drift added on top of the mean (0 = flat)
    """
    length: int
    mean: float = 0.0
    std: float = 1.0
    trend: float = 0.0


@dataclass
class SyntheticSeries:
    """Container for a generated series plus its ground truth.

    values        -- the actual numbers (what a detector would see)
    change_points -- the TRUE indices where a new segment started
                      (the answer key, not given to any detector)
    segment_labels -- which segment index each timestep belongs to
                       (useful for plotting/debugging)
    """
    values: np.ndarray
    change_points: list = field(default_factory=list)
    segment_labels: np.ndarray = None

    def to_dataframe(self) -> pd.DataFrame:
        """Convenience: package as a DataFrame with a timestep column,
        matching the shape of the real SKAB data so later code (detectors,
        plotting) can treat synthetic and real data the same way.
        """
        return pd.DataFrame({
            "timestep": np.arange(len(self.values)),
            "value": self.values,
            "segment": self.segment_labels,
        })


def generate_series(segments: list[Segment], seed: int = 42) -> SyntheticSeries:
    """Stitch together a list of Segments into one continuous series.

    Each segment is generated as: mean + trend*t_local + Gaussian noise(std)
    where t_local resets to 0 at the start of each segment (so 'trend' means
    "drift since this regime began," not "drift since time zero").

    A change point is recorded at the FIRST index of every segment after the
    first one -- that's the exact timestep the underlying process changed.
    """
    rng = np.random.default_rng(seed)

    values = []
    segment_labels = []
    change_points = []
    cursor = 0

    for seg_idx, seg in enumerate(segments):
        t_local = np.arange(seg.length)
        signal = seg.mean + seg.trend * t_local
        noise = rng.normal(loc=0.0, scale=seg.std, size=seg.length)
        segment_values = signal + noise

        values.append(segment_values)
        segment_labels.append(np.full(seg.length, seg_idx))

        if seg_idx > 0:
            change_points.append(cursor)  # first index of this new segment

        cursor += seg.length

    return SyntheticSeries(
        values=np.concatenate(values),
        change_points=change_points,
        segment_labels=np.concatenate(segment_labels),
    )


# ---------------------------------------------------------------------------
# Pre-built scenarios -- one per change type, so we can test detectors
# against each type of change in isolation before mixing them together.
# ---------------------------------------------------------------------------

def scenario_mean_shift(seed: int = 42) -> SyntheticSeries:
    """A baseline level that jumps twice. Easiest case -- most detectors,
    including a naive 'is this far from the recent average' rule, should
    catch this. Used as a sanity check / lower bound on difficulty.
    """
    segments = [
        Segment(length=300, mean=0.0, std=1.0),
        Segment(length=300, mean=5.0, std=1.0),   # jump up
        Segment(length=300, mean=2.0, std=1.0),   # jump back down (partially)
    ]
    return generate_series(segments, seed=seed)


def scenario_variance_shift(seed: int = 42) -> SyntheticSeries:
    """The average stays at 0 the whole time, but the noise level changes.
    This is the harder, more realistic case -- a method that just watches
    the mean (like a simple moving-average threshold) will completely miss
    this, which is exactly the point: it tests whether a detector is
    actually distribution-aware or just tracking the mean.
    """
    segments = [
        Segment(length=300, mean=0.0, std=1.0),
        Segment(length=300, mean=0.0, std=4.0),   # noisier, same average
        Segment(length=300, mean=0.0, std=1.5),
    ]
    return generate_series(segments, seed=seed)


def scenario_trend_shift(seed: int = 42) -> SyntheticSeries:
    """The series goes from flat to steadily drifting. This simulates
    gradual equipment degradation (e.g. a bearing slowly wearing down)
    rather than a sudden jump -- a realistic and harder detection case
    because the change isn't a single sharp jump, it's a change in slope.
    """
    segments = [
        Segment(length=300, mean=10.0, std=1.0, trend=0.0),
        Segment(length=300, mean=10.0, std=1.0, trend=0.05),  # starts drifting
        Segment(length=300, mean=10.0, std=1.0, trend=-0.05), # drifts the other way
    ]
    return generate_series(segments, seed=seed)


def scenario_mixed(seed: int = 42) -> SyntheticSeries:
    """All three change types in one series, in sequence. This is the main
    scenario we'll report headline latency/false-alarm numbers on, since
    it's the closest thing to realistic streaming sensor data, which rarely
    misbehaves in only one way.
    """
    segments = [
        Segment(length=250, mean=0.0, std=1.0, trend=0.0),
        Segment(length=250, mean=4.0, std=1.0, trend=0.0),    # mean shift
        Segment(length=250, mean=4.0, std=3.0, trend=0.0),    # variance shift
        Segment(length=250, mean=4.0, std=1.0, trend=0.04),   # trend shift
    ]
    return generate_series(segments, seed=seed)


if __name__ == "__main__":
    # Quick smoke test: generate each scenario and print basic stats so we
    # can sanity-check this file works before building anything on top of it.
    for name, fn in [
        ("mean_shift", scenario_mean_shift),
        ("variance_shift", scenario_variance_shift),
        ("trend_shift", scenario_trend_shift),
        ("mixed", scenario_mixed),
    ]:
        s = fn()
        print(f"{name}: length={len(s.values)}, true change points={s.change_points}")
        print(f"  value range: [{s.values.min():.2f}, {s.values.max():.2f}], "
              f"mean={s.values.mean():.2f}, std={s.values.std():.2f}")