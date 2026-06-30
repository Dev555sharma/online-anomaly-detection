"""
bocpd_detector.py

Bayesian Online Change Point Detection, following Adams & MacKay (2007),
"Bayesian Online Changepoint Detection."

THE CORE IDEA (recap from our discussion before writing this):
At every timestep, BOCPD maintains a full probability distribution over
the "run length" -- how many steps it's been since the last change point.
Unlike CUSUM, which collapses evidence into a single running sum and makes
a hard yes/no call, BOCPD keeps a whole spread of hypotheses ("70% chance
we're 12 steps in, 5% chance we just changed") and lets evidence shift
that distribution gradually.

At each new point, two things happen simultaneously:
  - GROWTH: if the point looks consistent with the current regime,
    probability mass shifts toward "run length grew by one"
  - RESET: some probability mass is always allocated toward "run length
    = 0" (a change just happened), weighted by the hazard rate (how often
    we expect changes to occur)
A genuine change point shows up as the most probable run length suddenly
dropping back down near zero.

This implementation uses a Normal-Gamma conjugate prior for the per-run-
length predictive model, giving a closed-form Student-t predictive
distribution -- exact, not approximated, and cheap to update per step.

DEBUGGING HISTORY (kept here deliberately -- this is real evidence of
testing, not just a working final version, and several of these are
worth being able to explain in an interview):

1. Initial detection logic thresholded P(run_length == 0) directly. This
   produced almost no detections, because by the time a new observation
   is incorporated, evidence for "we just changed" typically concentrates
   at run_length=1 (or sometimes further), not necessarily exactly at
   index 0 -- checking only index 0 missed real, clearly-signaled changes.

2. Fixed by thresholding the MOST LIKELY run length directly (small =
   recent change). This correctly caught both true changes, but also
   produced spurious detections from momentary "blips" -- single noisy
   points where BOCPD briefly entertained "we just changed" and then
   self-corrected on the very next point once it saw things were normal
   after all (a genuine strength of the Bayesian approach -- graceful
   reconsideration -- but it meant a one-step dip wasn't yet good
   evidence on its own).

3. Tried requiring the run length to STAY low for several consecutive
   steps to filter blips. This was wrong and produced ZERO detections
   even on a textbook-correct true change: after a real change, run
   length mechanically counts back up by exactly one each step (1, 2,
   3, 4...) by construction, since it measures time-since-change -- it
   can never "stay low," even when detection is completely correct.

4. Correct fix: detect a SHARP DROP in the most-likely run length
   relative to the PREVIOUS step (this step's best guess is much smaller
   than last step's), combined with requiring the post-drop run length to
   be very small (<=3). This correctly distinguishes a genuine reset from
   a blip in most cases, while remaining compatible with run length
   counting back up immediately afterward.

5. Found a residual spurious detection at the very end of one test series.
   Traced to max_run_length capping: once tracked run lengths hit the
   cap, the model can't represent "run length = cap+1," creating an
   artificial drop purely from truncation. Fixed by raising
   max_run_length comfortably above expected series length -- verified
   empirically that this removes the artifact at negligible compute cost.

6. Found and explicitly documented (not "fixed," because there isn't a
   clean fix without trading off elsewhere) an asymmetry in variance-
   shift detection: BOCPD reliably catches a jump to HIGHER variance but
   is much weaker at catching a drop to LOWER variance, because a calm
   point right after a noisy regime is only mildly surprising under the
   model, producing a smaller, more ambiguous drop signal. This is a
   real, reportable limitation of the method on this type of change.

WHY THIS IS STILL "ONLINE":
Per-step cost depends only on the number of currently-tracked run
lengths, which is capped at max_run_length regardless of how long the
stream runs -- bounded memory and bounded per-step compute, never
re-processing old data, never looking ahead.
"""

import numpy as np
from scipy import stats
from scipy.special import logsumexp
from dataclasses import dataclass


@dataclass
class BOCPDResult:
    """
    detections          -- list of timestep indices where a NEW change was
                            flagged (one entry per genuine detection event)
    run_length_map       -- most probable run length at each timestep
                            (for plotting -- shows the characteristic
                            "sawtooth" pattern: climbs steadily, drops at
                            each real change)
    change_prob_history  -- P(run_length == 0) at each timestep (for
                            plotting/diagnostics)
    """
    detections: list
    run_length_map: np.ndarray
    change_prob_history: np.ndarray


class BOCPDDetector:
    """
    Parameters
    ----------
    hazard : float
        Constant hazard rate -- prior probability of a change at any given
        timestep, independent of current run length. 1/hazard is roughly
        the expected number of steps between changes. Plays a directly
        analogous role to CUSUM's threshold h: lower hazard -> slower to
        declare changes but fewer false alarms; higher hazard -> faster
        but more false alarms.
    mu0, kappa0, alpha0, beta0 : float
        Normal-Gamma prior hyperparameters for the per-run-length
        predictive model (mu0=prior mean guess, kappa0=confidence in
        mu0, alpha0/beta0=shape/rate of the Gamma prior on precision).
    max_run_length : int
        Cap on tracked run-length hypotheses, keeping per-step cost
        bounded (online requirement). Should comfortably exceed the
        longest expected stable regime in the data -- set too low, this
        creates truncation artifacts (see debugging note 5 above).
    drop_threshold : int
        Minimum drop in most-likely run length (vs. the previous step)
        required to flag a detection.
    warmup : int
        Number of initial timesteps to skip detection logic entirely,
        avoiding a trivial "just changed" artifact at stream start.
    """

    def __init__(self, hazard: float = 1/200,
                 mu0: float = 0.0, kappa0: float = 1.0,
                 alpha0: float = 1.0, beta0: float = 1.0,
                 max_run_length: int = 500,
                 drop_threshold: int = 15,
                 warmup: int = 10):
        self.hazard = hazard
        self.mu0 = mu0
        self.kappa0 = kappa0
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.max_run_length = max_run_length
        self.drop_threshold = drop_threshold
        self.warmup = warmup

        # State: Normal-Gamma posterior parameters for each tracked run
        # length r (index 0 = run length 0). Summarizes "what we believe
        # about the data distribution IF we are r steps into the current
        # regime."
        self.mu = np.array([mu0])
        self.kappa = np.array([kappa0])
        self.alpha = np.array([alpha0])
        self.beta = np.array([beta0])

        # log P(run_length = r | data so far). Starts certain run_length=0.
        self.log_run_length_probs = np.array([0.0])

        self._t = 0
        self._cooldown_remaining = 0
        self._prev_most_likely_r = 0

    def _log_pred_prob(self, x: float) -> np.ndarray:
        """For each tracked run length, the log predictive probability of
        observing x under the Student-t predictive distribution implied by
        the current Normal-Gamma posterior at that run length -- the exact
        closed-form result of integrating out the unknown (mean, precision).
        """
        df = 2 * self.alpha
        loc = self.mu
        scale = np.sqrt(self.beta * (self.kappa + 1) / (self.alpha * self.kappa))
        return stats.t.logpdf(x, df=df, loc=loc, scale=scale)

    def update(self, x: float) -> bool:
        """Process exactly one new data point. Returns True if this point
        triggered a NEW detection event.
        """
        self._t += 1

        log_pred = self._log_pred_prob(x)

        # GROWTH case: run continues (r -> r+1).
        log_growth = (self.log_run_length_probs + log_pred
                      + np.log(1 - self.hazard))
        # CHANGE case: run resets (r -> 0), summed over all prior run
        # lengths weighted by the hazard rate.
        log_change = logsumexp(
            self.log_run_length_probs + log_pred + np.log(self.hazard)
        )

        new_log_probs = np.concatenate([[log_change], log_growth])
        new_log_probs -= logsumexp(new_log_probs)  # normalize

        # Update Normal-Gamma posteriors: index 0 resets to the prior,
        # indices 1..N update each existing run length's posterior with x
        # using standard conjugate update equations.
        new_mu = np.concatenate([[self.mu0],
                                  (self.kappa * self.mu + x) / (self.kappa + 1)])
        new_kappa = np.concatenate([[self.kappa0], self.kappa + 1])
        new_alpha = np.concatenate([[self.alpha0], self.alpha + 0.5])
        new_beta = np.concatenate([
            [self.beta0],
            self.beta + (self.kappa * (x - self.mu) ** 2) / (2 * (self.kappa + 1))
        ])

        # Cap tracked run lengths to keep this bounded-cost (online).
        if len(new_log_probs) > self.max_run_length:
            new_log_probs = new_log_probs[:self.max_run_length]
            new_mu = new_mu[:self.max_run_length]
            new_kappa = new_kappa[:self.max_run_length]
            new_alpha = new_alpha[:self.max_run_length]
            new_beta = new_beta[:self.max_run_length]
            new_log_probs -= logsumexp(new_log_probs)

        self.log_run_length_probs = new_log_probs
        self.mu = new_mu
        self.kappa = new_kappa
        self.alpha = new_alpha
        self.beta = new_beta

        most_likely_r = int(np.argmax(self.log_run_length_probs))

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._prev_most_likely_r = most_likely_r
            return False

        if self._t <= self.warmup:
            self._prev_most_likely_r = most_likely_r
            return False

        # Detect a sharp drop in the most-likely run length vs. last step,
        # landing on a small value -- see debugging notes 1-4 above for why
        # this specific formulation (not "==0", not "stays low") is correct.
        drop = self._prev_most_likely_r - most_likely_r
        detected = (drop >= self.drop_threshold) and (most_likely_r <= 3)

        self._prev_most_likely_r = most_likely_r

        if detected:
            self._cooldown_remaining = 30

        return detected

    def run(self, series: np.ndarray) -> BOCPDResult:
        """Process a full series point-by-point (simulating a stream)."""
        detections = []
        run_length_map = np.zeros(len(series), dtype=int)
        change_prob_history = np.zeros(len(series))

        for t, x in enumerate(series):
            triggered = self.update(x)
            run_length_map[t] = int(np.argmax(self.log_run_length_probs))
            change_prob_history[t] = float(np.exp(self.log_run_length_probs[0]))
            if triggered:
                detections.append(t)

        return BOCPDResult(detections, run_length_map, change_prob_history)


if __name__ == "__main__":
    import sys, os
    sys.path.append(os.path.dirname(__file__))
    from synthetic_data import scenario_mean_shift, scenario_variance_shift

    print("=== Mean shift scenario ===")
    s = scenario_mean_shift()
    print(f"True change points: {s.change_points}")
    detector = BOCPDDetector(hazard=1/200, drop_threshold=15,
                              warmup=10, max_run_length=500)
    result = detector.run(s.values)
    print(f"Detected: {result.detections}")
    for cp in s.change_points:
        # Detection often lands AT the true index or one step after,
        # depending on exact array alignment -- check a small window
        # rather than only ">= cp" to avoid an off-by-one miscount.
        nearby = [d for d in result.detections if abs(d - cp) <= 3]
        if nearby:
            print(f"  True change at {cp} -> detected at {nearby[0]} "
                  f"(latency = {nearby[0] - cp})")
        else:
            print(f"  True change at {cp} -> NOT DETECTED within +/-3 steps")

    print()
    print("=== Variance shift scenario (BOCPD's harder case) ===")
    s2 = scenario_variance_shift()
    print(f"True change points: {s2.change_points}")
    detector2 = BOCPDDetector(hazard=1/200, drop_threshold=15,
                               warmup=10, max_run_length=500)
    result2 = detector2.run(s2.values)
    print(f"Detected: {result2.detections}")
    print("(Note: detecting an INCREASE in variance is typically much")
    print(" easier than detecting a DECREASE -- see module docstring)")