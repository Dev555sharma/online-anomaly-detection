# Theory Notes

Short derivations behind the two statistically-grounded detectors in this
project. (HalfSpaceTrees, the third detector, is non-parametric — it has
no closed-form derivation to give, by design; see its module docstring in
`src/online_ml_detector.py` for its reasoning instead.)

## CUSUM

### Setup

Assume a sequence of observations $x_1, x_2, \ldots$ that are, under
normal operation, independently distributed as $\mathcal{N}(\mu_0,
\sigma^2)$ for known baseline mean $\mu_0$ and standard deviation
$\sigma$. We want to detect, as quickly as possible, the first time $t$
at which the true mean shifts to some different value $\mu_1 \neq \mu_0$.

### Where the update rule comes from

CUSUM is most directly motivated as a repeated sequential probability
ratio test (SPRT). At each step, consider the log-likelihood ratio of
"the mean just shifted by some amount" versus "the mean is still
$\mu_0$":

$$
\ell_t = \log \frac{p(x_t \mid \mu_1)}{p(x_t \mid \mu_0)}
$$

For Gaussian observations with shift size $\delta = \mu_1 - \mu_0$, this
simplifies (after standardizing $z_t = (x_t - \mu_0)/\sigma$) to a linear
function of $z_t$: each observation contributes evidence proportional to
how far it sits from the null mean, in standardized units, biased toward
the hypothesized shift.

CUSUM accumulates this evidence across time, but with a key
modification: instead of letting the accumulated log-likelihood ratio
drift arbitrarily negative when the null is true (which would still
eventually cross zero from below purely by chance, just slowly), it
floors the running sum at zero after each step. This is what makes it
*online* and *able to re-arm indefinitely*: a sum that's been driven to
zero by a stretch of normal data is no worse off than starting fresh,
rather than carrying a large negative "debt" that a real future change
would have to first overcome.

### The actual recursion (two-sided, as implemented)

Let $k$ be a fixed "drift allowance" (in standardized units) and $h$ a
detection threshold. The implementation in `cusum_detector.py` tracks
two running sums:

$$
S^+_t = \max\big(0,\ S^+_{t-1} + z_t - k\big), \qquad
S^-_t = \max\big(0,\ S^-_{t-1} - z_t - k\big)
$$

where $z_t = (x_t - \mu_0)/\sigma$. A detection is declared the first
time either $S^+_t > h$ (evidence of an upward shift) or $S^-_t > h$
(downward shift).

$k$ acts as the slack absorbed before evidence starts accumulating — it's
typically set to about half the standardized shift size you want to be
sensitive to ($k \approx \delta/2\sigma$), since this is the value that
(asymptotically) minimizes the expected detection delay for a true shift
of that size, a classical result from the SPRT framework underlying
CUSUM. $h$ controls the false-alarm/latency tradeoff directly: this
project empirically measured this exact tradeoff (see the threshold
sweep in `cusum_detector.py`'s smoke test and the discussion in
`README.md`) — raising $h$ from 5.0 to 10.0 eliminated all observed false
alarms on the mean_shift scenario while leaving true-change latency
unchanged at 1 timestep.

### Multi-change extension (not in the original Page 1954 formulation)

The classical CUSUM test is designed to detect a *single* change and
then stop. This project's streaming setting needs to keep monitoring
indefinitely for repeated changes, which required two additions beyond
the textbook recursion (both documented in detail, with the empirical
debugging that motivated them, in `cusum_detector.py`'s module
docstring):

1. **Refractory period after detection** — suppress new detections for a
   fixed window after one fires, since the sums would otherwise
   immediately re-cross threshold while the mean is still in its new
   (shifted) state.
2. **Re-baselining** — after the refractory period ends, re-estimate
   $\mu_0$ and $\sigma$ from a recent window of post-detection data, so
   the detector starts asking "has the process changed *again*" rather
   than "has it ever deviated from where it started."

## Bayesian Online Change Point Detection (BOCPD)

### The core object: a distribution over run length

Define the *run length* $r_t$ at time $t$ as the number of observations
since the most recent change point. BOCPD's central idea (Adams &
MacKay, 2007) is to maintain the full posterior distribution
$P(r_t \mid x_{1:t})$ at every timestep, rather than collapsing it to a
point estimate the way CUSUM's two running sums implicitly do.

### The recursion

The posterior is updated via a message-passing recursion over two cases
at each new observation $x_t$:

**Growth** (the run continues, $r_{t-1} \to r_t = r_{t-1}+1$):

$$
P(r_t = r_{t-1}+1,\ x_{1:t}) = P(r_{t-1},\ x_{1:t-1}) \cdot
\pi^{(r_{t-1})}(x_t) \cdot (1-H(r_{t-1}))
$$

**Reset** (a change just happened, $r_t = 0$), summed over all possible
prior run lengths:

$$
P(r_t = 0,\ x_{1:t}) = \sum_{r_{t-1}} P(r_{t-1},\ x_{1:t-1}) \cdot
\pi^{(r_{t-1})}(x_t) \cdot H(r_{t-1})
$$

where $\pi^{(r)}(x_t)$ is the *predictive probability* of $x_t$ under
the model associated with run length $r$ (see below), and $H(r)$ is the
**hazard function** — the prior probability of a change occurring given
the run has lasted $r$ steps so far. This project uses a constant hazard
$H(r) = h$ for all $r$ (implemented as `self.hazard` in
`bocpd_detector.py`), which corresponds to assuming run lengths between
changes follow a geometric distribution with rate $h$ — i.e., $1/h$ is
roughly the expected number of steps between changes, playing a role
directly analogous to CUSUM's threshold $h$ in controlling the
detection-speed/false-alarm tradeoff.

After computing both cases for every currently-tracked $r_{t-1}$, the
results are concatenated (index 0 = the reset case, indices $1, \ldots$
= each grown run length) and renormalized to form the new posterior
$P(r_t \mid x_{1:t})$.

### The predictive distribution: where the implementation's specific choice comes in

$\pi^{(r)}(x_t)$ requires a model of "what the next observation should
look like, given $r$ observations have been seen since the last change."
This project uses a **Normal-Gamma conjugate prior** on the unknown
(mean, precision) pair underlying each run-length hypothesis, since this
gives an exact closed-form predictive distribution rather than requiring
numerical integration at every step (a meaningful efficiency
consideration for an online method).

Under a Normal-Gamma$(\mu, \kappa, \alpha, \beta)$ posterior, the
predictive distribution for the next observation is a **Student-t**
distribution:

$$
\pi^{(r)}(x_t) = \text{Student-t}\left(x_t;\ \nu = 2\alpha,\ \text{loc} = \mu,\ \text{scale} = \sqrt{\frac{\beta(\kappa+1)}{\alpha\kappa}}\right)
$$

— exactly the parameterization implemented in `_log_pred_prob()` in
`bocpd_detector.py`.

Each run length's Normal-Gamma parameters are then updated via the
standard conjugate update equations after incorporating $x_t$:

$$
\mu' = \frac{\kappa\mu + x_t}{\kappa+1}, \quad
\kappa' = \kappa+1, \quad
\alpha' = \alpha + \tfrac{1}{2}, \quad
\beta' = \beta + \frac{\kappa(x_t-\mu)^2}{2(\kappa+1)}
$$

A genuine change point manifests as the *posterior mode* of $r_t$
dropping sharply — e.g., from "most likely 150 steps into this regime"
to "most likely 1 step in" — since this is the signature of the reset
term suddenly dominating the growth term in the recursion above.

### A detection-logic subtlety found empirically, not assumed from theory

Thresholding $P(r_t = 0 \mid x_{1:t})$ directly — the seemingly obvious
choice — was tried first and performed poorly: by the time enough
evidence has accumulated to be confident a change happened, the
posterior mode has often already moved to $r_t=1$ or further, not
necessarily concentrated exactly at $r_t=0$. The implementation instead
thresholds a *sharp drop* in the posterior mode itself between
consecutive timesteps (see the detailed debugging history documented in
`bocpd_detector.py`'s module docstring, including a documented dead end:
requiring the mode to *stay* low for several steps, which is
mathematically impossible to satisfy even on a correct detection, since
$r_t$ mechanically increments by exactly one each step after a genuine
reset).

## References

- Page, E. S. (1954). Continuous Inspection Schemes. *Biometrika*, 41(1/2), 100–115.
- Adams, R. P., & MacKay, D. J. C. (2007). Bayesian Online Changepoint
  Detection. *arXiv:0710.3742*.