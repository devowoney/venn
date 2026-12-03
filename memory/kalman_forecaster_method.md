# Potential-well Kalman forecaster — method

> Paper-ready description of VENN module 2's potential-well Kalman forecaster (D-058). Design discussion:
> `conditional_forecast_design.md` §19–§20; results: `findings.md` F-57, F-58. Code: `src/models/kalman_forecaster.py`,
> `src/models/dist_forecaster.py` (reader), `src/train/train_kalman_forecaster.py`, `config/kalman_forecaster.yaml`.
> Written 2026-11-17.

## 1. Overview

The forecaster outputs the predictive distribution $p\big(z_i(t+a)\mid z_{\le t}\big)$ of every latent channel
$i = 1,\dots,K$ at leads $a = 1,\dots,A$ ($A = 64$). It has two parts:

1. **Physics reader** (learned): an attention network reads the joint latent history up to launch $t$. For each channel
   it outputs five physical parameters $\theta_i(t) = (k, \gamma, \sigma, r, q)$.
2. **Kalman filter** (fixed equations): given $\theta_i(t)$, a linear state-space model treats channel $i$ as a damped
   particle in a quadratic potential well around a slowly drifting tendency. A causal Kalman filter estimates the
   particle's current state from the channel's own past, and exact propagation of that state gives a Gaussian forecast.

The two parts are trained end to end: the Kalman recursion is differentiable, so the log score of the forecast trains
the reader. The reader never receives a target for $\theta$.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $z_t \in \mathbb{R}$ | **Observation**: one channel's latent value at step $t$ (module 1's encoder output, canonical units) |
| $y_t$ | Hidden **position** of the particle: the part of $z_t$ explained by the dynamics |
| $v_t$ | Hidden **velocity**, $\mathrm{d}y/\mathrm{d}t$ |
| $m_t$ | Hidden **tendency**: the bottom of the well, which drifts slowly |
| $s_t = (y_t, v_t, m_t)^\top$ | State vector |
| $k$ | Well curvature (squared angular frequency $\omega^2$); natural period $2\pi/\sqrt{k}$ steps |
| $\gamma$ | Friction (damping) per step |
| $\sigma$ | Standard deviation of the random velocity kicks |
| $r$ | Observation-noise variance: the part of $z$ the well does not explain |
| $q$ | Drift variance of the tendency per step |
| $W$ | Filter window length ($W = 512$ steps) |

The time step is $\Delta t = 1$. Each channel is modelled independently; channels interact only through the reader
(§6).

## 3. State-space model

### 3.1 Continuous dynamics

The particle moves in the quadratic potential $U(y - m) = \tfrac12 k (y - m)^2$ (a Langevin oscillator), and the
tendency follows a random walk:

$$
\begin{aligned}
\mathrm{d}y &= v\,\mathrm{d}t, \\
\mathrm{d}v &= \big[-k\,(y - m) - \gamma\, v\big]\,\mathrm{d}t + \sigma\,\mathrm{d}W_v, \\
\mathrm{d}m &= \sqrt{q}\;\mathrm{d}W_m,
\end{aligned}
$$

where $W_v$ and $W_m$ are independent Wiener processes. In matrix form, $\mathrm{d}s = F s\,\mathrm{d}t + \mathrm{d}\beta$, with

$$
F = \begin{pmatrix} 0 & 1 & 0 \\ -k & -\gamma & k \\ 0 & 0 & 0 \end{pmatrix},
\qquad
G = \operatorname{diag}(0,\ \sigma^2,\ q),
$$

where $G$ is the spectral density of the noise $\mathrm{d}\beta$.

How the model encodes the two physical ideas behind it:
- **Restoring force.** The term $-k(y - m)$ grows with the distance from the tendency, so moves back toward $m$ become
  more likely the further the particle is from it.
- **Turning points.** When $v \approx 0$ while $|y - m|$ is large, the potential energy turns into motion back toward $m$.

The stationary law of $(y - m)$ for fixed $m$ is Gaussian with variance $\sigma^2 / (2\gamma k)$. The damping ratio
$\zeta = \gamma / (2\sqrt{k})$ sets the regime: oscillating ($\zeta < 1$) or relaxing ($\zeta > 1$).

### 3.2 Observation model

The forecaster sees only the latent value, not the state:

$$
z_t = H s_t + \varepsilon_t, \qquad H = (1,\ 0,\ 0), \qquad \varepsilon_t \sim \mathcal{N}(0, r).
$$

So $y_t$ is a *smoothed* version of $z_t$, and $z_t - y_t$ is treated as noise. The ratio between $r$ and the process
noise $(\sigma^2, q)$ decides how much of the observed variability counts as dynamics and how much as noise.

### 3.3 Exact discretisation

The model is linear, so the one-step transition is exact:

$$
s_t = \Phi\, s_{t-1} + w_t, \qquad w_t \sim \mathcal{N}(0, Q), \qquad \Phi = e^{F\Delta t},
\qquad Q = \int_0^{\Delta t} e^{F\tau} G\, e^{F^\top\tau}\,\mathrm{d}\tau .
$$

Both are computed with one matrix exponential (Van Loan, 1978):

$$
\exp\!\left(\begin{pmatrix} -F & G \\ 0 & F^\top \end{pmatrix}\Delta t\right)
= \begin{pmatrix} \cdot & E_{12} \\ 0 & E_{22} \end{pmatrix},
\qquad \Phi = E_{22}^\top, \qquad Q = \Phi\, E_{12},
$$

and $Q$ is then symmetrised. To first order in $\Delta t$,
$\Phi \approx \begin{pmatrix} 1 & 1 & 0 \\ -k & 1-\gamma & k \\ 0 & 0 & 1 \end{pmatrix}$.

## 4. Causal state estimation (Kalman filter)

At launch $t$, the filter runs over the window $z_{t-W+1}, \dots, z_t$ with the parameters $\theta(t)$ held fixed over
the whole window. It keeps the state estimate $\hat s$ and its error covariance $P$.

**Initialisation (diffuse).** At the first value of the window,
$\hat s = (z_{t-W+1},\ 0,\ z_{t-W+1})^\top$ and $P = \operatorname{diag}(1,\ 0.1,\ 1)$.

**Recursion.** For each later step $j$ in the window:

*Predict:*
$$
\hat s^- = \Phi\,\hat s, \qquad P^- = \Phi P \Phi^\top + Q.
$$

*Update with the observation $z_j$:*
$$
e_j = z_j - H\hat s^-, \qquad S_j = H P^- H^\top + r = P^-_{yy} + r, \qquad
g_j = \frac{P^- H^\top}{S_j} \in \mathbb{R}^3,
$$
$$
\hat s = \hat s^- + g_j\, e_j, \qquad P = (I - g_j H)\,P^- .
$$

Here $e_j$ is the innovation (the surprise) and $g_j$ is the Kalman gain. After the last step the filter returns
$(\hat s_{t\mid t}, P_{t\mid t})$.

**How the gain smooths.** The gain splits each surprise between position, velocity and tendency:
- When $r \gg P^-_{yy}$, the gain is small and $\hat y$ barely reacts to a single observation. This is the smoothing
  that keeps local noise from being read as dynamics.
- The velocity is never estimated by finite differences. It is corrected through $g_v = P^-_{vy}/S_j$, so it moves
  much only when several surprises point the same way.
- The tendency, with $q$ small, averages over long times.

**Scope.** The filter is causal: it uses no future data and no smoother. It uses only the channel's own past
observations. Nothing external is assimilated and nothing upstream (the encoder, other channels, the field) is
corrected. It is therefore a state estimator inside the forecaster, not a data-assimilation system. The filter is
restarted at each launch on that launch's window.

## 5. Forecast

With no further observations, the filtered state is propagated through the same physics for $a = 1, \dots, A$:

$$
\hat s_{t+a\mid t} = \Phi^{a}\,\hat s_{t\mid t}, \qquad
P_{t+a\mid t} = \Phi\,P_{t+a-1\mid t}\,\Phi^\top + Q,
$$

$$
p\big(z(t+a)\mid z_{\le t}\big) = \mathcal{N}\!\big(\mu_a,\ \varsigma_a^2\big), \qquad
\mu_a = \big(\hat s_{t+a\mid t}\big)_y, \qquad \varsigma_a^2 = \big(P_{t+a\mid t}\big)_{yy} + r .
$$

- **Mean.** A damped oscillation that relaxes toward $\hat m_t$. Its phase is set by the estimated $(\hat y_t, \hat v_t)$,
  so it turns at crests the way the truth does.
- **Width.** It depends on the state: it starts from the filter's uncertainty about $(y, v, m)$ and grows with lead as
  the process noise accumulates.
- **Joint distribution across channels.** A fixed Gaussian copula per lead: the correlation of the held-out normal
  scores $(z - \mu_a)/\varsigma_a$, shrunk 10 % toward the identity (D-057).

## 6. Physics reader

The parameters are read per channel and per launch by the channel-query attention network of D-057
(`DistForecaster.encode`).

1. **Trunk.** Causal self-attention over time, with rotary positions, on tokens
   $[z_t, \Delta z_t] \in \mathbb{R}^{2K}$ (3 blocks, width $d = 64$, 4 heads). It gives a joint-history memory $h_{\le t}$.
2. **Channel queries.**
   $q_i(t) = e_{\text{family}(i)} + \mathrm{CNN}(\text{kernel}_i) + \mathrm{Lin}\big(z_i(t),\ z_i(t-\ell) - z_i(t)\big)_{\ell=1..16}$.
   The terms are the observer's dynamic family of the channel (stationary, cyclic, chaotic or noise), an embedding of
   its spatial footprint, and its own short delay embedding.
3. **Query blocks** (2 blocks). Each query cross-attends causally to $h_{\le t}$, then attends across channels at the
   same launch.
4. **Physics head.** $\rho_i(t) = b_i + \mathrm{Lin}(q_i(t)) \in \mathbb{R}^5$, where $b_i$ is a learned per-channel offset.
   The head is initialised to zero, so training starts from the default physics below.

Each raw output is mapped log-uniformly into a bounded range:

$$
\theta = \exp\!\big(\log\theta_{\min} + (\log\theta_{\max} - \log\theta_{\min})\ \mathrm{sigmoid}(\rho + c)\big),
$$

where $c$ is chosen so that $\rho = 0$ gives $\theta_{\text{init}}$.

| Parameter | Range | Init | Note |
|---|---|---|---|
| $k$ | $[10^{-6}, 1]$ | $10^{-2}$ | periods from about 6 to about 6000 steps |
| $\gamma$ | $[10^{-3}, 3]$ | $5\cdot10^{-2}$ | from nearly free oscillation to overdamped |
| $\sigma$ | $[10^{-4}, 2]$ | $2\cdot10^{-2}$ | velocity kick std per step |
| $r$ | $[10^{-6}, 2]$ | $10^{-2}$ | observation-noise variance |
| $q$ | $[10^{-9}, 10^{-2}]$ | $10^{-5}$ | tendency drift variance per step |

**Control (`physics: static`).** No reader; $\theta_i = \text{bounded}(b_i)$ is constant for each channel. Comparing
with it measures what reading the history adds.

## 7. Training

- **Loss.** The negative Gaussian log score, averaged over launches, leads and channels:
  $\mathcal{L} = -\frac{1}{N}\sum \log \mathcal{N}\big(z_i(t+a);\ \mu_{i,a}(t),\ \varsigma^2_{i,a}(t)\big)$.
  Gradients flow through the forecast propagation, the $W$-step filter recursion and the matrix exponential into
  $\theta$, and from there into the reader. The recursion runs in float64.
- **Data.** Latent series of observer seed 0 on $[0, 8000)$, in canonical units. Targets $< 7750$ are used for fitting,
  $[7750, 8000)$ for checkpoint selection and the copula fit, and $[8000, 10000)$ for validation.
- **Optimisation.** 4000 steps of AdamW with a cosine-annealed learning rate starting at $10^{-4}$ ($10^{-2}$ for the static control), no weight
  decay and gradient clipping at 1. Each step uses 2 sequences of 256 random launches each. The best held-out
  checkpoint is kept. Larger learning rates diverge under the log score (F-57: the curvature grows like $1/\varsigma^2$
  as the widths sharpen).

## 8. Assumptions and limitations

1. **One quadratic well per channel.** The forecast mean is a single damped sinusoid with one frequency per channel.
   Channels that mix several periods, or modes whose phase is spread over several channels, cannot be followed beyond
   about a quarter period (F-58).
2. **Physics fixed within a launch's window.** $\theta(t)$ is applied to all $W$ past steps of that launch.
3. **Channels are independent in the filter.** Cross-channel structure enters only through the reader (which physics)
   and the copula (joint sampling). There is no cross-channel state covariance.
4. **Gaussian marginals.** The skewed and flat-topped family shapes of D-057 are not represented. A non-quadratic
   well with a particle filter is the planned extension.

## 9. Results (seed 0, validation, F-58)

RMSE of the forecast mean, in canonical $z$:

| Lead | Kalman (reader) | Kalman (static) | D-057 dist. forecaster | Module 1 |
|---|---|---|---|---|
| 1 | **0.330** | 0.363 | 0.387 | 0.291 |
| 8 | 0.636 | 0.651 | 0.560 | 0.379 |
| 32 | 0.816 | 0.831 | 0.588 | 0.603 |

**Short leads.** The median follows the truth's turns, and the per-channel log score at lead 1 is the best of the
distributional models (+0.741). The fitted physics matches the families:
- Stationary channels: $\sqrt r \approx 0.75$, so their wiggles are read as noise.
- Cyclic channels: $\sqrt r \approx 0.03$, periods of 60–300 steps, $\zeta \approx 0.13$ (oscillating).
- Chaotic channels: $\sqrt r \approx 0.01$, period about 30 steps, $\zeta \approx 1.5$ (relaxing).

**Long leads.** Errors grow like a single damped sinusoid's (limitation 1). Reading the physics per launch improves on
the static control only a little.

**Open next step.** Coupled wells,
$U = \tfrac12 (y - m)^\top \mathbf{K}\,(y - m)$ over all channels: normal modes give several periods per channel and
a phase shared across channels, and the model stays linear, so the Kalman filter remains exact (joint state of size
$3K$).

## References

- Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *J. Basic Engineering*, 82(1), 35–45.
- Van Loan, C. F. (1978). Computing integrals involving the matrix exponential. *IEEE Trans. Automatic Control*, 23(3),
  395–404.
- Jones, M. C., & Pewsey, A. (2009). Sinh-arcsinh distributions. *Biometrika*, 96(4), 761–780. (D-057 marginals.)
