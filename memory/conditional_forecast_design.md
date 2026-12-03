# Conditional field forecast p(x_{t+1:t+l} | z_{t-k:t}) — design record

> Started 2026-11-12 on branch `history-forecastor`. Record of the design discussion with the user; status lines are
> updated as each question is confirmed. Settled decisions go to `decisions.md` (D-entry + SOP) before any code.
> Flow matching (D-044) is set aside for this step (user 2026-11-12).

## 0. Why this exists

User (2026-11-12): "build a novel method to estimate z_{t-k:t} -> p(x_{t+1:t+l} | z_{t-k:t}). Main idea is still an ML
module which predicts z_{t+1:t+l} from the history. But the question is how can we get physical distribution and
probability."

What the earlier spread attempts taught (the method must answer each):
- F-37 (learned CRPS generator): width learned on the trajectory it is scored on -> generalization gap, ~1.4x too narrow
  beyond h4.
- F-38 (HSV): start errors grow ~2x by h16 while real errors grow ~8x -> the error is mostly the EMULATOR'S OWN error,
  not amplified start error.
- F-39 (per-eye flow): honest-ish, but one eye at a time (no joint structure across eyes, no field).
- Module 3: x = D z + d + x^perp; x^perp (what no eye sees + decoding loss) has never had a distribution.

## 1. Proposal (assistant, 2026-11-12) — "retrieved error scenarios + physical lift"

Factorization (the field depends on the history only through the future latent states, plus the unseen part):

```
p(x_{1:l} | Z) = ∫ p(x_{1:l} | z_{1:l}) p(z_{1:l} | Z) dz
```

Latent factor — deterministic twin F (best mean, exists) + a LIBRARY of its own out-of-sample error trajectories:
- cross-fitting over training time (e.g. 4 folds of [0, 8000)): twin trained on 3 folds, launched on the 4th;
  store (key h_s = twin's last hidden token, e_s = z_{s+1:s+l} - F(Z_s) [l x C], r_s = field residual trajectory
  x_{s+1:s+l} - D z_{s+1:s+l} - d).
- at forecast time: weights w_s ∝ exp(-|h(Z) - h_s|^2 / τ) (attention over the memory of past mistakes = config (1)
  retrieval collapsed with (2) attention, W8);
  p(z_{1:l} | Z) = Σ_s w_s N(F(Z) + e_s, σ^2 I); members: draw s ~ w, z_m = F(Z) + e_s.
- every member's error is a REALIZED trajectory: coherent across leads and across eyes, includes emulator error
  (F-38), honest because measured off-sample (F-37), situation-dependent through h.

Physical factor — the lift to the field:
- x_m = D z_m + d + r_s (the same retrieval also gives a realized unseen-field trajectory), or the Gaussian
  version x | z ~ N(D z + d, P^perp), P^perp = low-rank (PCA) + diagonal cov of the decoder residual.
- density: mixture of low-rank Gaussians -> exact log p(x_true) (Woodbury), CRPS per cell, event probabilities.

Ruler of "physical": the testbed generator is known (constant / cyclic / Lorenz / OU + obs noise), so an ORACLE
posterior predictive (particle filter on the generator's hidden state given the observed z history) is computable:
compare our p to the true conditional p, not only to the single realized truth.

## 2. Questions (one at a time)

| # | question | status |
|---|---|---|
| Q1 | (superseded by H1/H2 below) Source of the latent spread: (a) retrieved out-of-sample ERROR trajectories added to the twin's forecast (recommended), (b) retrieved ANALOG futures (pure analog: z_t + realized increments), (c) a parametric error model (Gaussian / Q_z rollout). | replaced by user H1/H2 (2026-11-12) |
| Q2 | Retrieval key and weights: twin hidden token vs raw history window; τ, σ fit by held-out log score. | later |
| Q3 | Physical lift: realized unseen-field residual r_s vs Gaussian P^perp. | later |
| Q4 | Ruler: oracle posterior predictive from the generator + realized-truth scores (RMSE by lead, spread/error, CRPS, log score, Brier of events). | later |

## 3. User hypotheses (2026-11-12) — replace Q1

- **H1.** The highly compressing observer suppresses small signals / small errors. The pure 1-D history of an eye is the
  data-driven true latent; the predictor's forecast is the PRIOR.
- **H2.** The compressed uncertainty propagates as Gaussian noise in time: compressed uncertainty -> noise, real time
  step -> flow-matching noise-integration step. With stationary / cyclic / chaotic dynamics in the data, the predictor
  can be trained to give the physical spread (bigger displacement for dynamic eyes). Flow matching re-enters here.

Assistant reading: H1+H2 = the Mori-Zwanzig split of a resolved variable, z_{t+1} = drift(history) + noise(unresolved);
the generative path = the forecast path, i.e. a stochastic interpolant / bridge from z_t to z_{t+1} chained over leads
(prior art: DYffusion, Cachay et al. 2023; stochastic-interpolant forecasting, Chen et al. 2024; stochastic closures,
Chorin & Stinis, Lu-Lin-Chorin). Spread in physics = noise x instability: chaotic spread should come mostly from
the drift AMPLIFYING small noise (F-38: twin's amplification ~2x by h16 vs real error ~8x = the risk). Rollout
instability of lead-1 feedback (5a check) is the second risk.

Proposed first step (T1, measurement, no new model): on held-out data, the twin's one-step residual
e_{t+1} = z_{t+1} - F_1(Z_t) per eye: (i) white in time? (ii) Gaussian? (iii) size ordered by family? (iv) correlated
across eyes? If yes -> H2 holds at one step. Status: approved by the user 2026-11-12, run -> F-41 (below).

### T1 result (2026-11-12) -> F-41, `.tmps/eval_hf/one_step/` (`summary.txt`, `one_step.png`), probe `src/probes/one_step_residual.py`
- Gaussian: yes (excess kurtosis ~0 in every family; chaotic slightly heavy left tail).
- Size: stationary 0.3 % of size << cyclic 2.5 / chaotic 2.7 / noise 2.1. As a share of the true step: chaotic 0.32
  (the drift explains most of a chaotic step), the others ~0.7 (their step is mostly unpredictable).
- White? stationary yes; cyclic and noise lag-1 autocorr -0.30 (MA(1) signature) = WHITE OBSERVATION NOISE on the
  observed state (it enters the target z_{t+1} and, through z_t, the forecast). This noise does NOT propagate:
  stationary error is flat in lead (mse(a)/(a mse(1)) = 1/a exactly).
- Growth: chaotic error amplified ~4.5x beyond a random walk at h16 (the drift does carry "noise x instability");
  cyclic/noise ~0.3-0.5 (mix of non-propagating obs noise and propagating error).
- Joint: participation ratio ~10 effective noises for 38-52 eyes; strong blocks inside cyclic and chaotic = the same
  hidden mode seen by several eyes. The noise must be JOINT across eyes (a per-eye 1-D flow, D-044, cannot hold it).
- |error| lag-1 autocorr +0.10-0.13: mild state-dependent size (supports a history-dependent noise level).
- Reading for H2: two noises, not one -> state-space form: hidden latent with propagating process noise
  (integration step = real time step) + white observation noise on what the eye reports.

## 4. User hypothesis H3 (2026-11-12)

- **H3.** The predictor needs attention, to see anomalies / extreme events in the history. Flow matching runs ON the
  attention model's prediction: the attention model makes a different prediction as a function of the attention
  point or the observing length; apply the flow-matching velocity idea to it.

Assistant check (math): with the Gaussian path y_s = (1-s) eps + s y, the marginal velocity is
v(y_s, s | Z) = (E[y | y_s, Z] - y_s)/(1-s) = Σ_j w_j (y_j - y_s)/(1-s),
w_j ∝ p(j | Z) exp(-|y_s - s y_j|^2 / (2 (1-s)^2)).
With candidate futures y_j = what followed past situations j in the history, this IS softmax attention:
query (y_s, s), keys s*y_j (+ history keys for p(j|Z)), values y_j, temperature (1-s)^2 annealed by flow time.
- "attention point" = the random variable: each attended past situation gives one conditional velocity (one
  scenario); the marginal over attention points is the forecast distribution. CORRECT as stated.
- "observing length" (sight) = the set of candidates, not a random variable: predictions from different sights are
  not equally probable alternatives (a shorter sight is just less informed). Sight decides WHICH extremes can enter
  (an extreme outside the sight has zero weight); its probability is its attention weight.
- Risks: (1) the closed form memorizes (members = past futures, the pure analog option) -> a learned network with
  explicit cross-attention to history windows is needed to generalize; (2) unlike the rejected "memory" ensemble
  (perturbed attention memory, spread collapsed 0.04-0.09) the FM regression target pins the weights, no knob the loss
  can switch off; (3) 8000 steps hold few extremes and few long chaotic analogs -> one-step candidates (H2's real
  time step) are well populated, long leads come from chaining.
Status: proposed to the user.

## 5. User refinement (2026-11-12) — prior-centred flow, multi-step

- **Not necessarily one time step:** a flow may cover a window of several real steps.
- **"Non-supervised" flow:** the noise added in flow matching is Gaussian and the PREDICTION is the high-probability
  point -> the flow's source is a Gaussian centred on the attention predictor's forecast; the flow learns only how the
  real future departs from it (no target is given for the spread).

Assistant formalization: source x0 = F(Z) + Σ_a^{1/2} ε (prior, Σ_a = the predictor's joint error covariance per
lead, ~10 joint directions + diagonal, F-41), target x1 = real window z_{t+1:t+l}; path x_s = (1-s) x0 + s x1;
velocity net v(x_s, s | attention over history) regresses x1 - x0. Where the prior is right, v ≈ 0. Exact density
of the truth by the ODE likelihood.

Checks run (2026-11-12, twin_seed0..4, script `$CLAUDE_JOB_DIR/tmp/lead_gauss.py`, `gap.py`, not kept):
- Is the prediction the high-probability point? Per-eye marginal errors never bimodal (bimodality coeff 0.25-0.38,
  0 % of eyes > 0.555 at any lead) -> yes, the prediction sits at the peak. But NOT Gaussian on chaotic mid leads:
  excess kurtosis h1/h4/h8/h16/h32/h64 chaotic +0.1/+3.0/+4.4/+1.6/0.0/-0.1, noise 0/+0.6/+1.5/+0.5/-0.2/-0.1,
  stationary/cyclic ~0 -> sharp peak + rare large misses (regime flips) = what the flow must add to the Gaussian.
  (Pooled over launches: could also be a Gaussian whose width depends on the history.)
- Generalization gap of the twin, validation RMSE / training RMSE, h1/h4/h8/h16/h32/h64: stationary 1.04-1.10,
  cyclic 1.03/1.09/1.22/1.43/1.59/1.33, chaotic 1.02/1.11/1.49/1.96/1.90/1.45, noise 1.02/1.10/1.31/1.59/1.87/1.67.
  -> a flow trained on in-sample predictor errors would be ~2x too narrow on chaotic h16 (= F-37 again). Needs
  OUT-OF-FOLD predictions (cross-fitting) for the flow's training pairs. Lead 1 is honest (1.02-1.04): short windows
  are less exposed, longer windows more.

## 6. Decisions after §5
- Cross-fitting: **yes** (user 2026-11-12) -> D-045.
- Window: **(a) one 64-lead window, no chaining** (user 2026-11-12, "let's see what it gives"). Build details in D-045.

## 7. Step-1 result (2026-11-12) -> F-42
Cross-fitting works (honest diagonal prior). The flow from a diagonal start: ~15 % too narrow, rough members, and in
probability BELOW a static joint Gaussian of the out-of-fold departures. Next step proposed to the user: start the flow
from the JOINT Gaussian N(F(Z), Σ_joint) (low-rank + diagonal), so the correlations and coherent members come for free
and the flow only learns the state-dependent / non-Gaussian departure (H2: compressed uncertainty = Gaussian noise).

## 8. Step-2 result (2026-11-12) -> F-43
Joint source: coherent members; the joint Gaussian ALONE is honest and the most probable; the flow shrinks it ~15 % and
lowers log p by ~0.1 nats/number on every launch (uniform contraction). The flow carries a per-launch width signal
(rank corr +0.3..+0.5) a fixed Gaussian lacks. Next: user decides (see the step-2 report).

## 9. User clarification H4 (2026-11-12) — what was NOT tested

User: "what I imagined is that from multi prediction came from multi scenario of attention, we apply noising to find
the most likely prediction." -> D-045 (a flow learning the departure from ONE prediction) is NOT this idea.

H4 formalized: one attention model, J attention configurations c_j (attended points / sight) -> J whole 64-lead
predictions y_j = F(Z; c_j); noise them, p_s(y) = Σ_j w_j N(y; y_j, s^2) (s = compressed uncertainty, H2); denoise by
the closed-form velocity v ∝ Σ_j π_j(y,s)(y_j - y), π_j = softmax over scenarios (= attention), annealing s down:
large s -> one mode (weighted mean), small s -> separate modes (regimes); mode probability = weight of its basin.
Open: (1) scenario generator (sight length / attention masks / top-k points); (2) weights w_j (equal / fit to the
latest observed steps / attention scores); (3) can the full-sight twin give diverse, valid scenarios, or must it be
trained with random sight/masks. Proposed first measurement: vary the twin's sight on validation, scenario spread vs error.

### H4 measurement 1 (2026-11-12) -> F-44
Sight-length scenarios of the twin: nested quality ladder (longer = better), spread/error 0.1-0.76, truth outside
all scenarios most of the time, per-launch signal weak (chaotic +0.30). Side finding: full history (> training
length) hurts cyclic/noise vs sight 2048. Next: user decides.

## 10. Attention-mask scenarios (user 2026-11-12 "go with attention-mask scenarios to see") -> D-046
User: a narrow latent spread can be acceptable (compressed signal: one small latent error <-> large raw spread).
Assistant caveat: the decoder is linear, so the latent spread/error ratio carries unchanged to the SEEN part of the
field; extra raw spread lives in the unseen part (x^perp lift). Build: mask twin (random 256-step block masks in
training, last 64 steps always read), window 2048, scenario sets LOO (hide one block) and SINGLE (read one block).

### H4 measurement 2 (2026-11-12) -> F-45
Mask scenarios collapse (spread/error 0.01-0.12): any 256-step block + last 64 steps ~ whole window. Past is redundant
on this stationary testbed; scenario disagreement = epistemic ~0, real error = unpredictable part. Mask training is a
mild regularizer (long-lead RMSE down). Next: user decides.

## 11. New concept H5 (user 2026-11-12) — deterministic twin + Gaussian latent error + flow-matching DECODER

User: "Let history forecast as deterministic twin. But the prediction has error in Gaussian distribution. Then the
decoder is noising flow matching based non-linear operator which find a correction matching prediction z(t)
distribution." (Replaces the H4 mask-spread direction; D-047 mask twin stays recorded.)

Assistant reading: p(x|Z) = ∫ p(x|z) p(z|Z) dz with p(z|Z) = N(ẑ, Σ) (twin + the honest joint Gaussian of the out-of-
fold departures, F-43) and p(x|z) = a conditional flow-matching decoder (module 3) trained on (true z_t, x_t) pairs of
the training range (time-independent, no cross-fitting needed). Physical constraint: the observer is linear
(z = E x + c), so a decoded field must re-encode to its z -> the flow's correction lives in the NULL SPACE of E (project
its velocity); field members then carry the latent spread on the seen part + a learned spread on the unseen part
(H1: what compression removes is regenerated there).
Risk: on the M=10 testbed the linear decoder is already R^2/C 0.99 and the unseen part may be white observation noise
(F-41 work: 30 % SSH / 71 % SST of the one-step change is white) -> nothing non-linear to learn; the M=40 "hole regime"
(linear R^2/C 0.76) has structured unseen modes.
Proposed D1 (measurement, no model): the linear decoder's residual x - Dz (true z), training + validation: (1) white vs
smooth share, correlation length, spectrum; (2) dependence on z (size and regression on z, z^2); (3) rank. Status:
proposed to the user.

### H5 corrected by the user (2026-11-12): "No, the flow matching decoder will find a raw field uncertainty by matching
for whole distribution of z(t)"
NOT p(x | true z) with a null-space correction (the assistant's reading above, withdrawn). The decoder transports the
WHOLE predicted latent distribution N(ẑ_{t+a}, Σ_a) onto the distribution of the raw field that really follows:
  source  x0 = D z, z ~ N(ẑ, Σ) (+ small noise where the eyes see nothing, so x0 is full-dimensional)
  target  x1 = the true raw field x_{t+a}
  flow    v(x_s, s | ẑ, a), trained on OUT-OF-FOLD forecasts (D-045 folds) paired with the true future fields
The raw-field uncertainty is learned against real outcomes (it may correct a latent spread that is wrong in field
space). Members stay coherent across leads (deterministic ODE: one latent member -> one field member per lead).
Fair baseline: linear decoder D on the joint-Gaussian latent members + Gaussian noise for the decoder residual.
Readout: field RMSE by lead, CRPS, spread/error, member energy spectrum vs truth (small scales, H1), probability.
Status: reading proposed to the user for confirmation.

## 12. Worktree cleanup (user 2026-11-12: "remove previous tests, but keep the markdown files"; scope "session tests,
keep folds")
Removed (records above still describe them; recover from this record if needed): `src/models/prior_flow.py`,
`src/train/train_prior_flow.py`, `src/probes/eval_prior_flow.py`, `config/prior_flow.yaml`,
`src/probes/one_step_residual.py`, `src/probes/sight_scenarios.py`, `src/probes/mask_scenarios.py`; the attention-mask
code (`block_mask`, `attn_mask`, `hf.mask`) in `history_forecaster.py` / `train_history_forecaster.py` / config; runs and
evals `.tmps/runs_pf`, `.tmps/eval_pf`, `.tmps/runs_hf/mask_seed*`, `.tmps/eval_hf/{one_step,sight,mask}`.
Kept: every .md record; the cross-fitting option `hf.holdout` (D-045) and the 20 fold runs `.tmps/runs_hf/fold{0..3}_seed{0..4}`
(+ `launch_folds.sh`) = the out-of-fold forecasts H5 trains on; the twin runs.

## 13. H5 built as a NON-LINEAR flow-matching decoder (user 2026-11-12) -> D-048
User: "build non-linear flow matching decoder ... history prediction z(t+1) has normal distribution uncertainty and
decoder is trying to find a random noise x(t)·noise -> D(z(t+1))". Assistant reading (assumptions recorded in D-048):
source = launch field x(t) + Gaussian noise, target = observed x(t+1), condition = a draw of the Gaussian latent
forecast N(ẑ, Σ_1) (Σ_1 out-of-fold); step 1 = lead 1, seed 0, against the linear-Gaussian baseline. Branch
`memory-interpreter` (module 3).

### Step-1 result (2026-11-12) -> F-46
Lead 1, seed 0: flow decoder RMSE 0.0581 / CRPS 0.0314 vs linear-Gaussian 0.0652 / 0.0337 on the same latent members;
the gain is at large scales (k 1-8). It is ~9 % too wide and has a weak per-launch signal (+0.12). cond: sample beats cond: true.
Open: is the gain non-linearity, or only the launch field x(t) the flow reads (linear [z~, x(t)] baseline)? Next: user decides.

## 14. Restart: pure-noise source, z~ only (user 2026-11-13) -> D-049
User restated the chain: attention over z_{0..t} -> z_{t+1}; z Gaussian (strong compression); a decoder that uses a
VELOCITY inside the distribution to give p(x_{t+1}) instead of a linear map. Assistant: p(x_{t+1}) = ∫ p(x|z) N(z; ẑ, Σ) dz;
linear = fixed-Gaussian p(x|z), flow = learned p(x|z) (velocity in x-space, flow time s, conditioned on z̃). Offered
(a) keep the x(t) design and add a linear [z̃, x(t)] baseline, or (b) rebuild from pure noise with z̃ only. User: **(b)**.

## 15. Family-shaped latent distribution p(z) -> non-linear decoder (user 2026-11-13)
User: "From prediction of ẑ, now interpret p(z) ... make a connection with encoder. We have dynamic families ...
Stationary - Gaussian distribution in linear value; Cyclic - skewed distribution (Gaussian of linear behaviour inner
product cyclic range Gaussian); Chaotic - uniform distribution. Then non-linear mapping p(z) to p(x)." (Stops the
over-dispersion fix of F-48.)
Facts: family per live channel = `fam` in module 2's `norm.npz` (observer predictability labels, D-035/D-040); seed 0
live 43 = 7 stationary, 16 cyclic, 17 chaotic, 3 noise. No stored period/phase/amplitude; FFT periods ~300/140/60.
Assistant draft: one marginal per family around ẑ_i, joined by a GAUSSIAN COPULA of the out-of-fold Σ (correlated
scores -> each channel's family-shaped inverse CDF); noise family Gaussian like stationary; decoder = D-050 flow,
retrained on draws of the new p(z).
- Q1 chaotic support -> user: **uniform window ẑ_i ± √3 σ_i** (same variance as the forecast error) at lead 1;
  **a window widening with lead** (toward the climatological range past ~1 Lyapunov time) for longer leads.
- Q2 cyclic SHAPE -> user (correcting the assistant's "mid-cycle ≈ Gaussian" from a Gaussian phase error): "in mid
  cycle not exactly Gaussian ... rather cumulative distribution shape ... if the cyclic signal is going up, the upside
  probability is huge and downside is small ... near the crest the probability goes down like tails". Agreed form, with
  s = direction of travel and u = s (z - ẑ):
      p(u) ∝ Φ(u / σ_b) · exp(-max(0, u - r)² / (2 σ_t²))
  CDF ramp in the direction of travel up to the REACH r (how far the cycle moves within the lead, capped at the distance
  to the crest / trough; near the crest r -> 0 and only the tail is left), then a Gaussian tail. User: "yes, ramp up to
  reach r then tail". σ_b, σ_t, reach scale fitted per channel by ML on out-of-fold departures; joins the copula.
- Q3 launch phase -> user: **sliding cos/sin fit** c + a cos ωτ + b sin ωτ (ω from the channel's FFT period on
  [0, t_tr)) over the last period of the channel's own past, ending at ẑ(t+a). Gives s = sign of the fitted slope at
  t+a, crest/trough = c ± Â, and the cycle's own move over the lead (sets the reach r).
- Plan (one step at a time): step A = build p(z) alone and score it on the TRUE z(t+1) (PIT per family, CRPS vs the
  Gaussian, shape figures); step B = retrain the D-050 flow decoder on draws of p(z) -- only after step A is seen.

## 16. A small network gives the distribution of z(t+1) in the family shapes (user 2026-11-14) -> D-052
After F-49 the assistant proposed a free-form z-space flow; user: "with this we can not make probability of z, it is just
sampling" (a flow's density exists but only jointly and as a number per point; not a readable p(z_i)). Assistant
offered binned / mixture densities; user: "No, let's return to distribution shape that I suggested. Why not build a
small network which gives a distribution of the next prediction of z?" Earlier clarification (user): the shapes need not
be Gaussian for stationary and cyclic, they were "reference and idea; the main goal is to make a probability
distribution". Built: per-launch parameters of the family shapes from a small per-family network, + an all-Gaussian
control with the same inputs (F-50).

## 17. Mathematics of p(ẑ) -> p(x̂) (user 2026-11-16: "build a mathematical development ... is this justified by this
flow-matching style decoder?")
- p(x̂ | H_t) = ∫ p(x | z) p(ẑ = z | H_t) dz under A1 (latent sufficiency, x ⊥ H_t | z; supported by the 0.0509 ceiling).
  Mixture, not change of variables (43 -> 8192 is not invertible).
- Flow matching: the CFM minimiser transports N(0, I) to p_train(x | c) (Lipman 2023, Liu 2022, Albergo 2023; W2 bound by
  the excess loss + ODE error). Ancestral sampling z ~ p(ẑ), ODE -> exact samples of ∫ p_θ(x | z) p(ẑ) dz.
- GAP: `cond: sample` pairs a FORECAST draw with the outcome, so it learns p(x | "a forecast draw was z̃"), a blurred kernel
  carrying the forecast uncertainty, which is then sampled again at inference -> uncertainty counted twice (linear toy:
  ~3 W Σ Wᵀ instead of W Σ Wᵀ). It is the Jensen lower bound E_q log p(x | z) of the mixture likelihood log E_q p(x | z).
- User idea (refined in 3 turns): "we can estimate p(ẑ) and p(z) ... build a non-linear decoder mapping p(z) to p(x) with
  a covariance error matrix, by making KL(p(x) || p(x̂))". Then: no extra variable u needed (the error covariance Σ_x
  gives p(x̂) a density in all 8192 dims); "the linear kernel K is known and invertible" -> K is 43 x 8192, rank 43, cond
  63: invertible on its row space. With z = Kx known, the Laplace split of the mixture likelihood:
      KL(p(x) || p(x̂)) ≈ E[-log p_ẑ(K x)] + E[-log N(x; D(Kx), Σ_x)] + const
  -> the decoder is trained on TRUE pairs only; over time p(x̂) changes only through p(ẑ); the forecast's field score =
  its latent log score + a fixed decoder term.
## 18. Kernel-aware decoder (user: "the decoder will see the learned kernel as input and output raw field x"; chose the
recommended version) -> D-056
Inputs z_i m_i (each latent painted on its own footprint), K⁺S, Kᵀz, coverage; circular U-Net with FiLM by z; output
μ = K⁺S + P_⊥ f (K μ = S exactly) and log σ² (diagonal Σ_x); Gaussian NLL on true (z, x) pairs. Alternative offered:
cross-attention token decoder (one decoder for any mask set).

## 19. A SECOND attention forecaster that outputs p(ẑ) directly (user 2026-11-16)
User: "1. attention based forecast is good. let it be. 2. add another attention based forecastor which predicts the
distribution in latent space p(ẑ). Completely independent from the 1st model. From the idea of the family decoder, this
model sees the signal's family type and kernel (embedded) and makes the distribution prediction. Target distribution:
the same prior (stationary: narrow Gaussian, cyclic: skewed but changing with the cyclic phase, chaotic: middle-flat,
noise: normal)."
Fixed by the user: module 2's deterministic attention forecaster stays as it is; the new model reads NO ẑ from it
(so it predicts the centre as well as the shape); inputs include the observer's family per channel and an embedding of
that channel's kernel (mask / K row).
Evidence the assistant brought to the target question (for the record):
- One outcome per launch -> the "target distribution" is the model's FORM; it is fitted to outcomes by a proper score.
- F-56: IMPOSED shapes (D-054 narrow 0.5 w stationary, one-sided cyclic ramp) had latent log score -37 / -78 vs +63 / +7
  for the learned Gaussian net; F-53: the sliding-fit direction of travel was often the wrong way.
- F-50/F-51: with learned parameters the family shape was within ±1 % of an all-Gaussian net in CRPS.
- Q1 -> user 2026-11-16: **(a), sinh-arcsinh** (confirmed). Assistant's proposal was: the shape form. Assistant recommends ONE flexible family with Gaussian as a special case (sinh-arcsinh:
  location, scale, skew ε, tail weight δ; δ > 1 = flat middle), the family type deciding which of ε / δ are free,
  trained by log score (full support, so the likelihood exists, unlike the uniform window of D-052).
  Per family: stationary / noise ε = 0, δ = 1 (Gaussian, width learned); cyclic ε free (sign from the phase it sees),
  δ = 1; chaotic δ free (flat middle allowed), ε free. Loss = negative log score on the true z(t+a).
- Q2 -> user 2026-11-16: **(a), channel queries** (confirmed). Own time trunk (same token as module 1: all channels +
  increments per step, own weights); per channel a query = family vector + kernel vector (small shared CNN on its
  footprint, masks [k, V, H, W]) + its own last values; queries cross-attend causally to the trunk (steps <= t) and
  self-attend across channels; head -> (μ, log w, ε, log δ) per channel x lead. Rejected: (b) shared summary + labelled
  head (kernel only labels), (c) channel x time tokens (heaviest, far from module 1).
- Q3 -> user 2026-11-16: **(a), fixed Gaussian copula fitted afterwards** (confirmed). Marginals trained alone on log
  score; R = correlation of held-out normal scores Φ⁻¹(F_i(z_i)), shrunk 10 % (D-051/D-053 recipe), so existing
  samplers / kernel decoder take it unchanged. Per-launch copula from the queries = possible next step, not now.
- Q4 -> user 2026-11-16: **(a), all 64 leads in one model** (confirmed); copula R per lead; reported by lead. -> D-057
- Built and run on seed 0 -> F-57 (lr had to drop to 1e-4: module 1's 1e-3 collapses under the log score). Equal to
  module 1 at long leads, behind at short leads; next step for the user.

## 20. POTENTIAL around the tendency (user 2026-11-16, after the F-57 figures)
User: "the dynamic is inside of 5-95 distribution, it is good. But what I expected was median follow truth, and the
distribution is varying by the position. We are here to develop a novel method. I think all families have a stable
median line, or long term range tendency. How about introducing potential? 1. if the y value is moving away from the
tendency, potential energy increases, then the probability in the way of reducing potential energy is increasing.
2. if dy/dt is small, potential energy is going to be unstable, to lose it."
Assistant reading (asked to confirm): each channel = a particle in a well U(y - m(t)) around its slow tendency m(t),
state (y, ẏ): dy = v dt, dv = -U'(y - m) dt - γ v dt + σ dW (Langevin). (1) = restoring force toward m, so the forecast
leans toward m by position; (2) = turning point: ẏ ≈ 0 with high U -> potential turns into motion back toward m.
p(y(t+a)) = the transition density from the current (y, ẏ): median = the particle's own path (follows the truth),
shape changes with position, relaxes to p∞ ∝ exp(-2γU/σ²) -- the family priors as equilibria (stationary steep
overdamped well = narrow Gaussian; cyclic underdamped, curvature ω²; chaotic flat-bottomed well = flat middle; noise
shallow overdamped). Network learns only the physics (m(t), well shape, γ, σ) per channel from family + kernel +
history; quadratic well = closed-form 2-D OU (exact log score). Cautions: chaotic = projection of a Lorenz-like system
(1-D well only effective); F-53 (imposed cyclic skew pointed the wrong way) -- here the skew comes from (y, ẏ).
- Q1 -> user 2026-11-16: **"yes, that's the idea"** (confirmed). Added: "if the forecastor only sees velocity v and
  distance y of one point, it can be misread as a local noise dynamic. Therefore we need a smoothing strategy."
  Constraints (assistant): the state estimate must be CAUSAL (no centred smoother); the right scale differs by family
  (stationary wiggles = noise, chaotic spikes = dynamics -> one window cannot serve all; over-smoothing = the F-57 lag).
- Q2 -> user 2026-11-16: **(a), Kalman filter on the same Langevin model** (confirmed); y_obs = y + noise, r vs σ
  fitted per channel, filtered state covariance feeds the forecast width. Rejected: (b) fixed causal polynomial window,
  (c) learned (y, v). User: "it is not for DA, right?" -> agreed: same equations, but a per-channel CAUSAL state
  estimate from the channel's own past only; nothing external assimilated, nothing upstream corrected, no smoother.
- Q3 -> user 2026-11-16: **(a), m = a slow third Kalman state** (confirmed): state (y, v, m), m a random walk whose
  drift rate is fitted per channel; held in the forecast, its uncertainty grows with lead. The attention network
  (family + kernel + history) supplies each channel's physics per launch: well shape / curvature, damping γ, noise σ, r.
  Rejected: (b) m output directly by the network, (c) fixed long-term mean.
- Q4 -> user 2026-11-16: **(a), quadratic well first** (confirmed): exact linear Kalman, Gaussian forecast whose centre
  and width move with (y, v, m); non-quadratic well (cubic / quartic, particle filter) = step 2 after the figures. User:
  "it can be a good way to integrate DA (Kalman filter) in ML". -> D-058
- Step 1 result -> F-58: median follows the truth at short leads; long leads fail (one frequency per channel).
- Q5 -> superseded by §21 (2026-11-17). First proposal was COUPLED wells U = ½ (y - m)ᵀ 𝐊 (y - m) (normal modes, phase
  shared across channels, still exact Kalman); alternatives: several wells per channel; the non-quadratic well.

## 21. Learned NON-POTENTIAL, NONLINEAR force + ensemble filter (user 2026-11-17)
Trigger (F-58 addendum): the chaotic median is a delayed (≈ lead − 1 steps), shrunk copy of the present. The learned
well is overdamped (ζ ≈ 1.9), so training hedges because a channel's own (y, v) cannot time a chaotic turn.
Assistant's argument for what any fix must have:
- A 2-D state (y, v) per channel cannot be chaotic (Poincaré–Bendixson), whatever the well's shape. So the per-channel
  non-quadratic well (D-058 step 2) cannot remove the lag.
- Linear dynamics, coupled or not, cannot be chaotic. Coupled linear wells should fix the cyclic / noise long leads but
  not the chaotic lag.
- A damped potential (gradient) system, even nonlinear and coupled, only loses energy, so it settles. Chaos needs a
  circulating (non-gradient) force.
- The information exists: module 1 reaches chaotic RMSE 0.373 at lead 8 vs about 0.85 for D-058.
Proposal: keep the well, the tendency and the filtered state, and add a learned force over all channels:
  dv_i = [−k_i (y_i − m_i) − γ_i v_i + f_θ(y, v, m of all channels, context)_i] dt + σ_i dW,
  f_θ initialised at zero (= D-058), propagated with an ensemble Kalman filter (or EKF); the median and band come from
  the members. Risk: f_θ takes over and the model becomes module 1 plus noise. Check: size of the f_θ force vs the well
  force per family.
- User 2026-11-17: **"Let's try to make learned non-potential, nonlinear force first"** (chosen over coupled linear
  wells, which stay the alternative).
- Q1 -> user 2026-11-17: the EXISTING attention reader estimates the nonlinear parameters too (user: "why don't we make
  the existing attention model estimate non-linear parameter too?"), not a separate f_θ network evaluated at every
  step. Formula: **(i), Lorenz-type quadratic** (confirmed): shared coordinates s = Wᵀ x (x = y − m, M ≈ 3–8; channel
  i's loading w_i from the reader), force_i = −k_i x_i − γ_i v_i + Σ_n a_in s_n + Σ_{n≤m} b_inm s_n s_m. The
  coefficients come per channel and launch from the reader, about 5 + 3M + M(M+1)/2 numbers (20 at M = 3).
  Quadratic part constrained to conserve energy (Schlegel & Noack 2015) so friction keeps trajectories bounded;
  sparsity penalty on a, b (SINDy-style). Rejected: (ii) per-channel polynomial well (2-D state, cannot be chaotic),
  (iii) a larger formula (cubic, more coordinates; possible later step if (i) is not enough). The assistant's first
  options (a) joint network, (b) per-channel network + summary, (c) attention at every step were all dropped.
- Q2 -> user 2026-11-17: **(a), linear filter + nonlinear ensemble forecast** (confirmed). The per-channel exact
  Kalman filter over W = 512 is unchanged and gives (ŷ, v̂, m̂) and P at the launch (F-58 addendum: estimation is
  already on time; the lag is in propagation). N ≈ 32 members drawn from N(x̂, P), carried 64 steps forward by the
  exact linear step (Φ, Q) plus the Lorenz-type force; median and band read from the members. The filter treats the
  nonlinear force as part of σ. Cost about today's (~2 h for 4000 steps). Rejected for now: (b) ensemble KF over the
  whole window (consistent; estimated 3–10× the cost, unmeasured; step 2 if (a) works), (c) extended KF (Gaussian,
  linearised, ~20 GB of covariance memory to backpropagate).
- Q3 -> user 2026-11-17: **(a), ensemble CRPS per channel and lead** (confirmed), fair (unbiased) estimator, members
  reparameterised (x̂ + chol(P) ε, kicks σ ε) so gradients reach the reader; plus the sparsity penalty on a, b
  (energy conservation is built into the formula). Watch the held-out PIT for F-37's too-narrow failure. Eval also
  reports the Gaussian log score of the ensemble (mean, variance) and D-058's closed-form CRPS, for comparison.
  Rejected: (b) Gaussian log score on the ensemble mean / variance (discards the non-Gaussian shape), (c) kernel-density
  log score (noisy at 32 members, bandwidth choice).
- Q4 -> user 2026-11-17: **(b), from scratch + control run** (confirmed). New model from scratch, and a control with the
  nonlinear force off (linear D-058 physics, same CRPS loss, same budget), so a chaotic-lag gain can be credited to the
  force and not to the CRPS switch. Two runs in parallel on separate GPUs (~2 h each). The shared-coordinate loadings W
  start small and random; the force coefficients start at zero (all zero = a saddle with no gradient). Rejected:
  (a) warm start from the whole D-058 run (inherits the log-score hedge, ζ ≈ 1.9), (c) warm start of the reader only
  (less clean attribution).
- Q1 amendment (open, raised by the assistant 2026-11-17 while drafting D-059): the energy-conservation constraint
  stated in Q1 (Schlegel & Noack: Σ_n s_n B_n(s, s) = 0) is for FIRST-order systems ṡ = B(s, s). In this
  SECOND-order (particle) model a force on v that depends on s alone does work vᵀ f(s), which no constraint on the
  coefficients can make zero for all v, so Q1's formula is not energy-conserving. Proposed correction: the quadratic part
  becomes a GYROSCOPIC (magnetic, Lorentz-force type) force f = W A(s) Wᵀ v with A(s) = Σ_n s_n A_n, A_n antisymmetric
  M × M: quadratic (s · v), non-potential, and it does no work (uᵀ A u = 0 with u = Wᵀ v), so friction keeps the
  motion bounded exactly. A particle in a potential well with a non-uniform magnetic-type field is non-integrable, so
  chaos remains possible. The linear term a dropped (the per-channel well is the linear part).
- **STOPPED by the user 2026-11-17:** "Let's stop this idea here. I don't want to complicate the problem any longer. If
  we should add non-linear velocity behaviour, I'd choose to add `e^{λ}` term and estimate λ from attention model."
  No D-059 written, no code. Q1–Q4 above stay as the record of the discussion only. Next: the user's e^{λ} term
  (§22, form to be confirmed).

## 22. Position-dependent friction γ e^{λ (y − m)²} (user 2026-11-17)
User: "If we should add non-linear velocity behaviour, I'd choose to add `e^{λ}` term and estimate λ from attention
model." Of three readings offered (velocity factor e^{λ}, position-dependent friction, spread growth e^{λ a}), the user
chose **(2), position-dependent friction**:
  dv = −k (y − m) dt − γ e^{λ (y − m)²} v dt + σ dW,   λ per channel and launch from the reader (6th physics output).
  λ = 0 gives D-058 exactly (zero-initialised head).
Meaning: λ > 0 = little friction near the tendency (the particle keeps its momentum through the middle) and strong
friction far from it (it brakes and turns at the crests); λ < 0 = the opposite.
Assistant note: it is still one channel with a 2-D state (y, v), so it can change the SHAPE of the motion (fast
crossings, slow turns) but cannot time a chaotic turn from other channels (§21).
Consequence: the dynamics are no longer linear, so the exact Kalman filter / propagation no longer applies as is.
- Q1 (open): how the filter and the forecast handle the nonlinear friction.
- Q1 -> user 2026-11-17: **(a), linear filter + nonlinear forecast** (confirmed). The 512-step filter is D-058's
  (plain γ); only the 64-lead propagation uses γ e^{λ (ŷ − m̂)²} at the current predicted state, with the mean and
  variance carried forward EKF-style (Gaussian forecast, Gaussian log score unchanged). Rejected: (b) EKF over the window
  too (several times the cost), (c) small fixed time steps (approximate, unstable at large γ). -> D-059 drafted for
  the user's approval before any code.
- User 2026-11-17: "yes go ahead" -> D-059 coded and run on seed 0 -> F-59: λ learned (cyclic +0.44, near the bound;
  chaotic −0.11), chaotic lag unchanged, small cyclic long-lead gain. Next step for the user.

## 23. Coupled linear wells for the long leads (user 2026-11-17)
User: "reset the config. let's handle non-linear dynamic afterward. Now apply 32 lead solution" -> "coupled linear part
for 32lead solution. But what is the idea?" Config default is D-058 (`friction: linear`; the D-059 switch kept, off).
Target: F-58's long-lead failure (cyclic RMSE 0.64 at lead 32 vs module 1's 0.18; noise at climatology): one 1-D well =
one frequency per channel, and a mode's phase is spread over several channels.
Force on channel i: −k_i x_i − Σ_j C_ij x_j (x = y − m), friction per channel; one joint Kalman filter (state 3K).
- Q1 (open): how C is built. Assistant recommends (a) shared hubs C = U Uᵀ, U [K, M ≈ 4] from the reader per launch
  (symmetric positive -> still a potential, stable, U = 0 = D-058); (b) one fixed learned matrix; (c) full per launch.
- Q1 not answered: the user (2026-12-03) asked for the current direction ("why KF then? the uncertainty is from each
  families"). Assistant's account: D-057 gave the family-shaped uncertainty but a lagging centre; D-058 (KF) came in for
  the centre (user's potential + smoothing idea) and dropped the family shapes (Gaussian for every family).

## 24. Back to D-057 (user 2026-12-03)
User: **"go back to D-057."** The distribution forecaster (sinh-arcsinh, family-shaped uncertainty, channel queries) is
again the working model of module 2. The Kalman line (D-058, D-059, §20–§23) is PARKED: code, runs and records kept,
the coupled-wells Q1 left open. Known D-057 weakness (F-57): the short-lead centre (chaotic lead 8 RMSE 0.715 vs
module 1's 0.373; stationary worse at every lead). First step: the F-58-addendum lag measures on D-057 (is its
short-lead centre the same log-score hedge?).
