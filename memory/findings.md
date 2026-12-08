# findings.md - Research, Discoveries, Constraints

> Living project memory (per LLMAIProjectInstruction.md, Phase B.3 Research).
> Purpose: research notes, discoveries, references, and constraints.
> Reuse existing patterns and components when possible; note them here.

## Constraints observed so far

- environment.yaml present at project root: conda env `oceanai`, Python 3.12.
  - Scientific stack: numpy, scipy, pandas, xarray (>=2025.1, required for zarr v3 I/O), netcdf4, h5netcdf, zarr, dask, dask-image, numba, xesmf.
  - CUDA 12.8.1 toolkit + cudnn; ML stack via pip: torch, torchvision, timm, lightning, einops, hydra-core, omegaconf, tqdm.
  - Testing: pytest.
  - Implication: this is an oceanography / scientific-ML project. Per the spec's opening line,
    "LLMs are probabilistic; scientific logic must be deterministic" - deterministic logic belongs in ./src/ (Layer T).
- **Project goal:** an ML-based emulator for (ocean) signals.
- **Two-layer environment** (see decisions.md D-003):
  - Base `oceanai` (conda): training/inference core — PyTorch + scientific stack + CUDA.
  - Tools venv (separate): visualization, TensorBoard, notebook/localhost kernels. Isolated
    from base. A `requirements-tools.txt` (or equivalent) is expected but not yet created.

## Project concept / emulator architecture (authoritative — venn_idea.txt, 2026-08-24)

Goal: an **ML-based emulator of dynamical (ocean) signals** that compresses spatial
fields into many independent scalar channels and evolves each scalar in time.
(Project name "venn" ≈ the population of channels partitioned across three
dynamical families — see below.)

Pipeline / design:

1. **Encoding — global binary-mask kernels.**
   - Each scalar channel is produced by a **global convolution kernel**: a full-domain
     **binary (0/1) mask**. Because each kernel covers the ENTIRE spatial state, each
     scalar represents a **global spatial pattern**.
   - Many such kernels → many scalar **time series**. Mechanically each scalar is a
     projection: `s_i(t) = <mask_i, field(t)>` (global inner product / full-size conv).

2. **Independent 1D temporal evolution.**
   - Each scalar channel evolves **independently — NO coupling between channels.**
   - Each scalar is treated as its own **1D dynamical system**.
   - Rationale (user): simpler, more interpretable, more stable.

3. **Three dynamical families** for each scalar time series:
   1. stationary
   2. cyclic (periodic)
   3. chaotic

4. **Learned temporal classifier (post-hoc, reversible).**
   - A small model (1D CNN or tiny RNN) reads each scalar time series and assigns its
     family. Learns temporal signatures automatically.
   - Assignment is **post hoc** (after observing the series) and **reversible**: a
     channel can switch families during training as its behavior changes.

5. **Kernel self-organization (the key twist).**
   - Initialize ALL kernels as **random binary masks (0/1)** → scalars start **chaotic**.
   - Then modify kernels so the **population distribution** of temporal behaviors across
     all channels matches a **desired target distribution** over {stationary, cyclic,
     chaotic}. NOT forcing each kernel into a category — shaping the whole population.
   - Result: a **self-organizing loop** — classifier + target distribution guide kernels
     to gradually specialize; categories emerge and can flip during training.

**DEFINING PRINCIPLE (user, 2026-08-25): the full-size kernel makes a *selection*
("vision"/choice) among the spatial data — this is THE key difference from a CNN.**
- A CNN kernel is small, local, weight-shared, and slides to detect *local* features.
- This kernel is full-domain, does NOT slide; its role is to *choose which spatial cells
  feed a scalar* = a **global selection mask**. Selection is inherently binary in spirit.
- Implication: weight parameterization must preserve selection semantics. Free continuous
  weights (plain CNN/linear kernel) are REJECTED — they dissolve the choice into a weighted
  average. Use binary / soft-binary (a learned selection), not an unconstrained encoder.
- Leaning (not final): **soft-binary via `sigmoid(w/T)` with temperature T annealed down**
  (soft selection → hard choice; fits random-init→chaotic→self-organize), or
  **straight-through binary** for hard {0,1} from the start.

Open questions to firm up during Discovery (do not assume):
- **Binary mask learning:** confirm soft-binary-anneal vs. STE (both realize "learned
  selection"). Gumbel-softmax also possible. Free-continuous ruled out (see principle above).
- **Target distribution:** the desired proportions of stationary/cyclic/chaotic channels,
  and how "distribution match" is scored (loss on the classifier's population histogram?).
- **Per-scalar dynamics model:** what actually predicts each 1D scalar forward in time
  (or is the emulator only encode + classify + population-shaping at this stage?).
- **Spatial reconstruction (inverse):** how/whether a full spatial state is rebuilt from
  the scalars (the earlier "search for best state matching the predicted feature").
- Number of kernels K; spatial grid/resolution; input variables; time sampling & length
  (Data-First tensor schema).
- Measurable North Star metric + held-out evaluation protocol.

## Data-First schema (draft — ocean, user 2026-08-25)

- **Input:** 3D ocean state as a 4D tensor `field[time, vardepth, lat, lon]`.
  - `time` — time steps.
  - `vardepth` — channel axis = number of 2D layers = `var × depth` (each variable at
    each depth level is one 2D map).
  - `lat, lon` — spatial grid.
- **Encoding:** `K` global kernels; kernel_i is a full-domain selection mask →
  scalar `s_i(t)`. Per-time state → vector of `K` scalars → `K` scalar time series.
- **Open (to confirm before coding the encoder):**
  - Mask domain: does each kernel select over the FULL volume `(vardepth, lat, lon)`
    (one mask over everything → truly global pattern) or per-layer over `(lat, lon)`?
    Leaning full-volume ("entire size kernel"), but confirm.
  - Normalization of `s_i` (e.g. divide by #selected cells) so scalar magnitude reflects
    the field, not how many cells the mask happens to pick.
  - `K` (latent width / compression ratio) — TBD together.

## Target family distribution — a CURRICULUM (user 2026-08-25)

- Not a fixed target. Training schedule:
  1. **Start 0 / 0 / 100** (stationary / cyclic / chaotic) — matches random-binary init
     (all scalars chaotic at t=0).
  2. Hold until the emulator predicts a **reasonable ocean state**.
  3. **Then** study/refine the target proportion toward the **natural ocean signal mix**.
- Implication: the population-distribution target is a moving target driven by a curriculum;
  the "reasonable ocean state" gate needs a concrete metric (TBD).

## Validation strategy — SYNTHETIC SPATIO-TEMPORAL TESTBED (user 2026-08-25)

- **Lorenz dropped** (had no spatial field → only tested the temporal half). Replaced by a
  **synthetic spatio-temporal correlated dataset** that exercises the FULL pipeline
  (mask-encoder → scalars → 1D dynamics → classifier → self-organization).
- **Testbed:** generate spatio-temporally correlated dynamics with **2 pseudo-variables
  imitating SSH and SST** (sea-surface height & temperature). Both are surface fields →
  `var=2, depth=1 → vardepth=2`, so `field[time, 2, lat, lon]`, same schema as the ocean case.
- **Why it's a good testbed:** it is generated, so we control (and know) the ground truth —
  the true spatial patterns AND the true dynamical family of each. That lets us validate
  BOTH the encoder (do learned masks recover the injected patterns?) and the classifier
  (do assigned families match the injected ones?). SSH↔SST can be built correlated to mimic
  real cross-variable coupling.
- **Proposed generator (recommend, confirm):** modal superposition
  `field_v(t,x,y) = Σ_k a_{v,k}(t) · φ_k(x,y)`, where φ_k are spatial patterns and each
  temporal coefficient a_k(t) is assigned a KNOWN family — stationary / cyclic (sinusoid) /
  chaotic (e.g. logistic/Lorenz-driven/noise-AR). SSH & SST share some modes (coupling) plus
  own modes. Gives ground-truth patterns + families for free.
- Sequencing: **Milestone 0 = synthetic SSH/SST testbed, THEN ocean.**
- **Open params (decide together):** grid size (lat,lon); time length & sampling; number and
  mix of injected modes/families; SSH↔SST coupling strength; K kernels for the test.

### Confirmed Milestone-0 testbed parameters (user, 2026-08-25)

- Grid: **64 × 64** (lat × lon). Time length: **2000** steps. Variables: **2** (SSH, SST).
  → `field[2000, 2, 64, 64]`.
- Ground-truth modes: **10 total = 1 stationary / 3 cyclic / 6 chaotic** (chaos-dominant).
- `K` kernels: proposed **16** (> 10 modes, room to spare) — adjustable.
- Note: because injected truth is 1/3/6, the curriculum's "natural" ENDPOINT target for this
  testbed is known ≈ **1/3/6**; training still STARTS at 0/0/100 (random binary init). This
  gives a concrete success check for the self-organization loop.

## Learning mechanism — temporal-gap minimization (user 2026-08-25)

- Masks init random → all scalars chaotic (0/0/100 start). A **neural network** is introduced;
  training signal = **minimize each mode's gap between time neighbors**
  `L = Σ_i Σ_t d(s_i(t+1), s_i(t))`, with gradients optimizing the **selection kernels**.
- Effect: selects spatial patterns whose scalar varies slowly between steps → pulls modes from
  chaotic toward coherent / slowly-varying. This is the engine that moves off the all-chaotic init.

### CRITICAL caveat — degeneracy / collapse (agent flag, must address)

- Pure gap-minimization has trivial optima:
  1. **Constant collapse:** `s_i=const` (or empty mask `s_i≈0`) → zero gap. Drives modes to
     STATIONARY/zero — opposite of keeping 6 chaotic.
  2. **Mode collapse:** all K kernels converge to the SAME slowest pattern → K duplicates, not
     K distinct modes.
- Required anti-collapse constraints:
  - **Zero-mean + unit-variance** per scalar `s_i` (forbids constant/zero).
  - **Decorrelation / orthogonality** across the K scalars (forces K *distinct* modes).
- **Prior art:** this = **Slow Feature Analysis (SFA)** (minimize temporal derivative s.t. unit
  variance + decorrelation). Project's novelty = binary *selection* masks + learned classifier +
  population target. Reuse SFA's constraint structure. [Phase B.3 research to expand.]
- **Tension:** gap-minimization rewards slowness → unchecked it makes ALL modes stationary
  (~10/0/0), not 1/3/6. The classifier + population-distribution target must GOVERN how many
  kernels are pushed toward smoothness (ties to curriculum D-007).

### Open questions on the loss (to confirm — see decisions D-010)

- NN role = **(a) LOCKED** (user 2026-08-25): masks are the learnable params (differentiable
  selection-encoder = masked linear projection); no predictor. ⇒ pure **linear SFA w/ binary
  masks** → anti-collapse constraints are now MANDATORY.
- Anti-collapse = **whitening `Cov[s]=I`** (A2 CONFIRMED, D-011): unit variance + decorrelation;
  closes both zero/constant collapse and kernel duplication.
- Training = **online pairwise streaming** (A3, D-011); diversity of families expected to EMERGE
  from decorrelation + small slow subspace (not an explicit classifier gate).
- How is `d(...)` measured (L2/L1) and over what horizon (only t,t+1 or a window)?

## EMPIRICAL — first working v0 training runs (2026-08-26, Milestone 0)

Everything below is measured on the synthetic testbed (`field[2000,2,64,64]`, 10 hidden modes
1/3/6, K=16), via `src/probes/evaluate.py`. Runs live in `.tmps/runs/`.

### F-1. The testbed does separate the families (sanity check passed)

Per-mode lag-1 gap variance `var(Δa)/var(a)`: stationary 0.011 | cyclic 0.011–0.021 |
chaotic 0.066–0.201. So chaotic modes are 6–18× "faster" than slow ones — a slowness objective
CAN discriminate here. (Was worth checking: at this sampling rate every mode has ρ₁ > 0.9.)

### F-2. Three ways the slowness+whitening objective collapses (all observed, all fixed)

1. **Soft penalty `‖Cov[s]−I‖_F²` → masks go to zero.** The gap term is quadratic in mask scale
   while the penalty is bounded by K, so shrinking always wins. Measured: `var→2.5e-6`,
   `white→16.0 = ‖0−I‖_F²`.
2. **Detached ZCA whitening → all K channels become ONE channel.** A detached whitening matrix is
   not a constraint: duplicate channels leave near-zero eigenvalues that the eps floor never
   re-inflates, and a zero-amplitude direction contributes nothing to the gap. Measured:
   effective rank **1.00/16**, all 16 channels identical, all correlating 0.86 with the same mode.
3. **Detached per-channel std → masks go to zero again.** Scale-invariance must hold in the
   GRADIENT, not just in value; autograd treats a detached std as a constant. Measured:
   `var` 1e6 → 1e-40 within 150 steps.

**Fix (D-017):** write both terms so they are scale-invariant to autograd —
`L = mean_i var(Δs_i)/var(s_i) + λ·mean_{i≠j} corr_ij²`, i.e. SFA's Rayleigh quotient plus a
differentiable decorrelation penalty. No matrix inverse, no detach. Stable; nothing to game.

### F-3. What the working v0 actually learns (K=16, 5000 steps)

- Masks become **small, well-separated regional sensors** (5–400 cells, mask IoU 0.17) — the
  D-013 picture, and NOT imposed: it is what decorrelation selects.
- Channels **latch onto individual hidden modes**, unsupervised: |corr| = 1.00 (m0), 0.99 (m2),
  0.94 (m6), 0.83 (m3), 0.81 (m1). Mode discovery works.
- A real **slow↔fast spread emerges across channels**: per-channel gap1 spans 0.0057 → 0.178 (31×).

### F-4. ⚠ Non-negative masks cannot decorrelate (structural limit on D-005 + D-011)

Decorrelation saturates: mean off-diag corr² plateaus at **0.244** (mean |corr| ≈ 0.49) and
effective rank at **4.08/16** — 16 channels crowd onto ~4 signals. Raising λ_white 1 → 20 → 100
→ 500 changes NOTHING (0.244 at every value), so it is not a tuning problem.

**Cause (general form).** Channel correlation expands as
`corr(s_i,s_j) ∝ Σ_c Σ_c' m_i(c)·m_j(c')·Cov(x_c,x_c')`. With non-negative masks, `m_i,m_j ≥ 0`;
if the field's cell-to-cell covariance is ALSO non-negative, every term is ≥ 0 and the sum cannot
approach zero for ANY choice of cells. Measured on this field: **100.0% of cell pairs are
positively correlated, mean +0.543, none below −0.2.** A non-negative mask can *avoid* a shared
signal (don't select there) but can never *cancel* one. Concretely, channels 0 and 2 correlate
+1.000 and decorrelating them requires `ch0 − 0.94·ch2` — a subtraction, unreachable with 0/1.

**⚠ CAVEAT (2026-08-26, corrects the first framing): this is largely a GENERATOR ARTIFACT.**
Every spatial pattern in `src/data/synthetic.py` is a strictly positive Gaussian bump
(`_gauss_bump`, `_equatorial_band`), so `field = Σ_k a_k(t)·φ_k(x)` with `φ_k ≥ 0` has
non-negative spatial covariance BY CONSTRUCTION. Real ocean anomaly fields do not: EOFs have
positive and negative lobes and teleconnections give genuinely anti-correlated regions. On a
sign-varying field a non-negative mask CAN decorrelate, by selecting a region anti-correlated with
what another kernel sees. ⇒ the first-listed remedy (revise D-005 to allow signed masks) is not
the right lever; fixing the testbed's spatial patterns is cheaper and more faithful.

Ablation that isolated the effect — `sigmoid` vs `tanh` masks (signed = D-005-rejected, diagnostic
only):

| masks | off-diag corr² | effective rank | balanced recon R² |
|---|---|---|---|
| non-negative `sigmoid` (D-005) | 0.244 (saturated) | 4.08 / 16 | 0.863 |
| signed `tanh` (diagnostic) | **0.070** | **8.57 / 16** | 0.877 |

⇒ **`Cov[s] = I` (D-011) is unreachable with non-negative masks ON A FIELD WHOSE SPATIAL
COVARIANCE IS EVERYWHERE POSITIVE.** On such a field the whitening constraint is a soft diversity
pressure, not something that can be satisfied. The fix is to make the field realistic (sign-varying
spatial patterns), not necessarily to give the masks a sign.

### F-5. ⚠ Minimizing mean slowness actively DESTROYS the chaotic content

Per-mode ensemble R² (regress each hidden mode's amplitude on all K channels), trained vs the
UNTRAINED multiscale masks:

| modes | untrained masks | after slowness training |
|---|---|---|
| m0–m3 (stationary + cyclic) | 1.00 | 1.00 |
| m4, m5, m7, m8, m9 (chaotic) | 0.99–1.00 | **0.01–0.03** |

Random multi-scale masks encode ALL ten modes nearly perfectly; slowness training throws the fast
ones away. Balanced reconstruction R² therefore does not improve either (0.863 trained vs 0.881
untrained). Emergent family population is **0 stationary / 14 cyclic / 2 chaotic** vs the 1/3/6
target.

⇒ The **D-011 "emergent governor" hypothesis does not fire**: decorrelation does not lock later
kernels out of the slow subspace, because a soft penalty lets 16 channels sit on ~4 slow modes at
|corr| ≈ 0.5 more cheaply than moving to fast content. Mean-slowness minimization is
*anti-correlated* with both the 1/3/6 population target and with reconstruction coverage. Getting
the chaotic third of the population requires an explicit mechanism — see decisions D-018.

### F-6. ⚠⚠ THE KERNELS FLED TO THE DEAD CORNERS — visible only in the figures

Found by looking at `figs/masks_on_energy.png`, NOT by any metric (see the standing rule: always
visualize, never judge from scalars).

Plotting the learned masks over the field's per-cell temporal std shows **the kernels sit almost
entirely on the lowest-energy cells — the right and bottom domain edges — while the high-energy
structures where the dynamics actually live are left un-sampled** (only ch4/ch5, and partly
ch1/ch11, land on real energetic patches).

**Cause:** the objective `L_slow = mean_i var(Δs_i)/var(s_i)` is a RATIO, hence indifferent to
signal amplitude. In a dead corner the field is just the far tail of the big slow mode: tiny
amplitude, but almost purely slow → a near-perfect ratio. A high-energy region carries a MIX of
slow and fast content → worse ratio. So the scale-invariance that was required to stop the mask
collapse (F-2/D-017) simultaneously **rewards looking where nothing happens.**

This single mechanism explains the rest of the results at once:
- why 16 channels duplicate ~5 signals (F-4): they all crowd into the same quiet corner reading
  the same slow tail — `figs/features.png` shows ch0/2/3/12 identical, ch6/7/9/10/13/14 identical;
- why the chaotic modes are discarded (F-5): they live in the energetic patches that get avoided;
- why balanced reconstruction R² is WORSE than untrained masks (0.863 vs 0.881).

⇒ **The objective needs an amplitude/coverage term** — slowness alone, made scale-free, points the
kernels away from the dynamics. The existing `lambda_var` hinge does not do this: it only forbids a
literally dead mask and read `hinge = 0.0000` for the entire run. Candidates: weight each channel's
slowness by the field variance it captures; add a reconstruction/coverage term; or require each
mask to hold a minimum share of total field energy.

### F-7. Energy floor + coverage term fix F-5 and F-6 (D-019) — measured

Ablation at 5000 steps, K=16, gradient-matched weights. `e/e_ref` = per-channel energy density
relative to the field's mean per-cell variance (below 1 = reading quieter-than-average cells).

| run | min e/e_ref | offcorr2 | eff rank | mask IoU | balanced R² | chaotic-mode ens R² |
|---|---|---|---|---|---|---|
| baseline (slow + decorr only) | **0.05** | 0.268 | 3.77 | 0.170 | 0.861 | **0.01–0.03** |
| + energy only (λ=1) | 0.93 | 0.301 | 3.43 | 0.208 | 0.864 | — |
| + recon only (λ=1) | 0.21 | **0.972** | 1.07 | 0.315 | 0.881 | — |
| **+ both, gradient-matched (λ_e=0.2, λ_r=0.3)** | **0.82** | **0.259** | **3.89** | **0.111** | **0.880** | **0.79–1.00** |
| + both, λ_slow=10 | 0.86 | 0.347 | 2.95 | 0.193 | 0.879 | — |
| untrained multiscale masks (reference) | — | 0.99 | 1.03 | — | 0.881 | 0.99–1.00 |

Readings:
- The **energy floor alone** cures the dead-corner drift completely (min e/e_ref 0.05 → 0.93) but
  does NOT cure duplication — all kernels simply crowd onto the same energetic region.
- The **coverage term alone at λ=1 anchors the masks at init** (offcorr2 stays 0.97, eff rank 1.07,
  R² identical to untrained) — it is a "don't move" force unless weighted by gradient norm.
- **Together, gradient-matched, both failures are fixed:** kernels sit on signal, all ten hidden
  modes are encoded again, reconstruction stops degrading, and mask overlap drops by a third — with
  the 31× slowness spread intact.
- **`lambda_slow=10` is actively harmful** (eff rank 2.95, spread 2.3×). The slowness term is the
  one that collapses diversity; it belongs in the loss as a weak tiebreak, not a driver.
- **Duplication survives** (eff rank ~4 of 16, and `figs/features.png` still shows ch6/9/10/13/14
  as one signal, ch1/3/8/11 as another). This is the F-4 non-negativity ceiling and no
  energy/coverage term addresses it.

**Methodological note that cost several runs:** weight multi-term losses by matching GRADIENT
norms, not loss values. Here the values and the gradients ranked the terms in OPPOSITE order
(l_recon was the smallest value, 0.003, and the largest gradient, 8.6× l_white's).

### F-8. What the FIELD visualization shows (first look at the testbed itself, 2026-08-27)

Built `src/probes/plots_field.py` (snapshots + hidden-mode answer key + kernel-activation map +
`field.gif` with kernel outlines pulsing at their instantaneous activation). Four things are
visible that no scalar metric had reported:

1. **SSH ≈ SST — the second variable is nearly redundant.** Cell-wise `corr(SSH_c, SST_c)` = 0.86
   on average; domain-mean series correlate **0.981**. The intended decoupling (`sst_lag=3`,
   `sst_blur_sigma=2`, weights 0.8/0.5) is far too weak against timescales of 60-300 steps, so
   `V=2` costs 2x compute for almost no extra information. Cross-variable structure is a stated
   goal of the testbed (D-009) and is effectively absent.
2. **Every spatial pattern is a positive blob or band** (`field_modes.png`) — direct visual
   confirmation of F-4's arithmetic. m0 is a horizontal band spanning all x; m1-m3 are large
   overlapping blobs; m4-m9 are tiny dots (sigma 2-4 cells). Nothing has a negative lobe.
3. **The domain has DEAD BORDERS.** The generator places modes with margins (`uniform(12,H-12)`
   for cyclic, `(6,H-6)` for chaotic), so a border ring of ~25% of the domain has near-zero
   temporal variance. That is exactly the region the kernels fled into in F-6 — the trap was built
   into the testbed. Real ocean domains have no such dead frame.
4. **Chaotic modes are tiny in space AND intermittent in time** — small dots whose standardized
   amplitude sits near zero between rare large excursions. They carry very little of the field's
   spatial energy, which is why energy-weighted R² (0.99) hides their loss while balanced R² (0.88)
   and the per-mode ensemble R² expose it.

**Kernel-activation readout (same run, D-020 defaults):**
- Only **24.8% of the domain is covered by any kernel**; up to 5 kernels stack on one cell.
- **6 of 16 kernels contribute ~nothing unique** (drop-one balanced-R² loss < 1e-4), and the
  largest unique contribution is only **0.005** — because the channels are so redundant that
  removing any one costs almost nothing. This is the effective-rank-3.6 result, seen per kernel.
- Encouraging for D-020: the kernels that DO matter span the whole ladder — ch7 (101 cells),
  ch1 (843), ch0 (1143), ch15 (**8 cells**), ch4 (310), ch14 (11). Scale diversity is buying
  genuinely complementary sensors, not just cosmetic variety.

**Note on a misleading first version of this figure:** ranking kernels by `std(s_i)` just re-plots
the size ladder (a 1143-cell footprint sums 140x more cells than an 8-cell one), and it made the
big kernels look uniformly dominant. Drop-one unique contribution is the scale-fair measure and
reverses much of that ranking.


### F-11. ⚠⚠ THE READOUT COULD NOT SAY "STATIONARY" — every population number was void (2026-08-31, encoder track)

> **Numbering note (merged from `architecture/01b_findings.md`, 2026-09-28):** F-11 and F-12 exist twice in
> this file — the encoder-track entries here and the module-2-track entries further down (see
> `memory/decisions.md` "Numbering collision"). F-13…F-17 are encoder-track only. **Read F-13 before trusting
> any population number in encoder F-11 or F-12:** those were measured under a definition of "stationary"
> the user later corrected.


`evaluate.py`'s heuristic labeller called a series **cyclic** whenever its single largest FFT bin
held more than `peak_thr` (0.10) of the power. A red / memory-dominated spectrum always piles its
power in the LOWEST resolvable bin, so a slow OU process was reported as "a clean oscillation of
period T/2". The proof was sitting in every eval.json we ever wrote: applied to the GENERATOR'S OWN
stationary amplitude series, the labeller returned `cyclic` (`truth[0].label`, accuracy 0.7/1.0).
The label "stationary" was therefore unreachable, and every `population.stationary = 0` we recorded
(D-018, F-5, the 2026-08-29 module-2 entry) measured the probe, not the encoder.

**Fixed** in the new `src/probes/family.py` — one module, imported by everything that needs a family
label, so the two cannot drift again. The decisive statistic is LINE WIDTH, not peak height:
`line_frac` = power within ±2 bins of the peak / total. Truth calibration (seed 0):

| | line_frac | tau_e |
|---|---|---|
| 3 cyclic modes | 0.94 / 0.95 / 0.94 | 12-57 |
| 1 stationary mode | 0.67 | 106 |
| 6 chaotic modes | 0.10-0.46 | 3-7 |

Rule: cyclic if `line_frac > 0.80` AND `k_pk >= 4` (>=4 whole cycles observed, so a red slope at
bin 1-3 cannot qualify); else stationary if `tau_e >= 20`; else chaotic. Both thresholds sit
mid-gap in a >3x margin. **Result: 10/10 against the hidden truth on seeds 0-4** (was 7/10).

**What re-labelling the existing runs revealed — the sign was BACKWARDS.** The K sweep
`.tmps/runs/20260831_0736*`, re-scored:

| K | old population (s/c/ch) | new population |
|---|---|---|
| 4 | 0/4/0 | 3/0/1 |
| 8 | 0/8/0 | 4/2/2 |
| 16 | 0/13/3 | 12/0/4 |
| 32 | 0/30/2 | 22/3/7 |
| 64 | 0/?/? | 36/10/18 |

The encoder was never failing to capture slow content — it produces almost NOTHING BUT slow content
(12 of 16 channels red at K=16, and ZERO clean cyclic ones). That is F-5's mean-slowness pathology,
hidden for five sessions behind a labeller that shouted "cyclic" at every red spectrum. The
stationary mode itself was always well captured: `mode_recovery.m0(stationary).max_abs_corr` = 0.92
(K=4), 0.62 (K=8), 0.93 (K=16), 0.82 (K=32), ensemble R² ~1.00 throughout.

**Lesson (third instance of the same one, after F-6 — the figures caught the dead corners — and F-9 —
`var_ratio` caught the mean-collapse ranking):** a metric that CANNOT emit an outcome
is worse than a missing metric, because it reads as evidence against the model. Validate a readout
against known ground truth BEFORE using it to judge a model. `labeller_truth_accuracy` was in the
eval output the whole time at 0.7 (for five sessions) and nobody — me included — treated it as a
blocker. `src/probes/validate_labeller.py` now makes "validate the readout against ground truth first"
executable.

### F-12. K is NOT the lever on the family population (2026-08-31, encoder track)

Measured across K=4..64 (the re-scored table in F-11; read those populations as slow/cyclic/fast —
see F-13): slow-dominated at EVERY K, cyclic channels essentially absent, and
the proportions barely move. Cause: `L_slow` is ONE objective shared by all K channels, so they
compete for the same globally-slowest content and each extra channel buys a near-duplicate of the
dominant regime rather than a new timescale. Confirms the user's read that "deepening the kernel"
raises slow-mode visibility somewhat but cannot reach every dynamical family.

The fix is to ASSIGN the timescale per channel — D-024's spectral band ladder, exactly the move
D-020 made for mask size. Measured effect at K=16 (5000 steps, seed 0, everything else equal):

| | baseline | + band/line | + L_mem |
|---|---|---|---|
| population (s/c/ch) | 10/1/5 | 6/1/9 | 5/1/10 |
| role obedience | n/a | 0.75 | 0.69 |
| slow rung vs true stationary mode | (unassigned) | corr 0.50 to a CHAOTIC mode, tau_e 36 | **corr 0.92, tau_e 87** (truth 106) |
| worst hidden-mode maxcorr | 0.25 | 0.65 | 0.61 |
| balanced recon R² | 0.9891 | 0.9891 | 0.9891 |

The fast rungs obey almost perfectly (gap1 0.10-0.13 vs the truth's chaotic 0.07-0.20; the
baseline's "chaotic" channels sat at 0.02-0.03, i.e. not actually chaotic), and no hidden mode is
left unseen (baseline abandoned two chaotic modes at |corr| 0.25). `figs/features.png` shows the
bank stratified slow -> cyclic -> fast down the channel index; the baseline's families are
interleaved in no order.

**Still open:** the CYCLIC rungs mostly fail — 1 of 5 reaches a clean line (`line_frac` 0.92, the
rest 0.52-0.60). A non-negative regional mask sums everything under its footprint and the
basin-scale slow content leaks into every region, so a channel cannot cancel its own red
background: F-4's non-negativity limit resurfacing in the time domain. Also the second slow rung
fails, and it is the LARGEST footprint on the size ladder (the D-021 `L_energy`-vs-biggest-rung
conflict) — so not aligning the size and timescale ladders is the cheap next test.


### F-13. STATIONARY MEANS CONSTANT — my F-11/F-12 taxonomy was wrong, and so were its populations (2026-09-01, encoder track)

**User's correction:** *"when we decided 'stationary signal', I referred that some constant signal.
Actually, your injected mode 0 in pseudo SSH-SST field, it is not stationary for me. it should be
more flat."* Also: the baseline population 10/1/5 I reported is not right, and several channels I
labelled stationary are visibly cyclic.

**Both halves check out, and the root cause is in the GENERATOR.** `_ou_series` ends with
`_standardize`, so the "stationary" mode was emitted at UNIT VARIANCE — exactly as much temporal
energy as the sinusoids and the Lorenz modes. Mode 0 was a slow wanderer with tau=200, never a
stationary signal, and no flat mode existed anywhere in the testbed for the encoder to find. My
F-11 labeller then defined stationary as "long memory, no line", which is a definition of slow red
noise, so it happily labelled 10 of 16 baseline channels stationary. Those numbers describe my
taxonomy, not the project's — **the 10/1/5 and 5/1/10 populations in F-12 should be read as
slow/cyclic/fast, not as stationary/cyclic/chaotic.**

**The definitions now in force (user's ruling, D-025):**
  * stationary = CONSTANT. Flat in time; lives in the field's time MEAN. Not "slow".
  * cyclic     = it moves and has memory. A clean oscillation, AND slow red drift (user's call:
                 a drift is not constant, so it cannot be stationary).
  * chaotic    = it moves fast and broadband.

**Generator rev3:** mode 0 is now `amp[t] = stationary_amp`, un-standardized. Verified: mode-0 amp
mean 1.000 / std 0.000e+00, and the field's time-mean map correlates **1.000** with the mode-0
pattern at rms 0.818 against a field std of 1.0 — so the constant is a strong, cleanly identifiable
static component. The labeller (flatness first, via `amp_ratio = std/|mean|` on the RAW series)
scores **10/10 on seeds 0-4** with population 1/3/6.

**Why the encoder could never have found it (the structural part).** A constant lives ENTIRELY in
the channel mean, and every term in the v0 loss uses the CENTERED channel `sc = s_t - mu`: slowness,
whitening, reconstruction and the energy floor are all computed on anomalies. Two terms go further
and actively forbid a flat channel — `l_var = relu(1 - std(s_i))^2` demands unit normalized std, and
`l_energy` demands the selected cells be energetic in TIME. A stationary channel was not merely
unrewarded, it was penalized.

**Measured on the rev3 field (K=16, 5000 steps, seed 0):**

| | baseline (no ladder) `20260901_080438` | ladder + `L_level` `20260901_080506` |
|---|---|---|
| population (s/c/ch) | 0/14/2 | **2/5/9** (target proportion 1.6/4.8/9.6) |
| role obedience | n/a | **1.00** |
| flattest channel `amp_ratio` | 0.778 — "still moving" | **0.023** (and a second at 0.049) |
| flat channels (amp_ratio < 0.05) | 0 | 2 |
| cyclic channels w/ line% >= 70 | (n/a under old labels) | 5 of 5 cyclic rungs |
| balanced recon R^2 | 0.7763 | 0.7765 |

So the baseline provably CANNOT capture a constant mode (nothing gets near flat) while the ladder
with `L_level` produces two genuinely static channels and puts every single channel in its assigned
family. Note the balanced recon R^2 is 0.78 on rev3 for both, down from 0.99 on rev2 — that is the
new field being harder (a large static component that anomaly-based decoding does not help with),
not a regression from the ladder.

**Null result worth not repeating:** de-aligning the size and timescale ladders
(`slow_size_frac=0.08`, run `20260901_080655`) halved the flat rungs' footprint 2590 -> 1318 cells
but did NOT improve their alignment with the constant mode's pattern (|corr| 0.27 either way), and
role obedience fell 1.00 -> 0.94. The flat channels' spatial diffuseness is not caused by the size
ladder. Default is back to 0.0.

**A figure was lying, again (cf. F-6).** `plots.py` standardized every channel before plotting,
i.e. divided out the std — exactly the quantity that makes a stationary channel stationary. A
channel whose fluctuation is 2% of its level was drawn looking as dynamic as a sinusoid, which is
how the ladder run first read as "ch0/ch1 are oscillating". Now scaled by RMS about zero, so a
constant channel draws as the flat line it is, and `amp_ratio` is printed on every lane. **Check what a
plot normalizes by before trusting it.**

**Remaining open:** the flat channels sit on *a* static structure but align with the injected
pattern at only |corr| 0.27 — the mask settles on the negative lobe / a diffuse static average
rather than isolating the band. Whether that matters depends on whether we want the observer to
isolate the pattern or merely to report a stable level.


### F-14. Classify on GLOBAL STRUCTURE; and the observer is not a mode-recovery device (2026-09-01, encoder track)

**User, slowing the work down to fix the frame:** *"for me ch02, 03, 04, 05 and 06 are cyclic. Even
09 and 11 have cyclic characteristics. Ok I am agree with that there are not 100 percent cyclic like
sin cosin signal. But we should classifier with there global strcutre not their small fluctuation
and drifts."* And: *"the stationary mode can live in the ouside of the signal. Hidden mode is just
hidden mode. If we can capture every hidden mode, it a perfect and ideal situdation, But it is
barely possible in complex dynamic system like ocean and atmosphere. So the Observer should decide
where we should see where we should focus on. That becomes learned kernel. if the kernel captures
stationary signal, it could be a single mode in dynamical system. But, it also can be a persist
phenomen or the combination of multi signals which shows barely varying value."*

**Two corrections, both of which invalidated something I had built.**

**(a) Structure, not residue.** My ACF-recurrence test read the RAW series, where fast noise and a
wandering baseline dominate the autocorrelation — so it answered a question about the residue and
called visibly oscillating channels non-cyclic. Replaced by an explicit 4-part decomposition
(D-026): `level` + `trend` (bins 1..3, i.e. fewer than 4 cycles in the record — at that resolution a
drift and a cycle are indistinguishable, so this IS the drift band) + `osc` (the dominant peak's
HALF-POWER band, which adapts: ~1 bin for a tone, wide for a quasi-periodic hump) + broadband
`residual`. Label = flat gate first, then `trend + osc` vs `residual`.

Design note: taking a plain argmax over all four shares, including the level, is wrong. `level^2 >
var` is merely `amp_ratio < 1`, so a channel fluctuating at 50% of its level would score
"stationary" — ch14 of run 20260901_080655 (amp_ratio 0.526, plainly broadband) is the
counter-example. The level GATES with a strict threshold; the dominance vote decides the shape of
what is left moving.

Measured with the new rule (post-hoc, no retraining — a label is a readout):

| | truth accuracy | population |
|---|---|---|
| rev3 truth modes | **10/10** | 1/3/6 |
| rev2 truth modes | 9/10 — and the "miss" is the OU mode 0 now labelled **cyclic** (trend share 0.63), which is D-025 working as ruled, not a bug | — |
| rev3 ladder `20260901_080506` | — | 2/5/9, **role obedience 1.00** |
| rev3 baseline `20260901_080438` | — | 0/11/5 |

On the specific channels: ch2-6 of the ladder run come out **cyclic** (osc share 0.70-0.93), matching
the user. ch9 and ch11 stay **chaotic** but with osc shares 0.41 and 0.32 against residual 0.59 and
0.67 — i.e. real oscillatory character, broadband still dominant. That is the honest reading of
"they have cyclic characteristics but are not 100% cyclic", and it keeps truth accuracy at 10/10;
pushing them to cyclic would require overriding the Lorenz-derived modes they track (m6).

**(b) The family belongs to the OBSERVABLE, not to a hidden mode.** The kernel's job is to decide
where to look. A flat channel may be a single static mode, a persistent phenomenon, or a combination
of varying signals whose sum barely moves — all three are valid stationary observables. So:
`mask_align_with_pattern` is DEMOTED to a diagnostic (I had been treating its low value, |corr| 0.27,
as a failure — wrong frame; I had introduced that metric the same day and had even run an experiment,
the de-aligned-ladder null result in F-13, to "fix" it), the 1/3/6 target is relabelled a DESIGN choice for the bank rather than
a recovery score, and `mode_recovery` is marked diagnostic in the probe output. See D-026 for the full
scoring consequences.

**New diagnostic that answers the user's "or a combination" case directly.** For the flattest
channel, project every hidden mode onto its footprint and compare the net fluctuation against the
independent-addition baseline `sqrt(sum sd_k^2)`:

  < 0.7  destructive interference beyond chance (a cancelling COMBINATION)
  ~ 1.0  incoherent addition (a genuinely quiet footprint / persistent phenomenon)
  > 1.3  the modes reinforce

First measurement, ladder run ch1: 3 hidden modes reach the footprint, index **1.01** -> this
stationary observer is the *persistent-region* case, not the cancellation case. Note the earlier
version of this metric normalized by the plain SUM of the parts and read 0.634, which looks like
partial cancellation but is almost exactly what chance predicts for 3 parts (0.577) -- the wrong
baseline would have invented a finding.

### F-15. The fast rungs were ambiguous because no loss term opposed it (encoder track; D-027 work, from 2026-09-10)

Run `20260901_080506`: 7 of 16 channels had structure share in 0.35–0.65, all fast rungs (0.33–0.44).
`line_cap` (±2-bin line fraction ≤ 0.75) was silent on all nine fast rungs (0.15–0.45). The hidden
chaotic modes score 0.17–0.35 and two fast channels (ch7, ch10) reached 0.16, so broadband channels
were achievable. **The objective and the readout must measure the same QUANTITY, not only agree on a
threshold** — the F-13 lesson in a harder form.

Stationary side, same run: a random mask of the same 2590-cell footprint gives amp_ratio ≈ 66, the
learned one 0.023–0.049. Flatness is a real achievement, not free averaging (my hypothesis, refuted).
It is hard because the static component is spatially zero-mean (time-mean map rms 0.795, global mean
0.0000), so a non-negative mask must align with one signed lobe. It is also fragile across seeds:
baseline flat channels per seed 2/0/1/0/1 — `flat_target 0.95` sits exactly on the 0.05 cut.

### F-16. A good ambiguity count hid a collapse of the cyclic timescales (encoder track; D-027 work)

`L_struct` on all rungs scored 3.0 ambiguous channels (baseline 6.8), but the kernel/signal figures
showed every cyclic rung on the same cycle: dominant periods 61/61/61/61/61 on seed 0 vs the
baseline's 286/143/61/61/61. `trend+osc` credits any clean peak, and period 60 is the cleanest line.
The `slowness_spread` drop (88 → 16) flagged earlier was this collapse. Fast-only (D-027) cuts
ambiguity to 1.2 but still averages only 1.4 distinct periods (baseline 2.4); seed 0 still collapses.
Cause open (at the time — resolved by F-17). **A metric about one failure mode says nothing about the
others — look at the figure.**

### F-17. The cyclic collapse was my own averaging bug, decided in the first ~20 steps (2026-09-27, encoder track)

Fast-only averaged `L_line` over the 5 cyclic rungs instead of 14, a 2.8× stronger "be a clean line"
per cyclic rung. All cyclic rungs start on the period-60 cycle (the cleanest line), and the stronger
hinge beat `L_band` before step 20; once on a clean line a rung never left (in-band 0.22 for 4,980
steps). Fixed by keeping the average over all dynamic rungs: distinct cyclic periods 1.4 → 2.6. Lesson:
**restricting a term to fewer rungs silently changes its per-rung strength when it averages; select
rungs, keep the denominator.** And the early steps decide: a hinge that is active for 5,000 steps
without moving the rung means a lock-in, not a weak weight.

## Research (PENDING - Phase B.3)

- Research has not started. It should follow Blueprint Discovery once the North Star,
  Integrations, and Source of Truth are known (see ./memory/task_plan.md).
- When done: search relevant repositories, documentation, and prior art; reuse existing
  patterns; record findings and references here.

## Module 2 (latent predictor) findings — F-9, F-10, F-10b, F-11/F-12 (module-2 track), F-18

> **Merged 2026-09-28 from `architecture/03b_module2_findings.md`** (latent-predictor worktree; a
> branch record written because `memory/` was gitignored and absent from the branch — "on merge,
> reconcile with `memory/findings.md` rather than replacing it"). This file's entries are the base;
> every additional fact of 03b is folded in. `architecture/` is retired; this file is the only home.
> Decisions: `memory/decisions.md` D-022, D-023, D-024 (module-2), D-028. SOP: SOP 03 (`decisions.md`).
>
> F-9 … F-12: measured on the Aug 27 module-1 run (K=16, generator rev2), train `[0,1400)`,
> val `[1432,2000)`, 472 free-running launches, warmup 32, scored to lead 64.
> F-18: re-measured on the CURRENT encoder (`flat98fix_seed0`, 2026-09-27) — its numbers supersede
> F-9 … F-12's; their lessons all re-confirm.

### F-9. ⚠⚠ Long-lead MSE skill RANKS THE FORECASTERS BACKWARDS — mean-collapse wins on MSE (2026-08-29)

First build of module 2 (D-022). Same frozen encoder (`.tmps/runs/20260827_151413`, generator
rev2), train `[0,1400)` / val `[1432,2000)`, 472 free-running launches, warmup 32, scored to lead 64.

| predictor | params (all 16 ch) | params/ch | skill h1 | skill h4 | skill h64 | var ratio @h64 | mean accH |
|---|---|---|---|---|---|---|---|
| GRU, learned hidden state | 14 864 | 929 | +0.420 | +0.564 | +0.246 | **0.89** | 42.3 |
| MLP, 16-step delay window | 4 624 | 289 | +0.398 | +0.561 | +0.393 | 0.65 | 42.2 |
| learned linear AR(16) | 272 | 17 | +0.356 | +0.485 | **+0.425** | **0.18** | 38.7 |
| GRU, 1-step loss only | 14 864 | 929 | +0.475 | +0.593 | **−33.07** | **16.12** | 39.5 |
| closed-form AR(8) | — | — | ~~+0.556~~ **+0.438** | — | ~~+0.300~~ **+0.295** | — | — |

> ⚠ **SUPERSEDED IN PART BY F-10.** The AR row above was computed with a leaking baseline
> (it read the target as its own lag-1 input). Corrected values are shown struck-through
> → fixed. Point 3 below is FALSE as written; see F-10.
> (03b's copy of F-9 instead removed the AR row and points 3–4 altogether: "An earlier version of F-9
> also claimed 'closed-form AR(8) beats every trained model at 1 step (+0.556)'. That claim is FALSE —
> see F-10. The AR numbers have been removed from this table for that reason; the corrected values
> live in F-10." Kept here struck-through for the record. 03b states the teacher-forced gain in
> point 2 as "~+0.05".)

1. **The ranking inverts.** The linear model has the BEST h64 MSE skill and is the WORST
   forecaster: its rollout amplitude decays to ~1e-5 of truth by lead 64 (`pred_rollout_stats.png`,
   right panel, log axis). It "wins" by becoming the climatological mean and would hand module 3 a
   flat field. The GRU has the WORST h64 MSE skill and the only honest amplitude (0.89).
   → **Rank by `var_ratio` first, then by skill.** Recorded in D-022 and SOP 03.
   → This is the same lesson as F-6 (kernels fleeing to dead corners) in a new place: a
   scale-free/ratio metric is indifferent to amplitude, and something must pin the amplitude down.
2. **The rollout curriculum is load-bearing.** Teacher-forced-only training buys +0.055 at h1 and
   makes the rollout DIVERGE (skill −33, amplitude 16x). Collapse and divergence sit either side of
   the curriculum. Never train this module on 1-step loss alone.
3. **Closed-form AR(8) beats every trained model at 1 step** (+0.556 vs +0.420). Not a bug: the
   trained models trade 1-step accuracy for rollout stability (the H=1 GRU recovers to +0.475), and
   these channels are largely LINEAR-predictable at 1 step *because module 1 optimizes slowness*.
   The encoder's own objective is what makes the linear baseline strong — worth revisiting if the
   encoder is ever trained jointly with the predictor.
4. **The hidden state earns its keep exactly where the dynamics are nonlinear.** On the two
   chaotic-labelled channels: GRU skill h1 +0.875 / +0.909 vs closed-form AR +0.135 / +0.160 (5x).
   On the smooth cyclic channels AR wins. The aggregate hides this because 14 of 16 channels carry
   the "cyclic" label.
5. **No persistence mimicry anywhere** (`pred_scatter.png`: no channel is a flat band at dz≈0), but
   the cyclic channels show clear increment UNDER-DISPERSION — the MSE-optimal shrinkage. Several
   channels (3, 5, 11, 14) also show a small constant negative drift in the predicted increment.

**Caveat:** every per-family number above uses the module-1 heuristic labeller, whose population is
0/14/2 against the 1/3/6 target. A real classifier now blocks the interpretation of module 2 as
well as module 1. *(Obsolete on the current encoder — see F-18.)*

### F-10. ⚠⚠ The AR baseline was LEAKING the target — every "AR wins" claim in F-9 is void (2026-08-31)

`ar_rollout` in `src/models/predictor.py` built each launch's history as `z[t-p+1 : t+1]`, which
**includes `z[t]` — the very value being predicted** — as its lag-1 input. With `a_0 ≈ 1` on the
smooth channels the baseline scored near-perfectly by copying the answer.

Fixed to `z[t-p : t]`. What it changes:

| quantity | leaked (reported in F-9) | corrected |
|---|---|---|
| AR(8) mean skill h1 | **+0.556** | **+0.438** |
| AR(8) mean skill h64 | +0.300 | +0.295 |
| `corr(AR skill, GRU skill)` over 16 ch | **−0.972** | **+0.964** |
| oracle `mean max(AR, GRU)` at h1 | +0.731 | +0.459 |

**Both conclusions built on it are now dead:**

1. F-9 point 3, "closed-form AR(8) beats every trained model at 1 step", is **false**. Corrected:
   AR +0.438 / GRU +0.420 / MLP +0.398 — a 0.04 spread, i.e. effectively tied. The elaborate
   explanation offered for the gap (rollout curriculum trading away 1-step accuracy; the encoder's
   slowness objective handing over near-linear channels) was explaining an artifact. The curriculum
   trade-off is still real and separately measured (the H=1 ablation), but it is not worth 0.14.
2. The **complementarity** claim — that AR and the nets win on disjoint channels and a hybrid would
   capture both — inverts completely. At r = **+0.964** they win and lose on the SAME channels:
   per-channel difficulty dominates, architecture barely matters. Per-channel oracle selection buys
   only +0.021 over AR alone. The h1 leaderboard is now essentially "how predictable is this
   channel", not "which model". **This holds at h1 only and does NOT extend to rollout**, where the
   same correlation falls to +0.57 and the linear model collapses on every channel (F-12, module-2).

**How it was caught:** by an assertion, not by inspection. `arch=ar_mlp` is initialized from the
closed-form AR solution with a zero-initialized residual branch, so it MUST reproduce the baseline's
score at step 0. The trainer now checks exactly that and refuses to run on mismatch. It fired on the
first attempt (+0.438 vs +0.556) and the investigation found the baseline wrong, not the anchor.
The leak had survived ~10 training runs and four figure reviews because a too-good baseline looks
like a strong baseline, and nothing else cross-checked it.

**Standing lesson:** a baseline needs a correctness test as much as the model does. Where two code
paths must agree by construction, assert it in code — visual inspection will not catch an index
that is off by one in the favourable direction.

#### F-10b. The AR-anchored residual predictor was built and tested — it buys ~nothing

Built `arch=ar_mlp` (`ARResidualPredictor`): `s_hat(t+1) = AR(8)·w(t) + g_theta(w(t))`, anchor
initialized at the closed-form solution, residual branch zero-initialized, anchor frozen by default
(`ar_anchor: frozen` — for a 1-step loss, regressing the AR residual and jointly fitting the sum are
the same optimization; they differ only under the rollout loss, where the AR term at lead *h*
consumes values the net helped produce, so the residual target cannot be precomputed).

All on the same frozen encoder / split, corrected AR baseline:

| model | trained on | h1 | h4 | h64 | var @h64 |
|---|---|---|---|---|---|
| closed-form AR(8) | 1-step least squares | **+0.438** | — | +0.295 | — |
| ar_mlp | 1-step residual only (H=1) | **+0.443** | +0.544 | −8.89 | 17.7 |
| ar_mlp | rollout curriculum (H→16) | +0.431 | +0.542 | +0.185 | 0.79 |
| GRU | rollout curriculum | +0.420 | **+0.564** | +0.246 | **0.89** |
| MLP (current default) | rollout curriculum | +0.398 | +0.561 | **+0.393** | 0.65 |

- A nonlinear net regressing the AR residual **directly** (H=1) gains **+0.005** at h1 — about 1%
  relative — and diverges at rollout (var ratio 17.7). The nonlinearity has almost nothing to add
  on top of a linear AR on these channels.
- Under the rollout curriculum the hybrid ends up slightly BELOW its own anchor at h1
  (+0.431 vs +0.438), which is expected and not a bug: the anchor is 1-step-optimal by
  construction, and the training objective is 16-step rollout error, so any movement trades h1 away.
- **Conclusion (h1 only — SUPERSEDED at rollout by F-12 / amended D-024; the "encoder's objective"
  lever is withdrawn by the 2026-09-10 user directive): architecture is not the lever.** Every model
  tested spans 0.398–0.443 at h1, and
  they succeed and fail on the SAME channels (r = +0.96, F-10). What varies is per-channel
  predictability, which is set by MODULE 1 — the encoder decides what the channels contain. Further
  predictor-architecture search on this testbed is not worth the compute; the open levers are the
  encoder's objective and the classifier.
- Kept anyway: `ar_mlp` gives a *guaranteed floor* (it cannot start below the closed-form baseline,
  and the trainer asserts it), which is worth having as the default reference model even though the
  learned part adds little here.

### F-11. Family-specialized predictor experts buy nothing — they are NESTED in the general form (2026-08-31, module-2 track)

User proposal (2026-08-31): since the testbed has three dynamical families, give the predictor three
modules, one per family. Tested cheaply BEFORE building any gating, by training each specialized
form on every channel and taking the per-channel best on validation (an oracle upper bound — a real
gate could only do worse).

Forms built (`src/models/predictor.py`), each designed so its family's observed rollout failure is
impossible by construction:

- `ou`  — stationary expert: AR(1) with `phi = tanh(.)`, so `|phi| < 1`; cannot diverge, reverts to
  its own learned mean. 2 params/channel.
- `osc` — cyclic expert: AR(2) in POLAR form, `r = sigmoid(.)`, poles at radius `r < 1` and angle
  `th`; holds frequency, cannot blow up. 3 params/channel. (Free AR(2) coefficients would allow
  poles outside the unit circle; the polar parameterization is what buys the guarantee.)
- `mlp` / `gru` — the existing general nonlinear forms.

**Result: the specialized experts win ZERO of 16 channels at h1.**

| form | params/ch | mean skill h1 | mean skill h64 | var ratio @h64 | channels won |
|---|---|---|---|---|---|
| `ou` | 2 | **−0.007** | +0.301 | **0.19** | 0 |
| `osc` | 3 | **−0.065** | +0.245 | **0.00** | 0 |
| `mlp` | 289 | +0.398 | +0.393 | 0.65 | 7 |
| `gru` | 929 | **+0.420** | +0.246 | 0.89 | 9 |
| per-channel ORACLE | — | +0.430 | (+0.512, see below) | — | — |

- Specialization is worth **at most +0.009** at h1 (oracle +0.430 vs best single +0.420) — noise.
- `ou` scores exactly 0.000 on most channels, i.e. it converges to `phi → 1` and *is* persistence.
- The apparent h64 win for the specialized forms (oracle +0.512 vs mlp +0.393) is the **F-9 trap
  again**: `osc` has var ratio **0.00** and `ou` **0.19** — both have collapsed to the climatological
  mean, which is how they score well on long-lead MSE. The comparison figure now carries a third
  panel with the amplitude on a log axis precisely so this cannot be misread; `osc` sits on the
  1e-4 floor across nearly every channel while its h64 bars are among the tallest. (03b: this is
  the F-9 trap **for the third time** — see "the mean-collapse trap" below; the third panel lives in
  `compare_predictors.py`.)

**Why it fails, and why this is structural rather than a tuning problem:** AR(1) and polar AR(2) are
both LINEAR functions of the delay window, so they are strict SPECIAL CASES of the delay-window MLP,
which already contains them. Specialization can therefore only act as regularization — and with
~1400 training steps per channel against ~289 parameters there is no data shortage to regularize.
The general forms subsume the experts; there is nothing left for a gate to route.

**Consequence:** do NOT build the soft mixture-of-experts / learned gate. The premise it rests on is
measured false. *(The rest of this paragraph — "architecture is not a lever", "remaining lever is
MODULE 1" — was later corrected: at rollout architecture matters (F-12, module-2), and the encoder is
out of scope (user directive 2026-09-10). The no-gate conclusion stands.)*
Together with F-10b (all architectures within 0.045 at h1, r = +0.96 across
channels) the conclusion is now firm: **predictor architecture is not a lever on this testbed.**
The remaining levers are MODULE 1 (the encoder decides how predictable the channels are — it is
optimized for slowness, which is why everything is near-linear) and the classifier.

**Side benefit kept:** "which form wins each channel" is a dynamics-based grouping obtained for
free. It gives `chaotic(2) -> gru 2` and `cyclic(14) -> mlp 7, gru 7` — i.e. it does NOT reproduce a
3-family structure either, which is independent evidence that the 16 channels are not cleanly
partitioned into the generator's three families (consistent with D-013: masks are regional sensors,
so channels are MIXTURES of modes, not pure family members).

### Cross-cutting (module-2 track): the mean-collapse trap fired THREE times

F-9 (linear ablation), F-11 (`ou`), F-11 (`osc`). Each time, long-lead MSE ranked a collapsed model
first. **Any new model comparison in this project must ship the amplitude panel from the start**,
not add it after being fooled. `var_ratio` is not a diagnostic afterthought; it is the primary
ranking key at long lead. *(Count as of 2026-08-31; F-18 records it firing twice more on the current
encoder — linear AR(16) and closed-form AR(8) — five times in all.)*

### Cross-cutting caveat (module-2 track): the family labels are unreliable

Every per-family aggregate in F-9 … F-12 (module-2) uses the module-1 heuristic labeller, whose
population is **0 stationary / 14 cyclic / 2 chaotic** against the 1/3/6 target. A real classifier
now blocks the interpretation of module 2 as well as module 1. *(Obsolete on the current encoder:
F-18 measures 2 / 5 / 9 — "the recurring caveat 'the labeller is broken (0/14/2)' is obsolete".)*

### F-12. Architecture DOES matter at rollout; delay-window length trades accuracy for amplitude (2026-09-10, module-2 track)

**Amends D-024 (module-2) and qualifies F-10b/F-11.** Two results from 2026-09-10. The "architecture
is not a lever" conclusion was computed at **h1 only**. It does not survive iteration; both results
below are about the free-running regime, which is the one module 3 actually consumes.

**(a) The equivalence between forms is an h1 artifact.**

| correlation across the 16 channels | h1 | h64 |
|---|---|---|
| mlp vs linear AR(16) | +0.972 | **+0.572** |
| gru vs linear AR(16) | +0.960 | **+0.454** |

Channels with honest amplitude (var ratio 0.5–1.5) at h64: mlp **9/16** (mean h64 skill on them
+0.338), gru **8/16** (+0.273), linear AR(16) **0/16** (—). The linear model cannot carry a single channel through 64 free-running
steps with realistic variance — its headline h64 skill (+0.425) is entirely mean-collapse.
⇒ **Nonlinearity is required for the free run**, the regime module 3 consumes. Interchangeable one
step ahead, emphatically not interchangeable under iteration.

**(b) Delay-window length is a live knob** (prompted by "what if the cycle is longer than the
window?" — generator periods are 60/140/300, so a 16-step window sees 27% / 11% / **5.3%** of a
cycle). Swept with `warmup=144` fixed so all three share identical launches:

| window | params/ch | h1 | h64 | amplitude @h64 | acc horizon |
|---|---|---|---|---|---|
| 16 | 1 057 | **+0.413** | +0.325 | 0.47 | 38.9 |
| 64 | 4 129 | +0.367 | **+0.344** | 0.66 | **45.3** |
| 128 | 8 321 | +0.289 | +0.320 | **0.85** | 39.9 |

Monotone trade: longer window buys rollout amplitude (0.47 → 0.85), costs 1-step accuracy
(+0.413 → +0.289). It does NOT fix the accuracy horizon (~40 steps, below the shortest period of
60), so memory length is not the whole story. Operating point is OPEN — it depends on what module 3
needs (amplitude fidelity or short-lead accuracy) and is not answerable from module 2 alone.

**Mechanism (theory, consistent with the figures, not separately verified):** a window need not span
a cycle — AR(2) represents a 300-step oscillation exactly (poles at radius ≈1, angle 2π/300). But
over 5% of a cycle a sinusoid is nearly a straight line, so the frequency lives in a tiny curvature
competing with `obs_noise=0.05` and the other modes mixed into the channel. Frequency error Δθ then
gives phase drift growing as h·Δθ — which is what the cyclic rollouts show (right amplitude,
sliding phase).

**Process note:** this correction came from the user asking two questions I had not tested — "what
if the cycle is bigger than the window?" and "don't we need a neural net to match the free run?".
Both were right. My sweep of six architectures had held `window=16` fixed throughout, so a whole
dimension went unmeasured while I recorded a confident closure over it.

**SCOPE (user directive, 2026-09-10): the encoder is NOT to be modified.** An encoder-side proposal
(adding the never-implemented D-004/D-007 family-distribution term, since `L_slow` applies uniform
pressure toward slowness on every channel and cannot create family diversity) was raised and then
withdrawn by the user. It stands as an explanation of why the channels are near-linear; it is not a
work item. Earlier notes listing "module 1's objective" as a next lever are superseded.

### F-18. Module 2 re-measured on the CURRENT encoder: GRU dominates; forecast more realistic, NOT more accurate (2026-09-27)

F-9 … F-12 were measured on the Aug 27 encoder (`20260827_151413`). Module 1 has since been reshaped
(timescale ladder, spectral losses, family roles, F-17 `L_line` averaging fix, `flat_target 0.98`;
commits `5e5c129` … `1812638`). Predictor code unchanged, re-run on `flat98fix_seed0` (copied into the
latent-predictor worktree's `.tmps/runs/fix98_s0*`; nothing written into the stationary-observer
session's run dir). Same predictor config as before: train `[0,1400)`, val `[1432,2000)`, 472
launches, warmup 32, horizon_max 16.

Labeller population on the new encoder: **2 stationary / 5 cyclic / 9 chaotic** (old: 0/14/2). The
family structure the module-2 docs kept caveating as "unreliable" is now there.

| predictor | h1 | h4 | h64 | amplitude @h64 | honest ch. | acc horizon |
|---|---|---|---|---|---|---|
| **GRU** | **+0.713** | **+0.746** | +0.264 | **0.80** | **15/16** | **40.0** |
| MLP (default at the time; D-023) | +0.667 | +0.692 | +0.241 | 0.57 | 9/16 | 35.3 |
| linear AR(16) | +0.588 | +0.560 | +0.443 | 0.14 | 2/16 | 32.4 |
| closed-form AR(8) | +0.684 | — | +0.386 | 0.14 | 3/16 | — |

- **GRU wins on every axis**; first trained model to beat closed-form AR at h1 since the F-10 fix.
  On the old encoder the GRU only *tied* the MLP at h1/h4 and the MLP led at h64. The MLP does not
  beat AR(8) at h1 (+0.667 vs +0.684); the GRU does (+0.713).
  **D-023's basis (a GRU/MLP tie) no longer holds** — surfaced to the user, default NOT changed.
  *(Later the same day the user decided: D-028 makes `gru` the default.)*
- **Collapse trap fired twice more** (linear AR(16) and closed-form AR(8), amplitude 0.14 each,
  posting the best h64 skills). I nearly reported "AR beats the NNs at h64" before checking AR's
  amplitude, which the trainer does not print. F-12a re-confirmed more strongly.
- Per family (GRU): cyclic horizon **62.6**, amplitude 0.89 (ch4/ch5 hold the oscillation at the
  right amplitude and period for ~4 cycles across the whole 536-step window, drifting only slowly in
  phase; ch2 and ch3 hold amplitude but run at the wrong period); chaotic h1 **+0.883**, horizon
  26.8, the free run stays on the attractor (same amplitude and texture) while decorrelating —
  correct chaotic behaviour; GRU wins all 9 chaotic channels at h1. Stationary h1 ≈ 0 (+0.050) is
  expected, not a failure: near-flat channels (`amp_ratio` 0.040 / 0.023 vs ~1.0 for the rest) whose
  small residual is magnified ~25–40× to unit variance by per-channel standardization — they *look*
  like they wander, but there is nothing predictable in it.
- Specialization oracle over 3 forms: +0.717 vs the GRU's +0.713 (+0.004). F-11 re-confirmed.
- Obsolete now: the "labeller is broken (0/14/2)" caveat throughout F-9 … F-12.
- NOT re-run on the new encoder: window sweep (F-12b), `ar_mlp`, `ou`/`osc`. The window trade-off in
  particular may have moved, since cyclic horizons now reach ~60 steps.
- **Consequences for earlier module-2 entries:** F-9 … F-12 describe the OLD encoder's channels.
  Their *lessons* (rank by amplitude before MSE; curriculum is load-bearing; nonlinearity needed at
  rollout; specialization is nested) all re-confirm here. Their *numbers* are superseded by this table.

**⚠ CORRECTION (same day, 2026-09-27) — "the channels are far more predictable" was WRONG.** The claim
compared skill-vs-persistence ACROSS encoders (h1 ~+0.40 old → ~+0.70 new). Skill's denominator is
each run's own persistence error, and on the new, faster channels persistence is a much weaker
opponent: 1-step persistence RMSE **0.154 old vs 0.269 new** (lag-1 autocorrelation 0.985 vs
0.964), same channel-std units. Skill rose because the yardstick got easier, not because the
forecast improved. **Skill vs persistence is not comparable across encoders.** Comparable metrics
(`src/probes/compare_over_lead.py`, figure `.tmps/forecast_old_vs_new.png`):

| | RMSE h1 | RMSE h16 | RMSE h64 | amplitude h64 (median) | honest ch. h64 | acc horizon (median) |
|---|---|---|---|---|---|---|
| old encoder + MLP (prev default) | 0.097 | 0.531 | 0.930 | 0.58 | 56% | 37 |
| old encoder + GRU | 0.094 | 0.570 | 1.068 | 0.67 | 50% | 46 |
| **new encoder + GRU (default)** | **0.091** | 0.570 | 1.029 | **0.77** | **94%** | 36 |

- **Accuracy — unchanged.** Absolute error and correlation-with-truth curves overlap across all
  three configurations over the whole 64-step lead; usefulness (correlation ≥ 0.5) ends at ~40 steps
  in every case, and the median accuracy horizon is no longer (36 vs 37 / 46).
- **Realism — clearly better.** The new default keeps an honest amplitude on **94%** of channels at
  h64 against ~50–56% before; its median amplitude holds at ~0.77 where the old MLP sinks to 0.58.
  The free run no longer collapses or blows up.
- Long-lead RMSE again rewards collapse: a realistic forecast that has decorrelated sits near
  RMSE √2 ≈ 1.41, a collapsed one at ≈1.0 — which is why the old MLP (amplitude 0.58) shows the
  lowest h64 RMSE. Read panel (a) beyond ~h40 with panels (c)/(d).
- **Unaffected:** everything *within* one encoder — GRU vs MLP vs linear vs AR share a
  denominator, so D-028 and "first trained model to beat closed-form AR at 1 step" stand.

One-line summary: **on the current encoder the forecast is more REALISTIC, not more ACCURATE.**

---

### F-19. Analog forecaster × 5 seeds: every observer SUFFICIENT for every cyclic mode; "blind seed" claim wrong (2026-09-28)

Probe `src/probes/analog_seed_test.py` (zero-parameter analog forecaster = config (1) of the memory theory, D-029),
encoders `flat98fix_seed{0..4}` (in `stationary-observer/.tmps/runs/`), trainer split train `[0,1400)` / val
`[1432,2000)`, 376 val launches (same for every sight: history window of 128 inside val), leads 1–64,
sight L ∈ {8,16,32,64,128}, k ∈ {1,10} analogs. Outputs: `.tmps/analog_seed/{results.json,summary.txt,
analog_seed_test.png}`. NB: each seed reseeds the GENERATOR too (hidden truth differs per seed), so this tests
sufficiency per seed, NOT observer reproducibility.

Sufficiency test = analogs matched in OBSERVER space, forecast = the analogs' future HIDDEN truth; corr with
the true mode at lead 16. Best single channel chosen on the 1st half of launches, scored on the 2nd half.

| seed | P61 single / joint | P143 single / joint | P286 single / joint | chaotic (mean) single / joint |
|---|---|---|---|---|
| 0 | +0.98 / +0.85 | +0.92 / −0.19 | +0.87 / +0.70 | +0.53 / +0.32 |
| 1 | +0.99 / +0.71 | +0.90 / +0.86 | +0.81 / +0.30 | +0.71 / +0.28 |
| 2 | +0.99 / +0.50 | +0.99 / +0.51 | +0.68 / +0.69 | +0.43 / +0.17 |
| 3 | +0.99 / +0.87 | +0.99 / +0.73 | +0.62 / +0.19 | +0.81 / +0.32 |
| 4 | +0.97 / +0.85 | +0.76 / +0.31 | +0.06 / +0.18 | +0.31 / +0.05 |

(L=16, k=1. At L=128 the in-sample best single channel reaches 0.94–1.00 on every cyclic mode of every seed.)

1. **Seeds 2 and 3 are NOT blind to the period-60 cycle** (+0.99). D-029's first evidence line (no cyclic rung
   has a dominant ~61-step period) was WRONG: a channel's dominant FFT period is not what it can see — the cycle
   is carried as secondary content by some channel. → Measure visibility by forecastability of the truth, not
   by labels/peaks. Same lesson as F-11 (encoder track): the READOUT, not the observer, was wrong.
2. **Sufficiency holds for the cyclic family on all 5 seeds** (A1 + W1′ supported). Chaotic modes are
   partially forecastable (+0.31…+0.81 at lead 16) — not separable from their own predictability limit here.
3. **Joint 16-channel analogs are WORSE than a single channel** for every family. Not evidence against W2:
   a 16·L-dim Euclidean analog search suffers the dimension explosion (W5, Van den Dool); joint chaotic corr
   FALLS with sight (+0.18 @16 → +0.03 @128). Naive retrieval cannot exploit joint information; a learned
   metric (attention) might — open.
4. **Sight has a family-dependent optimum (W5 confirmed, W9 direction supported):** cyclic modes improve up to
   L=128 (phase identification), chaotic modes peak at L=16 then fall; own-channel k=1 skill peaks at L=8 (h1)
   and L=16–32 (h64).
5. **Own channels vs the GRU (indicative only — F-18 is seed 0 with warmup-32 launches):** analog single k=1
   L=16: skill h1 +0.31 / h16 +0.24 / h64 +0.29, amplitude 1.04 (honest). GRU (F-18): h1 +0.713, h64 +0.264,
   amplitude 0.80. The GRU is far better at short lead; the analog matches it at h64 with honest amplitude.
   k=10 raises skill (h1 +0.57, h64 +0.53) but amplitude collapses to 0.52 at h64 — **W6 mean-collapse
   confirmed** (rank by var_ratio first, F-9). Joint k=1 over-disperses (amplitude 1.6–1.9).

---

### F-20. First D-030 streaming run: observer generalizes to unseen days; the GRU cannot use a never-reset memory (2026-09-29)

Protocol D-030: encoders `d030_enc_seed{0..4}` trained on `[0,1400)` only (`train.t_train=1400`), GRU predictors
trained on `[0,1400)` with `predictor.select=last` (no val peeking); reference = the full-record encoders
`flat98fix_seed{0..4}` copied to `ref_enc_seed*`, same predictor settings. Probe `src/probes/stream_eval.py`,
472 identical launches (t = 1464…1935), leads 1–64, analog L=16 k=1. Outputs `.tmps/stream_eval/`
(`summary.txt`, `results.json`, `stream_eval.png`). Mean over 5 seeds, own channels:

| D-030 group | skill h1 | h16 | h64 | amplitude h64 | honest ch |
|---|---|---|---|---|---|
| `gru_stream` (state never reset) | +0.638 | +0.346 | +0.112 | 1.08 | 13.6/16 |
| `gru_zero` (zero state + 32 warmup) | **+0.669** | **+0.482** | +0.223 | 0.97 | 13.6/16 |
| `analog_stream` (memory grows) | +0.370 | +0.259 | +0.296 | 1.03 | 16/16 |
| `analog_frozen` (memory = train) | +0.362 | +0.248 | **+0.306** | 1.02 | 16/16 |

Reference (full-record observer): `gru_zero` +0.672 / +0.526 / +0.208, `analog_stream` +0.319 / +0.290 / +0.282.

1. **The observer generalizes to days it never saw (A1 holds in practice).** Training it on the past only costs
   the GRU ~nothing at h1 (+0.669 vs +0.672) and does not hurt the analog (+0.370 vs +0.319). Sufficiency on
   unseen days (streaming analogs → hidden truth, split-half channel choice): P61 ≥ +0.97 on every seed,
   P143 +0.81…+0.99, but the **longest cycle P286 drops to +0.36…+0.61 on 3/5 seeds** (reference +0.61…+0.96).
   → **W4 confirmed**: a 1400-step training record shows P286 only ~5 times; the observer is least sufficient
   exactly for the longest dynamics.
2. **The current GRU cannot use a streaming memory.** Never resetting the state is WORSE at every lead than
   restarting from zero with 32 warmup steps (h16 +0.346 vs +0.482), and its h64 skill is ~0.00 in the early
   half of the stream. Cause (by construction, not yet isolated): it was only ever TRAINED on 32-step windows
   from a zero state, so a state built over 1400+ steps is out of its training distribution. → Under D-030
   the predictor must be TRAINED the way it is used (state carried across the whole record, e.g. truncated
   BPTT without resets). The zero-restart GRU is still D-030-legal (causal, frozen) — it is a sight-32 user of
   the memory — and is the best model at h1–h16.
3. **Growing the memory buys ~nothing yet.** `analog_stream` ≈ `analog_frozen` (h1 +0.370 vs +0.362, h64 +0.296
   vs +0.306); late-half gains are the same for both. 600 appended steps on a 1400-step memory (+35 %) is too
   little to show a retrieval benefit — consistent with W4; a longer stream is needed to test memory growth.
4. **Lead-dependent winner, honest amplitude everywhere:** GRU best at h1–h16, analog best at h64
   (+0.30 vs +0.22) with 16/16 honest channels. The checkpoint-selection leak was tiny: seed 0 `select=last`
   +0.707 vs F-18 `select=val` +0.713.

---

### F-21. History forecaster on unseen validation: cyclic dynamics held for 64 steps, chaos lost after ~8-16; one training trajectory is memorized (2026-09-29)

Protocol D-031: encoders `.tmps/runs/hf_enc_seed{0..4}` (`data.T=4000`, `train.t_train=2000`; train-half families
2/5/9 or 1/6/9), history forecasters `.tmps/runs_hf/final_seed{0..4}` (fit `[0,2000)`), probe
`src/probes/eval_history_forecaster.py`, 5 seeds x 1937 streaming forecasts, all targets in `[2000,4000)`.
Outputs `.tmps/eval_hf/final/` (`summary.txt`, `results.json`, `hf_eval.png`). RMSE in training-std units:

| lead | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| RMSE model (all channels) | **0.10** | **0.50** | **0.57** | **0.67** | **0.71** |
| RMSE persistence (launch state held) | 0.24 | 0.97 | 0.96 | 1.25 | 1.33 |
| RMSE climatology (training mean) | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| RMSE model cyclic / chaotic channels | 0.07 / 0.11 | 0.24 / 0.70 | 0.33 / 0.75 | 0.44 / 0.83 | 0.43 / 0.87 |
| corr (all channels) | 0.99 | 0.79 | 0.74 | 0.64 | 0.60 |
| amplitude (forecast / true std) | 0.99 | 0.89 | 0.84 | 0.83 | 0.84 |
| hidden cyclic modes corr (ceiling 0.92) | 0.92 | 0.92 | 0.90 | 0.86 | 0.89 |
| hidden chaotic modes corr (ceiling 0.94) | 0.93 | 0.51 | 0.41 | 0.17 | 0.12 |

1. **The history forecaster beats both references at every lead**, and is causal exactly (future perturbation
   changes no earlier forecast: max diff 0.0 on all seeds).
2. **Cyclic dynamics are held for the whole 64 steps**, at the perfect-forecast readout ceiling (0.89 vs 0.92);
   25/27 cyclic channels never drop below corr 0.5.
3. **Chaos is the limit, and it is the predictor's.** Hidden chaotic modes fall below 0.5 after ~8-16 steps while
   the observer holds them at 0.94; against climatology the chaotic channels gain only ~10 % at h64 (cyclic ~57 %).
4. **Persistence is a misleading long-lead yardstick:** it is worse than climatology beyond ~8 steps, so skill vs
   persistence (h64 +0.64) flatters the long leads. Report RMSE against both (D-031).
5. **One training trajectory is memorized.** Development runs (fit `[0,1750)`): corr at h64 0.96 on seen data vs
   0.53-0.60 on unseen `[1750,2000)`. Dev sweep, unseen slice, seeds 0/1, skill h1 / h16 / h64: dropout 0.2 + wd 0.1
   +0.71/+0.67, +0.49/+0.49, +0.52/+0.54; stop at 1000 steps +0.69/+0.70, +0.41/+0.44, +0.54/+0.55; d=32, 2 layers
   +0.53/+0.53, +0.46/+0.41, +0.54/+0.66; **dropout 0.4 + wd 0.3 +0.74/+0.73, +0.52/+0.53, +0.59/+0.64 (default).**
6. **A longer history neither helps nor hurts** within validation (early vs late half identical), so histories
   longer than any seen in training (up to 4000 steps vs 2000) are handled by the rotary positions.


---

### F-22. Chaotic channels carry the uncertainty: the ensemble is honest in SIZE, not yet in precision or realism (2026-09-29)

Protocol D-031 + SOP 04 ensemble section: `hf.ensemble.enable=true` (noise-driven head on the channels labelled
chaotic on the fitting range, fair-CRPS loss, M=8), fit `[0,1750)`, per-lead spread calibration on `[1750,2000)`;
finals `.tmps/runs_hf/final_ens_seed{0..4}`, reference = F-21 deterministic finals (fit `[0,2000)`), same encoders,
same 1937 validation launches, 32 members at evaluation. Outputs `.tmps/eval_hf/final_ens/` (`summary.txt`,
`hf_ens.png`, `hf_eval.png`). Chaotic channels, training-std units:

| lead | 1 | 8 | 16 | 64 |
|---|---|---|---|---|
| CRPS ensemble / deterministic (= MAE) | **0.054** / 0.084 | **0.374** / 0.502 | **0.431** / 0.567 | **0.516** / 0.679 |
| spread / error (1 = honest) | 1.07 | 0.90 | 0.95 | 1.10 |
| RMSE ensemble mean / deterministic | 0.098 / 0.110 | 0.726 / 0.699 | 0.801 / 0.749 | 0.932 / 0.865 |
| amplitude one member / deterministic | 1.00 / 0.99 | 1.11 / 0.83 | 1.15 / 0.78 | 1.35 / 0.75 |
| hidden chaotic modes corr, mean / deterministic | 0.93 / 0.93 | 0.48 / 0.51 | 0.37 / 0.41 | 0.10 / 0.12 |

1. **Probabilistic skill: CRPS -24 to -36 %** on the chaotic channels at every lead, with honest spread (0.90-1.10).
   Stationary and cyclic channels are unchanged vs the reference (RMSE within +-0.02 at every lead): gating the
   ensemble to the chaotic channels leaves the reliable part deterministic, as intended.
2. **No gain in precision.** The ensemble mean is as good at h1 and slightly worse at long lead (h64 0.93 vs 0.87,
   close to climatology 0.95); the hidden chaotic modes are lost at the same ~8-16 steps.
3. **The raw ensemble is OVERCONFIDENT** (dev spread/error 0.29-0.35): trained on one trajectory, the chaotic futures
   are partly memorized (F-21 point 5), so the CRPS loss learns a small spread. History noise `hf.input_noise`
   0.1 / 0.3 barely helped (0.35 / 0.43 at h8) and cost lead-1 precision (chaotic RMSE 0.10 -> 0.13 / 0.25).
4. **Calibration fixes the size, not the cause.** Needed inflation 1.6-1.8 at h1 rising to 3.4-4.4 at h64 (5 seeds);
   after it, single members over-shoot (amplitude 1.35 at h64; excursions to -6 where the truth stays within +-2),
   so members are not yet realistic trajectories.
5. **Label instability of the chaos mask** (observer side, not this module): ch5 is chaotic on `[0,1750)` but cyclic
   on `[0,2000)` for seeds 0 and 2 -> a gated ensemble inherits the labeller's boundary cases (cf. the user's ch0/ch2
   remark). The cyclic rows' non-zero spread/error (0.10-0.17) comes from this channel.
6. Root cause of 2-4: memorization of ONE 2000-step training trajectory. Candidate remedy (not run): a longer
   training series, same validation length.

---

### F-23. A 4x longer training record cures most of the memorization: chaos tracked ~1 Lyapunov time, honest ensemble (2026-09-30)

Protocol: SOP 04 long-series variant — one field `data.T=10000`, training `[0,8000)`, validation `[8000,10000)`
(same 2000-step validation length as F-21/F-22). Encoders `.tmps/runs/hf10k_enc_seed{0..4}` (`train.t_train=8000`);
forecasters `.tmps/runs_hf/final10k_seed*` (deterministic, fit `[0,8000)`) and `final10k_ens_seed*` (ensemble, fit
`[0,7750)`, spread calibrated on `[7750,8000)`); hyperparameters unchanged. Probe `src/probes/eval_history_forecaster.py`,
5 seeds x 1937 launches, 32 members. Outputs `.tmps/eval_hf/final10k/` (`summary.txt`, `hf_ens.png`, `hf_eval.png`).
Ensemble model, RMSE of the best estimate in training-std units (2000-step training = F-21/F-22 in brackets):

| lead | 1 | 8 | 16 | 64 |
|---|---|---|---|---|
| all channels | **0.058** (0.10) | **0.27** (0.50) | **0.42** (0.57) | **0.65** (0.71) |
| chaotic channels | **0.059** (0.098) | **0.35** (0.73) | **0.54** (0.80) | **0.81** (0.93) |
| cyclic channels | **0.048** (0.068) | **0.14** (0.25) | **0.22** (0.34) | **0.30** (0.43) |
| chaotic CRPS | **0.033** (0.054) | **0.14** (0.37) | **0.25** (0.43) | **0.44** (0.52) |
| chaotic spread / error | 1.04 (1.07) | 0.81 (0.90) | 0.88 (0.95) | 1.04 (1.10) |
| chaotic member amplitude | 1.00 (1.00) | 0.97 (1.11) | 1.02 (1.15) | 1.18 (1.35) |

1. **Precision, chaos included.** Hidden chaotic modes stay above corr 0.5 until lead **23** (was 8), i.e. about one
   Lyapunov time (~22 steps) — near the physical limit. Error roughly halves at h1-h8 on every family.
2. **Memorization largely cured.** Spread inflation needed by the calibration fell to 1.0-1.2 at h1 and 1.4-2.2 at
   h64 (was 1.6-1.8 and 3.4-4.4); deterministic training loss rose 0.08 -> 0.15-0.18 (less learnt by heart).
3. **The ensemble now also sharpens the best estimate** on chaotic channels vs its deterministic twin (same encoders):
   h1 0.059 vs 0.094, h8 0.35 vs 0.42, h16 0.54 vs 0.58, h64 0.81 vs 0.81; stationary/cyclic within +-0.03 of the
   twin. Members are closer to realistic (amplitude <= 1.18) with honest spread (0.81-1.04).
4. Causality exact (max diff 0.0) on all seeds.
5. **Caveats.** Encoders were retrained, so the bracketed comparison mixes training length AND observer version (the
   ensemble-vs-twin comparison is clean). Hyperparameters were tuned for 2000 training steps; less regularization may
   now be better (untested). Observer side: on `[0,8000)` the slow rungs are no longer reliably flat (families 2/5/9,
   1/5/10, 2/4/10, 0/5/11, 0/6/10 for seeds 0-4), so the chaos mask covers 9-11 channels.

---

### F-24. Eye-lobe vs training length (2000 vs 8000): no difference; the eye still drifts at 8000 steps (2026-09-30)

Branch `feature-observer`. Protocol: one `T=10000` field per seed, validation `[8000,10000)`; eye-lobe trained on
`[0,2000)` vs `[0,8000)`, `train.max_steps=8000` both, masks snapshotted every 250 steps (`train.snap_every=250`).
Runs `.tmps/runs/obs_t{2000,8000}_seed{0..4}`; probe `src/probes/observer_stability.py`; figure
`.tmps/observer_stability/stability.png`; GIFs `src/probes/plots_observer.py` → `.tmps/observer_viz/`.

1. **Stability identical for both lengths.** IoU of activated pixels (mask > 0.5) vs the final mask rises ~linearly to
   step 8000 (no plateau); step-to-step IoU 0.983-0.989 at the end → ~1.5% of active pixels still flip per 250 steps.
   User hypothesis "long enough data → stable eye" NOT supported at this budget.
2. **Families:** `[0,2000)` 9/10 slow rungs flat, obedience 1.00 ×4 / 0.94 ×1; `[0,8000)` 8/10 flat, 1.00 ×3 / 0.94 ×2;
   8000-arm flat rungs at amp_ratio 0.034-0.056 (cut 0.05). `max_steps` 5000 → 8000 lifted the 8000 arm from 6/10 to
   8/10 flat (vs `hf10k_enc_seed*`). Flatness fails on the training slice too (train ≈ val within 0.005): an
   optimization/balance issue, not generalization. `L_level` plateaus at 7e-4-9e-4 (r ≈ 0.955 vs target 0.98).
3. **Flat rungs read SCATTERED pixels** (speckle over ~2400 cells, GIF): flat by cancellation, not by locking onto the
   static pattern — why they park at the 0.05 cut.
4. **Reconstruction R² flat from step 1** and equal across lengths → see F-25 (it cannot discriminate here).
5. Correction to F-23's observer note: "2/5/9" IS the K=16 ladder target (2 slow / 5 cyclic / 9 fast); seeds 0 and 2
   of `hf10k_enc` were fully obedient; seeds 1/3/4 lost 1-2 flat rungs.

---

### F-25. Reconstruction R² is at the noise ceiling in the current testbed; eyes needed = number of independent signals (2026-09-30)

Full derivation: `memory/reconstruction_score.md`. Probes `.tmps/k_sweep/{k_sweep,cell_ceiling,mode_sweep,dumb_eyes,
signal_rank,cell_maps,score_trained}.py`; figures `.tmps/k_sweep/{mode_sweep,cell_maps}.png`.

1. **R² = C × R²_state**, C = mean_c (1 − σ²/Var(y_c)) (σ = obs_noise = 0.05). Raw balanced R² 0.48-0.88 by seed is the
   ceiling C (0.491-0.879), set by how much of the grid is signal-free (9-50% of cells have signal < noise; seed 3's
   patterns sit in the bottom half). Eye R²/C = 0.98-1.00 on every seed; per-cell eye-R² map vs ceiling map corr 0.999.
2. **Why untrained eyes score at the ceiling:** the field carries D = 2(M−1) − 4 independent time signals (SSH amp +
   SST AR1 response per fluctuating mode; constant mode 0; private modes once) — exact rank of the noise-free field
   14/34/74/154 for M = 10/20/40/80. K = 16 ≥ 14, so any 16 generic linear readings decode everything: white-noise
   masks 0.97, 16 single random pixels 0.73-0.94, init masks 0.98-1.00; R² flat over training (`stability.png`).
   (An earlier in-session "~18 DOF" / "K ≈ 1.6 M" was a miscount — superseded.)
3. **More modes → more eyes** (untrained masks, R²/C, 5 seeds): M10 K16 0.99 | M20 K16 0.90, K32 1.00 |
   M40 K16 0.72, K32 0.90, K64 1.00 | M80 K16 0.57, K64 0.95, K128 1.00. Knee at K ≈ D (the weakest directions carry
   < 0.3%). Selection masks trail the PCA-K bound by 0.1-0.2 when K < D.
4. **Trained eyes (M=40, K=16/32/64, 3 seeds):** R²/C 0.76 / 0.93 / 0.996 vs their own init 0.71 / 0.90 / 0.998 →
   training helps reconstruction only when K < D. But the ladder breaks at M=40: **0 stationary channels** on every
   run, cyclic 3-15 (fewer than assigned), obedience 0.72-0.83.
5. Consequence: R²/C tests sufficiency only when eyes are scarce (K < D); it never tests meaningfulness (families,
   stability). The M=10 testbed cannot rank observers by reconstruction.

---

### F-28. Memory interpreter on the whole-family ensemble: same field RMSE, honest and better-placed field spread; spikes from cross-channel coherence (2026-10-02)

Protocol SOP 05 (field spread by family added). Prefrontal cortex = history-forecastor `5010224` whole-family multi-scenario
(F-27, `rb10k_all_seed*`) vs chaotic-only (F-23 rerun, `rb10k_ens_seed*`); eyes `hf10k_rb_enc_seed*` (M=10, K=16); decoders
`.tmps/runs_dec/dec10k_rb_seed*` (lags [0], fit `[0,8000)`); validation `[8000,10000)`, 5 seeds x 1937 launches, 32 members,
every member decoded. Outputs `.tmps/eval_dec/rb10k_{all,ens}/`, `.tmps/eval_dec/rb10k_compare.png`. Field units
(each variable unit-std), 5-seed mean; spread / error vs the noise-free state:

| lead | h1 | h2 | h4 | h8 | h16 | h32 | h64 |
|---|---|---|---|---|---|---|---|
| field RMSE, whole-family | .061 | .065 | .076 | .118 | .171 | .232 | .236 |
| field RMSE, chaotic-only | .060 | .064 | .074 | .114 | .165 | .231 | .240 |
| field RMSE, decoded true latent | .051 | .051 | .051 | .051 | .051 | .051 | .051 |
| field RMSE, persistence / climatology | .109 / .548 | .166 | .267 | .390 | .544 | .762 | .767 / .549 |
| field spread, whole-family / chaotic-only | .028 / .018 | .036 / .023 | .053 / .035 | .112 / .073 | .218 / .124 | .214 / .187 | .264 / .227 |
| spread / error, whole-family / chaotic-only | .72 / .44 | .81 / .50 | .91 / .59 | 1.03 / .67 | 1.22 / .75 | .93 / .78 | 1.17 / .95 |
| corr(spread map, error map), whole-family / chaotic-only | .50 / .28 | .67 / .48 | .80 / .73 | .89 / .84 | .82 / .83 | .90 / .80 | .91 / .78 |

1. **Decoder unchanged, best estimate unchanged:** decoding stays at the noise floor (.051); member-mean field RMSE within
   ±.006 of chaotic-only at every lead (SSH slightly worse h4-h16, h8 .151 vs .144; SST better h32-h64, h64 .169 vs .175).
2. **Field uncertainty improves:** short-lead under-dispersion largely removed (h1 .44 -> .72, h8 .67 -> 1.03) — consistent
   with the 2026-10-01 hypothesis that it came from non-chaotic channels carrying no spread. Placement better at every
   lead except h16 (equal). Seed spread remains: seed 3 under (h8 .70), seed 1 over at h16 (2.13).
3. **Who spreads the field (whole-family):** chaotic channels .019 / .105 / .235 (h1 / h8 / h64), cyclic .020 / .043 / .106
   (a smooth, wide haze over the large cyclic patterns), stationary <= .048.
4. **Lead-to-lead spikes of the field spread (h16-h64, whole-family):** not the certainty-score factors (smooth, 2-6 % per
   lead) and not outlier launches (latent chaotic spread smooth in both arms, worst launch ~3x median). Seed 1: member
   deviations cancel across overlapping channels when decoded — actual / independent-channel field spread 0.31-0.50
   (chaotic-only) vs 0.35-0.94 (whole-family); at h16 0.413 vs 0.438 (no cancellation) = the spike. Interpretation
   (untested): scenarios on all 16 channels are not always consistent with how overlapping eyes see the same pattern.
   (`.tmps/decoder_probe/{spike_check,coherence_check}.py`.)

### F-27. Multi-scenario for the whole family: fan width follows a predefined certainty score, honest in every family (2026-10-02)

Protocol SOP 04 "multi-scenario for the whole family": `hf.ensemble.families=all` (scenarios + fair CRPS on every
channel), `hf.ensemble.spread_from=score` (certainty score = held-out RMSE per channel x lead on `[7750,8000)`; each
channel's spread set equal to it). Long-series split (train `[0,8000)`, fit `[0,7750)`, validation `[8000,10000)`),
encoders `.tmps/runs/hf10k_rb_enc_seed{0..4}`, runs `.tmps/runs_hf/rb10k_all_seed{0..4}`, reference = chaotic-only
multi-scenario (F-23 rerun `rb10k_ens_seed*`), 5 seeds x 1937 launches, 32 members. Outputs
`.tmps/eval_hf/rb10k_all_vs_chaotic/` (`summary.txt`, `hf_ens.png`); per-family readout `.tmps/runs_hf/diag_all_families.py`.
Training-std units; per family, pooled over its channels:

| family | quantity | h1 | h4 | h8 | h16 | h64 |
|---|---|---|---|---|---|---|
| stationary (3 seeds) | certainty score / validation spread / validation RMSE | .079/.079/.102 | .089/.089/.102 | .125/.123/.120 | .248/.254/.241 | .833/.856/.791 |
| cyclic | certainty score / validation spread / validation RMSE | .047/.059/.062 | .072/.083/.091 | .117/.138/.153 | .178/.220/.257 | .260/.318/.342 |
| chaotic | certainty score / validation spread / validation RMSE | .069/.071/.069 | .180/.191/.177 | .440/.471/.407 | .617/.655/.587 | .839/.851/.822 |
| spread-skill corr | stationary / cyclic / chaotic | +.15/+.59/+.31 | +.12/+.45/+.45 | +.13/+.49/+.52 | +.29/+.55/+.48 | +.07/+.62/+.39 |

1. **The user's rule holds:** a certain history gets a narrow fan, an uncertain one a wide fan — at h8 the spread is
   0.12 (stationary), 0.14 (cyclic), 0.47 (chaotic). The held-out score transfers to validation almost exactly.
2. **Honest uncertainty in every family:** spread/error 0.77-1.08 (stationary; weakest at h1, 0.77), 0.77-0.95 (cyclic),
   1.03-1.16 (chaotic). The fan also reacts to the situation within a family (spread-skill corr up to +0.62 cyclic,
   +0.52 chaotic; weak for stationary). Members keep realistic amplitude (0.99-1.18).
3. **Gain vs chaotic-only:** CRPS stationary h8 0.065 vs 0.110, cyclic h8 0.073 vs 0.109 (-25 to -41 % at every lead);
   their best estimate equal or better (cyclic h64 0.283 vs 0.297, stationary h8 0.119 vs 0.145) except stationary h64
   (0.778 vs 0.729).
4. **Cost:** the chaotic best estimate loses short-lead precision — RMSE h1 0.067 vs 0.059, h8 0.388 vs 0.346, h16 0.567
   vs 0.535; CRPS h8 0.174 vs 0.144; equal or better from h32 (h64 RMSE 0.800 vs 0.812, CRPS 0.427 vs 0.444). Likely
   cause (untested): the scenario generator now spreads its capacity over 16 channels instead of the chaotic ones.
5. Causality exact (max diff 0.0) on all seeds; F-23 checkpoints reload unchanged (per-lead `spread` broadcast to [A,K]).

---

### F-28. The stationary family's "explosion" is a unit effect: it is a level + a chaotic leak, the most stable family against its level (2026-10-05/06)

Probes `.tmps/stationary_variability/` (`decompose_stationary.py`, `clean_from_others.py`, `split_by_labels.py`,
`split_by_spectrum_v2.py` + figures); runs `.tmps/runs_hf/rb10k_lvl_seed{0,1,2}`; eval `.tmps/eval_hf/rb10k_lvl_vs_all/`
(`summary.txt`, `compare_units.png`), F-27 recheck `.tmps/eval_hf/rb10k_all_recheck/`. Decision: D-033.

1. **Exact decomposition (oracle).** The eye is linear, so each channel = Σ modes + masked noise (rebuild error 4e-7).
   Stationary channels (5, seeds 0-2): std/|level| 0.03-0.05; their wiggle is 68 % chaotic / 34 % cyclic / 0.2 % noise
   (cyclic channels 0.91 / 0.09, chaotic 0.24 / 0.77). The mix ranks their errors: s0 ch1 (74 % cyclic) h64 0.49 std
   units; s2 ch0/ch1 (93-99 % chaotic) 1.02. The leak is a slow chaotic envelope: below the chaotic family to ~h30-40.
2. **Units.** RMSE as % of signal size `sqrt(mean^2+std^2)`, F-27 all 5 seeds, h1/h16/h64: stationary 0.4/1.0/3.4
   (climatology 4.3), cyclic 3.2/15.5/20.2, chaotic 4.7/41.5/56.4. In std units the same stationary forecast reads
   0.10/0.24/0.78.
3. **Truth-free.** Linear fit from the other 15 channels explains 99.1-99.8 % of the leak on validation (residual =
   noise floor, ~0.2 % of level). Cyclic/chaotic split by source-channel labels fails (cancelling weights); by refined
   spectral lines + a half-to-half extrapolation test it recovers P300/P60/P140 and matches the oracle on 3/5 channels
   (corr 0.98-1.00), missing weak lines in strong chaos.
4. **"Level + leak" scaling (`hf.stationary_scale: level`), seeds 0-2 vs F-27:** stationary % of size h1/h8/h16/h64
   0.6/0.7/1.2/3.4 vs 0.4/0.5/1.0/3.4; cyclic and chaotic within ±0.01 std units at every lead; stationary spread/error
   0.92-1.04; causality 0.0. Same long-lead error, slightly worse short-lead -> rejected as default (D-033).
5. **Also seen:** at long leads the forecast does not shrink to the mean (s2 ch0 h64 corr 0.24, amp 0.66) -> RMSE
   slightly above climatology in std units; chaotic channels too (s0 ch7 1.08). Open.

### F-29. Without the population pull, soft family inference collapses into duplicated cyclic channels (W4, 2026-10-30)

**Setup.** M=10, K=16, T=10000, train `[0,8000)`, 8000 steps, 5 seeds. `role_mode=soft`, log flatness, tau 1 → 0.2,
`lambda_pop = 0` (`obs_t8000_soft_pop0_seed*`) vs `lambda_pop = 5` (`obs_t8000_soft_popint_seed*`) and the fixed
ladder (`obs_t8000_logflat_seed*`). Probe `eye_compare --preset w4_nopop` → `.tmps/eye_compare_w4/`
(`eye_compare_summary.png`, `pop_over_time.png`, `q_M10_pop0_seed0.png`).

1. **Population (stat/cyc/chao, labeller = argmax q, agreement 1.00 everywhere).** pop0: 0/16/0, 0/16/0, 1/7/8,
   0/15/1, 0/12/4. pop5: 2/5/9 or 2/6/8 every seed. Final `l_pop` (KL from 2/5/9) pop0 2.2-4.6 except seed 2 (0.05).
2. **Decided by step 50, then frozen.** Mean q is flat from step ~50 to 8000 in every seed; the tau anneal sharpens
   each channel's choice but never moves a channel between families (pop5 decides by ~100 steps too).
3. **The stationary family is never reached.** Untrained channels sit at r_max 0.6-0.8, so q_stat ≈ 0 and no term
   pulls any channel toward flatness. Only seed 2 (r_max 0.81 at init) grew one (r 0.979).
4. **"Cyclic" = duplicates, not more cycles.** Dominant period per channel, seed 0: all 16 at 296 or 60; seed 1: 15/16
   at 140. pop5 seed 0 spreads over ~8 periods (15 … 2667). Each channel slides to the family whose penalty is
   cheapest at init, and a clean line is cheapest -- the same one-cycle collapse D-027 measured for `L_struct`.
5. **Collective encoding unchanged, specialization lost.** R²/C 0.99 in all three variants; all-K decode cyclic 0.82,
   chaotic 0.87 (vs 0.88). Best single |corr| chaotic 0.53 (pop0) vs 0.81 (pop5) / 0.80 (fixed): no channel is
   dedicated to a chaotic mode.

**Decision (user, 2026-10-30): "let soft and pop=5 as a default."** Soft mode is the default, `lambda_pop = 5`
restored (D-034). The proportion stays imposed until a better family measure (W2) or a deeper eye (W1) is tested for
emergence.

### F-30. A predictability score separates chaos from same-spectrum noise; spectral shape and the linear score cannot (W2 step 2a, 2026-10-30)

**Setup.** Probe `src/probes/predictability.py` → `.tmps/predictability/` (`curves.png`, `planes.png`, `checks.png`,
`predictability.json`). No training. Signals:
- truth modes, seeds 0–2, T=10000 (constant mode skipped: the flatness gate owns it)
- truth + 0.05 noise
- phase-randomized surrogates of the Lorenz modes (same spectrum, no determinism)
- OU τ=5, a 3-tone quasi-periodic signal (60/97/157), white noise
- the 80 trained pop5 channels (`obs_t8000_soft_popint_seed*`)

Scores are per channel on its own past: fit on the first half, test on the second, e(h) = MSE/var, h = 1…64.

1. **The linear score is spectral, as Wiener–Kolmogorov says.** Lorenz and its surrogate give the same d_lin
   (0.950 / 0.946) and the same e_lin(h) curve. Only the nonlinear score (random-Fourier-feature ridge) separates them:
   gain g = mean_{h≤22}(e_lin − e_nl) is 0.18–0.41 for Lorenz (36/36, with or without noise) and ≤ 0 for the
   surrogates, OU and white noise (30/30).
2. **Two windows are needed (embedding sweep, seed 0).** A long-lead score needs a long LINEAR window: the 3-tone
   signal reaches p(64) 0.33 at span 14, 0.81 at span 56, 1.00 at span 120. The nonlinear gain needs a SHORT window:
   Lorenz g is +0.37 at span 14, +0.18 at span 56, and −0.03 at span 120. Chosen: p_long = linear on span 120 (16×8);
   g = linear vs nonlinear on span 14 (8×2).
3. **Rule (flatness gate first):** cyclic if p_long ≥ 0.5, else chaotic if g ≥ 0.1, else noise-like. It is correct
   on 90/90 truth and test signals: cyclic 18 and quasi-periodic 6 → cyclic, Lorenz 36 → chaotic, noise 30 →
   noise-like. The current `structure_share` labeller calls quasi-periodic, surrogates, OU and white noise ALL chaotic
   (36/36 wrong).
4. **Cross-checks.**
   - The 0-1 test separates regular from irregular signals (cyclic 0.32, QP 0.14) but gives ≈1 for chaos AND noise.
   - Rosenstein λ fails here (surrogate 0.078 > Lorenz 0.064 > OU 0.047).
   - The surrogate rank test on g agrees with g: Lorenz p = 0.05 (the floor) 36/36; noise mostly not significant.
     It means nothing for cycles (g ≈ 0 on both sides).
5. **Trained channels.** They lie on a continuum between the cyclic and chaotic corners (the W1 mixtures). 72/80 keep
   their label; 3 chaotic → cyclic; 5 → noise-like (4 chaotic, 1 cyclic; seeds 1–4, at most 2 per seed).

**Decisions (user, 2026-10-30):**
- Score design accepted as is (p_long cut 0.5, g cut 0.1).
- Noise-like becomes a **4th family, "noise"**. In the user's words, it "better [be] decomposed into the other
  families afterward by next layer eyes" (W1). What still remains noise is treated as noise or bias.

### F-31. Predictability eye without a population target: the measure works, the free dynamics need a tight cyclic cut and a non-free noise family (W2 step 2b + follow-ups, 2026-10-30 → 2026-11-02)

**Setup.** M=10, K=16, T=10000, train `[0,8000)`, 8000 steps, 5 seeds, `role_mode=soft`,
`family_measure=predictability` (D-035), `lambda_pop = 0`. Compared with pop5 (`obs_t8000_soft_popint_seed*`:
spectral measure + the oracle 1/3/6 pull). Every eye is read by the predictability labeller.
- Probes: `eye_compare --preset w2_pred / w2_tight / w2_noisepen` → `.tmps/eye_compare_w2*/`;
  `src/probes/capture.py` → `.tmps/capture_w2_tight/`, `.tmps/capture_w2_noisepen/`.

Population (mean of 5 seeds; stat/cyc/chao/noise, cut-0.8 labeller) and best single |corr|:

| eye | runs | population | chaotic best | cyclic best | R²/C |
|---|---|---|---|---|---|
| pop5 (oracle pull) | `obs_t8000_soft_popint_seed*` | 2.0 / 4.4 / 7.8 / 1.8 | 0.81 | 0.74 | 0.99 |
| pred0 (cut 0.5, target 0.9, noise free) | `obs_t8000_pred_seed*` | 0.4 / 11.4 / 1.2 / 3.0 | 0.53 | 0.80 | 0.99 |
| pred_tight (cut 0.8, target 0.97) | `obs_t8000_pred_tight_seed*` | 0 / 9.6 / 1.4 / 5.0 | 0.55 | 0.79 | 0.99 |
| **pred_noisepen** (+ noise pays its nearest family) | `obs_t8000_pred_noisepen_seed*` | **0 / 12.0 / 4.0 / 0** | 0.49 | 0.82 | 0.99 |

1. **The measure works as a readout.** On the pulled spectral eyes it agrees closely with the spectral labeller:
   chaotic channels at g 0.1–0.4, cyclic channels at p_long ≈ 1.
2. **pred0 collapses toward cyclic.** Untrained channels are half-domain blends that are already long-predictable
   (p_long 0.6–0.9 at step 0), so the first vote is "cyclic", the cyclic hinge (target 0.9) is met by mixtures, and
   the vote freezes by ~step 200.
3. **Tight cyclic (cut 0.8, target 0.97) makes cyclic channels pure** (p_long 0.9–1.0). But the channels pushed out
   of cyclic land in the penalty-free noise family (mean 5.0; 10/16 in seeds 2 and 3).
4. **No noise channel is real noise** (capture probe: 0 % unexplained everywhere; the 0.05 observation noise
   averages away in a pooled channel). They are of two kinds:
   - cycle + chaos mixtures (user: normal for a first layer)
   - single chaotic modes seen through SST. The 20-step AR1 low-pass hides g: in both generator seeds the 4 x/y-type
     chaotic modes drop from g 0.38–0.40 (SSH view) to 0.04–0.08 (SST view) → noise; the 2 z-type modes stay
     chaotic (0.23–0.32). F-30 had calibrated g on the raw (SSH) views only.
5. **Noise pushed toward structure removes the noise family** (25 → 0 channels). Where it goes depends on the start:
   - **seeds 2–4** grow real chaotic channels: 0/8/8/0, 0/11/5/0, 0/9/7/0; chaotic best 0.78 / 0.55 / 0.67.
     In seed 2, all 6 chaotic modes and all 3 cycles have their own channels.
   - **seeds 0–1** end as 16 cyclic channels: duplicates of the 3 cycles (P60 ×6, P140 ×5, P300 ×4 in seed 0);
     chaotic best 0.22. Every channel started near cyclic, which is its nearest family.
6. **No stationary channel** appears in any predictability run, and collective coverage is unchanged
   (R²/C 0.99; all-K decode cyclic 0.82, chaotic 0.88).

**Decision (user, 2026-11-02):** the pred_noisepen settings become the default (D-036). Open: init dependence (next
candidate: warm-up before the first vote), no stationary family, SST-smoothed chaos, and the data-estimated
population target.

### F-32. Layer 1 = family-free sensor: complete coverage, mixed eyes (D-038; accepted by the user 2026-11-02)

**Setup.** M=10, K=16, T=10000, train `[0,8000)`, 8000 steps, 5 seeds. `train.spectral.enable=false` (no family or
spectral term) and `train.signal_moment=second` (the level counts as signal, D-037) → `obs_t8000_l1_seed*`.
Readouts: `src/probes/coverage.py` (new), `capture.py`, `kernels.py` → `.tmps/l1/`.

1. **Coverage is complete.**
   - Whole field read back at 99 % in every seed (SSH 0.990–0.992, SST 0.990–0.993).
   - The field inside every truth patch reconstructs at 0.98–1.00.
   - Every truth mode decodes at 0.99–1.00, except modes visible only in SST, which sit at their instant-decode
     ceiling cos²(atan(2π·τ/P)): P140 0.57–0.58 vs 0.55; P60 0.20–0.23 vs 0.19; P300 0.85–0.86 vs 0.85; SST-only
     chaos ≈ 0.1.
   - Pale cells on the coverage maps are only the empty background between patches.
2. **Coverage does not need a dedicated eye.** Modes with no eye covering > 50 % of their patch (e.g. chao 1, mask
   coverage ≤ 0.12) are still read back at 0.99–1.00: a few of their cells sit inside mixed eyes, and the linear
   readout over all eyes isolates them. This relies on the near-noise-free testbed (untested under real noise).
3. **The eyes are near-binary footprints of two kinds**:
   - band eyes on a lobe of the static pattern, often plus a blob (big level, small wiggle)
   - blob eyes on cycle or chaotic patches

   Without family terms mixtures are frequent (cycle + chaos; level + dynamics; seed 2: 13/16 eyes have level
   share > 0.9). Labeller readout (labels only): seed 0 3/6/6/1, seed 2 1/3/4/8 (the "noise" eyes are cycle + chaos
   mixtures), seed 4 4/7/4/1.
4. **Disjoint footprints are not independent.** In seed 0, 42 of 120 eye pairs share no cell. Their median |corr| is
   0.08, but about 10 % exceed 0.3 (max 0.54). Sources:
   - the same mode seen in SSH and in its SST copy
   - distant lobes of one pattern
   - coupled Lorenz coordinates (truth chao 0–1 and chao 3–4 correlate at +0.88)
   - shared mixtures

   Whitening ends at a mean off-diagonal corr² of 0.06. The user: this cross-eye correlation is information (W6).

**Decision (user, 2026-11-02): "Yes, accept layer 1 and plan layer 2."**

### F-33. Chaos seen through SST is missed by g because of SCALE, not dynamics; a relative gain on a whitened embedding fixes it (W2 step 2c, calibration only, 2026-11-03)

**Setup.** Probe `src/probes/sst_chaos.py` → `.tmps/sst_chaos/` (`g_variants.png`, `sst_chaos.json`). No training,
no default changed. Same windows, leads and ridge as D-035; only the chaos score g varies. Signals (generator seeds
0–2, T=10000): the 18 Lorenz modes in SSH view, SST view (AR1 τ 20) and SST + 0.05 noise; controls = same-spectrum
surrogates, OU τ 5 and white noise, each raw AND through the same AR1 (132 signals). Plus every live layer-2 child
(`obs_t8000_l2_seed0..4`, 178), typed by its best |corr| (≥ 0.95) with one mode's SSH or SST view.

1. **Why g0 misses it.** Through the low-pass the linear ridge is almost perfect at short leads, so the ABSOLUTE gain
   e_lin − e_nl is capped by a tiny e_lin; and the kernel width (median embedded distance) is set by the large smooth
   part, so the fine directions where the forcing shows are unresolved. g0: SSH chaos 0.19–0.40, SST chaos 0.02–0.32
   (12/18 under the 0.1 cut); 108/132 correct.
2. **Variants** (chaos min / noise max over all test signals):

   | variant | what changes | chaos min | noise max | correct |
   |---|---|---|---|---|
   | g0 (current) | — | 0.025 | 0.004 | 108/132 |
   | g_rel | 1 − Σe_nl/Σe_lin (relative gain) | 0.073 | 0.009 | 132/132 |
   | g_wh | PCA-whitened embedding before the random features | 0.089 | 0.001 | 132/132 |
   | g_lag | lag adapted to the channel's τ_e (SST τ_e 31–38 → lag 12–15) | −0.061 | −0.002 | 108/132 (worse) |
   | **g_rw** | relative gain on the whitened embedding | **0.241** | **0.004** | **132/132** |

   - A longer lag is the wrong fix: it spreads the window past the short-range determinism (same as span 120 in F-30).
   - No variant finds structure in low-passed Gaussian noise (all controls ≤ 0.01).
   - g_rw: SSH chaos 0.37–0.50, SST chaos 0.40–0.68, SST + noise 0.24–0.43; gap 0.24 (g0's gap: 0.02).
3. **Layer-2 children.** 19 children are a clean chaotic SST view (|corr| 0.96–1.00); training labelled 13 of them
   noise (g0 0.03–0.10). Under g_rw all 19 score 0.23–0.55 (cut 0.12, midway in the gap). The 7 chaotic-SSH-view
   children stay chaotic under every variant. Cyclic children: g_rw lifts 1/21 over the cut (harmless: p_long gates
   cyclic first); g_rel lifts 14/21.
4. **Side effect on mixtures.** Of the 29 noise-labelled MIXTURE children, 20 cross the g_rw cut (they carry a
   chaotic component). Mixtures labelled slow / cyclic / fast are unchanged (1 / 1 / 30 of 41 / 31 / 30 above the cut,
   as with g0).

**Open, for the user:** adopt g_rw as the chaos score (cut ≈ 0.12, g_target to re-set on the new scale, e.g. ~0.25
= the weakest truth mode in SST + noise), and whether mixtures with a chaotic part should be called chaotic rather
than noise. In the loss the whitening matrix would be treated as a scale (no gradient through `eigh`, like the kernel
width).

### F-34. Layer 2 with g_rw: no chaos seen through SST is called noise; noise shrinks to cycle-led mixtures (D-040, 2026-11-03)

**Setup.** `obs_t8000_l2rw_seed0..4` (`.tmps/runs/launch_l2rw.sh`) uses the same accepted layer-1 parents and the same
layer-2 settings as `obs_t8000_l2_seed*` (D-039). Only the chaos score changes: g_rw, cut 0.12, target 0.25 (D-040).
Readouts:
- `src/probes/sst_chaos.py --children .tmps/runs/obs_t8000_l2rw_seed{s}` → `.tmps/l2rw/sst_chaos/`
- `kernels.py` → `.tmps/l2rw/kernels/`
- `coverage.py` → `.tmps/l2rw/coverage/`

1. **Population, 5 seeds summed (stat/cyc/chao/noise).**
   - Before: 42/51/43/42, 178 live children. After: 41/55/77/23, 196 live children.
   - Fewer children empty out.
   - No NaN; all runs complete.
2. **The targeted case is fixed.** No clean chaotic-SST-view child (|corr| ≥ 0.95) is labelled noise (13 before).
   - All 10 such children and all 9 chaotic-SSH-view children are chaotic.
   - All 34 cyclic-view children are cyclic.
   - Children's g_rw is bimodal, ≈ 0 vs 0.23–0.42, with nothing near the cut.
3. **What changed in the mixtures** (best single |corr| < 0.95):
   - Labelled chaotic: 58 (was 30). 57/58 follow a chaotic mode best, median best |corr| 0.80 (was 0.91).
     They are chaos-led, but less pure than before.
   - Labelled noise: 23 (was 29). 22/23 follow a CYCLE best (median 0.79): cycle + chaos mixtures not predictable
     enough to be cyclic.
   - Clean single chaotic views: 26 → 19. Clean cyclic views: 21 → 34.
4. **Coverage unchanged.**
   - Whole field R² 0.99 per seed.
   - Every patch at 0.99–1.00.
   - Decode at the SST-only caps.

**Open.**
- Chaotic children are less pure: the g_rw hinge (target 0.25) is already met by chaos-led mixtures, so nothing
  pushes them to shed their mixed-in cycle.
- The remaining noise is cycle-led mixtures.

---

### F-35. History forecaster on the LAYERED observer: purer channels, same hidden-mode information, chaotic modes forecast a little worse at mid leads (2026-11-03)

Runs `.tmps/runs_hf/l2rw_all_seed{0..4}` (`launch_l2.sh`) on `feature-observer/.tmps/runs/obs_t8000_l2rw_seed*`
(layer 2, D-040), F-27 recipe; eval `.tmps/eval_hf/l2rw_all/` (`summary.txt`, `hf_eval.png`, `hf_fan.png`), comparison
with F-27 `vs_single_layer.png/.txt` (`.tmps/eval_hf/l2rw_all_vs_f27.py`). Decision: D-041.

1. **History:** 38-52 live channels per seed (13 faded children dropped out of 236); families (observer vote, 5 seeds
   pooled) stationary 41 / cyclic 83 / chaotic 77 / noise 23. Causality 0.0 on every seed. Regression: on the old
   single-layer runs `auto` reproduces the F-27 chaos labels on 5/5 seeds.
2. **Per family, RMSE % of signal size, h1/h8/h16/h64:** stationary 0.4/0.4/0.4/0.4, cyclic 2.9/5.0/7.0/8.1, chaotic
   2.9/18.0/27.2/41.8, noise 2.4/4.6/7.0/12.0 (F-27, single layer: 0.5/0.6/1.1/3.5, 3.2/9.3/15.3/20.1,
   4.7/28.8/41.4/56.2). Lower in every family, but NOT a like-for-like gain: the channels are different (purer
   children), so this mostly says each layer-2 channel is easier to forecast. Spread/error ~0.85-1.1 in every family.
3. **Hidden generator modes (the comparable test, same field and seeds):** ceiling equal (cyclic 0.887, chaotic
   0.908/0.909) -> layer 2 keeps all the information layer 1 had. Cyclic modes forecast equally (h64 0.879 vs 0.882).
   Chaotic modes WORSE at mid leads: h8 0.709 vs 0.788, h16 0.590 vs 0.668, equal at h1 (0.90) and h64 (0.15-0.17).
4. **Stationary children** are a level + a tiny white-ish wiggle (std down to 0.02): corr 0.76 at h1 in std units, but
   0.4 % of size at every lead (climatology 0.8 %).
5. **Seen in the fans:** some chaotic members spike far beyond the truth (seed 0 ch3, -400 % of size). Not investigated.
6. Faded children are dropped as the observer defines them, but 2 are not empty (seed 0 std 14, seed 3 std 1.9): a small
   loss of signal, not measured.
Likely cause of item 3 (untested): each chaotic mode is now split over several children, and the loss weights all ~45
channels equally, so the chaotic dynamics get a smaller share of the fit than with 9-10 of 16 channels.

---

### F-36. The chaotic mid-lead loss of F-35 comes from forecasting the CHILDREN, not from the readout, the new layer-1 observer, or the stationary children (2026-11-03)

Runs `.tmps/runs_hf/l1_all_seed*` (control: same recipe on layer 1 alone, `launch_l1.sh`), `.tmps/runs_hf/l2rw_lvl_seed*`
(layer 2 + `hf.stationary_scale=level`, `launch_l2lvl.sh`); probe `.tmps/eval_hf/chaos_midlead/` (`diag.py`,
`diag_l2rw_all.txt`, `diag_l2rw_lvl.txt`, `figure.py` -> `chaos_midlead.png`). Hidden chaotic modes, corr, 5 seeds.

1. **Not the readout.** Ridge 1e-3 / 1e-2 / 1e-1 on the layer-2 channels: h8 0.709 / 0.708 / 0.692.
2. **Not the new layer-1 observer.** Layer-1 control: h8 0.776, h16 0.637 (F-27 older observer: 0.788 / 0.668).
3. **The layering.** Same 16 parent eyes, same truth, one shared ridge: children forecasts summed h4/h8/h16 0.848 /
   0.696 / 0.581 vs layer-1 control 0.874 / 0.776 / 0.637 (ceiling 0.907). Chaotic parents' RMSE (parent-std units)
   h8 0.331 vs 0.273, h16 0.514 vs 0.476; equal at h1 and h64. Cyclic parents are also slightly worse (h8 0.150 vs 0.134)
   -> a general loss of forecast quality on the children, largest on chaos.
4. **Not the stationary children** (hypothesis rejected). They carry 94 % (h1) / 55 % (h8) of the summed squared error in
   std units (layer 1: 33 % / 17 %), but scaling them by signal size (D-033 flag) recovers almost nothing: parents h8
   0.707 (vs 0.696), chaotic-parent RMSE h8 0.318 (vs 0.331).
Open: why the children forecast worse than their sum. The input information is the same (a parent = a linear sum of
its children, readable by the token projection), so the suspects are the OUTPUT side (each child is fitted and scored
separately; nothing asks the children's sum to be right) and capacity (K 16 -> ~45 with d=64, dropout/wd tuned at K=16).
User ruling (2026-11-04): the deepest children's forecast is module 2's endpoint; recombining into parents is not a
criterion. F-36 item 3 stays as a measurement, not as a defect to fix.

---

### F-37. Learned scenarios: every member is one rollout, the width is learned and follows the family and the launch; under-dispersed beyond h4 (D-042, 2026-11-04)

Runs `.tmps/runs_hf/learned_seed{0..4}` (`launch_learned.sh`): D-041 recipe with `families=all calibrate=false
lambda_step=1` (no family mask, no certainty score, no spread factor; step CRPS). Eval `.tmps/eval_hf/learned/`
(`summary.txt`, `hf_fan.png`, `hf_eval.png`); diagnosis of the old setting `.tmps/eval_hf/learned_unc/`. 5 seeds x 1937
validation launches, 32 members. % of signal size, h1/h4/h8/h16/h64:

| family | spread | RMSE of the mean | spread/error | roughness |
|---|---|---|---|---|
| stationary | 0.4/0.4/0.4/0.4/0.4 | 0.4/0.4/0.4/0.4/0.4 | 0.96/0.96/0.94/0.92/0.90 | 0.95 |
| cyclic | 2.8/3.3/3.9/4.5/5.7 | 3.0/3.7/5.1/7.0/8.2 | 0.95/0.88/0.78/0.67/0.74 | 1.00 |
| chaotic | 3.1/7.7/13.6/17.4/28.5 | 2.9/7.6/17.7/26.9/42.2 | 1.04/1.04/0.79/0.64/0.66 | 0.93 |
| noise | 2.2/2.7/3.7/4.9/7.6 | 2.4/3.0/4.9/7.7/13.0 | 0.95/0.91/0.76/0.63/0.63 | 0.99 |

1. **Members are rollouts:** member step / true step 0.93-1.00 in every family (F-27 setting: chaotic 1.66 raw, 2.90
   with the score inflation; spikes to -400 % of size are gone).
2. **The width is learned and follows the variability:** at h16 stationary 0.4 %, cyclic 4.5 %, noise 4.9 %, chaotic
   17.4 % -- nothing tells the model a family. Within a family it follows the launch: lead-16 per-launch spread vs error
   rank corr stationary +0.43, cyclic +0.49, chaotic +0.54, noise +0.29; the deciles run parallel to the diagonal.
3. **Honest to h4, under-dispersed beyond:** spread/error 0.6-0.8 at h8-h64 for cyclic / chaotic / noise (stationary 0.90).
   Same as the raw learned spread of D-041 -> a generalization gap (trained on the trajectory it is scored on), not
   fixed by the step term. Learning it from the 250-step held-out slice was rejected (D-042).
4. **Accuracy unchanged** vs D-041 (RMSE % of size equal within 0.4 at every lead and family; hidden chaotic modes h8
   0.72 vs 0.71, h16 0.61 vs 0.59). Causality 0.0 on all seeds.

---

### F-38. Spread from B-norm singular vectors of the twin: the vectors point at the real errors, but start errors grow too slowly — wide early, narrow late (D-043, 2026-11-10)

Runs: twin `.tmps/runs_hf/twin_seed{0..4}` (deterministic, fit [0,7750)); probe `src/probes/eval_hsv_spread.py` ->
`.tmps/eval_hf/hsv/spread/` (`summary.txt`, `hsv_summary.txt`, `hf_fan.png`, `hsv_diag.png`). B_x from the smooth part of
the 1-step field change (ℓ 5.7-6.7 cells), eye sizes measured (B-fix a), n = 8 SVs at a* = 16, chunk-16 members, 32
members, α by held-out CRPS. Design record `memory/hsv_spread_design.md`. % of signal size, h1/h4/h8/h16/h64:

| family | spread | RMSE of the members' mean | spread/error |
|---|---|---|---|
| stationary | 0.1/0.1/0.1/0.2/0.2 | 0.4/0.4/0.4/0.4/0.5 | 0.28/0.37/0.37/0.41/0.45 |
| cyclic | 4.5/7.0/9.5/13.4/15.1 | 3.0/4.2/5.6/7.5/15.1 | 1.80/1.71/1.74/1.82/1.13 |
| chaotic | 16.0/24.9/24.3/26.5/29.9 | 3.5/13.2/25.1/28.8/45.5 | 3.96/2.01/1.12/1.00/0.65 |
| noise | 3.6/6.4/8.0/10.5/11.9 | 2.3/3.6/6.3/8.2/16.3 | 1.76/1.91/1.41/1.48/0.80 |

1. **The singular vectors are where the errors come from:** 49-58 % of the real lead-16 error lies in the span of the 8
   evolved patterns (chance 15-21 %); start patterns load 53-79 % on chaotic channels (chance 26-40 %), stationary ~0
   after B-fix (a) (rule std 0.66-2.49 -> measured 0-0.03). The family ordering of the spread emerges by itself.
2. **α = 1 on 4/5 seeds (1.78 on seed 4):** the best start size is one step of the field's own smooth change.
3. **Wrong shape across leads:** the singular vectors grow only ~1.4-2.3x by lead 16 (σ_1), while the real error grows
   ~8x (chaotic 3.5 -> 28.8 %). One α must then serve all leads: chaotic 4x too wide at h1, honest at h8-h16, 0.65 at
   h64; cyclic too wide at every lead; stationary too narrow (its error is noise the start cannot carry).
4. **Cost to the best estimate:** the members' mean is worse than the twin's direct forecast (chaotic h8 25.1 vs 19.1,
   cyclic h64 15.1 vs 8.9): large ± perturbations do not cancel through the nonlinear forecaster, plus chunk-16 feedback.
5. Reading (Q1 measurement): most of the real error growth is NOT start errors amplified by the emulator's dynamics but
   the emulator's own error accumulating (ε, Q_z, excluded in this step). Per-launch spread vs error rank corr at h16:
   stationary +0.24, cyclic +0.40, chaotic +0.44, noise +0.20.

---

### F-39. Per-eye flow forecaster: one eye's own history gives a family-ordered, mostly honest spread; too wide at short lead and on cyclic eyes (D-044, 2026-11-10)

Run `.tmps/runs_ef/flow_seed0` (`launch_flow.sh`; observer `obs_t8000_l2rw_seed0`, 43 live eyes, one shared network,
376k params, 20k steps, best held-out checkpoint step 18000). Eval `.tmps/eval_ef/flow_seed0/` (`summary.txt`,
`flow_summary.txt`, `hf_fan.png`, `hf_eval.png`, `flow_prob.png`). Validation [8000,10000), 1937 launches, 32 members.
% of signal size, h1/h4/h8/h16/h64:

| family | spread | RMSE of the members' mean | spread/error |
|---|---|---|---|
| stationary | 0.4/0.4/0.4/0.4/0.5 | 0.4/0.4/0.4/0.5/0.5 | 0.99/1.00/1.00/0.98/1.00 |
| cyclic | 3.9/4.6/4.8/4.9/6.2 | 3.4/3.9/4.0/4.0/4.2 | 1.34/1.40/1.46/1.41/1.64 |
| chaotic | 6.8/15.0/25.5/30.5/44.6 | 4.8/12.5/22.6/28.7/46.1 | 1.43/1.20/1.12/1.08/0.97 |
| noise | 2.3/4.6/6.6/7.6/9.6 | 1.9/5.1/7.3/9.0/10.7 | 1.23/0.91/0.89/0.84/0.89 |

1. **No memorization:** training and held-out flow loss stay together to the end (0.417 / 0.415); sharing one network
   over 43 eyes gives 320k windows.
2. **The spread comes from the history alone and follows the family** (the model never sees eye or family): stationary
   0.4 %, cyclic ~5 %, noise ~8 %, chaotic growing 7 -> 45 %. Members are coherent scenarios (roughness 0.98-1.15;
   chaotic members keep the oscillation and drift out of phase in `hf_fan.png`). Per launch, at h16, wider fan <->
   larger error: rank corr stationary +0.52, cyclic +0.48, chaotic +0.58, noise +0.15.
3. **Calibration (spread/error, rank histograms):** stationary honest at every lead (flat ranks); chaotic honest from
   h8 on (flat ranks at h16/h64), too wide at h1-h4 (hump); cyclic too wide at every lead (hump, 1.3-1.6); noise (3
   eyes) too narrow beyond h4 and biased: the truth is above all members ~3x more often than chance at h16/h64.
4. **Probability of the truth** (exact flow density, 243 launches x 43 eyes, nats per lead, z units): flow vs the
   members' own diagonal Gaussian -- stationary +1.00 vs +1.07, cyclic -1.55 vs -1.17, chaotic -1.20 vs +0.82, noise
   -1.44 vs +0.56. Modelling the 64 leads JOINTLY is what makes the chaotic/noise futures probable.
5. Causality 0 (window ends at t). Reading (hypothesis, untested): the over-wide fans are where the target is tiny
   next to the N(0,1) noise it starts from (lead 1, cyclic increments) -- the flow must shrink the noise ~20-50x and
   stops short. A per-lead scale of the target (y_a / σ_a, σ_a = training RMS of the a-step increment) would test it.

---

### F-40. Per-lead target scale fixes the over-wide fans (5 seeds); the chaotic joint density gets worse and members get rougher (D-044 step 2, 2026-11-10)

Runs `.tmps/runs_ef/flowsc_seed{0..4}` (`target_scale=history_lead`) and reference `flow_seed{0..4}` (`none`), launcher
`launch_5seeds.sh`; observers `obs_t8000_l2rw_seed{0..4}` (43/49/52/38/42 live eyes: 41 stationary, 83 cyclic, 77
chaotic, 23 noise). Eval `.tmps/eval_ef/flowsc/` and `.tmps/eval_ef/flow/` (`summary.txt`, `flow_summary.txt`,
`hf_fan.png`, `flow_prob.png`, `prob.npz`). Every run: training ≈ held-out flow loss (no memorization), causality 0.
5-seed means, spread/error h1/h4/h16/h64 (scaled | reference):

| family | scaled | reference | RMSE % h1/h16/h64 scaled \| ref | NLL nats/lead scaled \| ref | roughness |
|---|---|---|---|---|---|
| stationary | 1.00/1.02/1.04/1.22 | 1.00/1.00/0.99/1.02 | 0.4/0.5/0.5 \| 0.4/0.4/0.4 | +0.82 \| +0.83 | 1.09 \| 0.99 |
| cyclic | 1.03/1.03/1.02/1.14 | 1.32/1.27/1.26/1.42 | 2.9/5.5/7.4 \| 3.2/4.8/5.2 | −1.47 \| −1.47 | 1.14 \| 1.10 |
| chaotic | 1.16/1.12/1.02/0.98 | 1.38/1.11/1.00/0.92 | 3.7/29.1/42.1 \| 4.8/28.9/41.9 | −0.94 \| −1.19 | 1.17 \| 1.07 |
| noise | 1.00/0.98/0.95/1.05 | 1.13/0.99/0.93/0.98 | 2.8/10.3/13.6 \| 3.0/10.6/13.3 | −0.98 \| −0.99 | 1.16 \| 1.08 |

1. **The F-39 hypothesis holds:** with the target at size ~1 for every lead (g_a 1.0 at h1 -> 17 at h64), the short-lead
   and cyclic over-dispersion is gone. Rank histograms nearly flat at h1 and h16 for all families (reference: cyclic and
   chaotic humps at h1, cyclic hump at every lead). Per-launch spread vs error at h16: rank corr stationary +0.42,
   cyclic +0.52, chaotic +0.57, noise +0.32.
2. **Accuracy of the members' mean:** better at short lead (chaotic h1 3.7 vs 4.8 %, cyclic h1 2.9 vs 3.2 %), worse for
   cyclic at long lead (h64 7.4 vs 5.2 %); chaotic/noise long lead unchanged.
3. **Costs:** members rougher in every family (member step / true step 1.09-1.17 vs 0.99-1.10); stationary too wide at
   h64 (1.22, hump at rank ~15 in `flow_prob.png`); chaotic joint NLL worse by 0.24 nats/lead (−0.94 vs −1.19 on all 5
   seeds), the other families equal. Reading (untested): the flow's small errors in scaled units are multiplied by
   g_a (up to 17) on the way back, which adds lead-to-lead jitter; the truth is smooth, so the JOINT density drops
   although each lead's marginal is better calibrated.
4. Remaining: chaotic and noise slightly too narrow in the tails at h64 (rank 0 / 32 bins ~1.2-1.3).

---

### F-41. The twin's one-step error is Gaussian, joint across eyes (~10 noises), and two noises in one: white observation noise + propagating error amplified on chaotic eyes (T1, 2026-11-12)

Probe `src/probes/one_step_residual.py` on `twin_seed{0..4}`, validation -> `.tmps/eval_hf/one_step/` (`summary.txt`,
`one_step.png`). Test of the user's H2 (compressed uncertainty = Gaussian noise per real step), design record
`memory/conditional_forecast_design.md`. Medians over eyes (5 seeds):

| family | lead-1 RMS % size | error / true step | acf lag 1 | excess kurtosis | mse(a)/(a mse1) h4/h16/h64 |
|---|---|---|---|---|---|
| stationary | 0.30 | 0.71 | -0.04 | -0.02 | 0.25/0.07/0.02 |
| cyclic | 2.54 | 0.69 | -0.31 | -0.01 | 0.36/0.39/0.15 |
| chaotic | 2.74 | 0.32 | -0.06 | +0.12 | 1.83/4.55/2.30 |
| noise | 2.13 | 0.72 | -0.30 | +0.01 | 0.42/0.51/0.28 |

1. Gaussian in every family. 2. Stationary error = non-propagating white noise (flat in lead). 3. Cyclic/noise lag-1
-0.3 = white observation noise on the reported state. 4. Chaotic error grows ~4.5x beyond a random walk by h16. 5.
Participation ratio 9.6-13.3 for K = 38-52: the error lives in ~10 joint directions. 6. |error| lag-1 +0.10-0.13: mild
state-dependent size. Reading: H2 holds at one step as a STATE-SPACE model (process noise that propagates + white
observation noise that does not), joint across eyes.

---

### F-42. Prior-centred flow, step 1 (one 64-lead window, diagonal Gaussian start): cross-fitting works; the flow is ~15 % too narrow, has rough members, and a plain JOINT Gaussian of the out-of-fold errors beats it in probability (D-045, 2026-11-12)

Runs: fold models `.tmps/runs_hf/fold{0..3}_seed{0..4}` (`launch_folds.sh`), flows `.tmps/runs_pf/pf_seed{0..4}`
(`launch_pf.sh`); eval `.tmps/eval_pf/pf/` (`summary.txt`, `flow_summary.txt`, `hf_fan.png`, `hf_eval.png`,
`flow_prob.png`). Validation [8000,10000), 1937 launches/seed, 32 members. Best held-out checkpoints at steps
1500-6500 of 20000 (held-out loss stops improving early).

1. **Cross-fitting closes the generalization gap:** validation RMSE of the full twin / out-of-fold RMSE of the fold
   models, h1/h4/h8/h16/h32/h64: stationary 1.03/1.02/1.00/1.00/0.99/1.00, cyclic 1.00/0.98/0.97/0.97/0.94/0.93,
   chaotic 0.97/0.89/0.85/0.90/0.90/0.93, noise 1.00/0.97/0.93/0.94/0.93/0.94 (in-sample was up to 1.96). The
   Gaussian prior N(F(Z), diag σ²) built from it is honest: spread/error 0.98-1.19 in every family and lead.
2. **The flow, % of signal size, h1/h4/h8/h16/h64:**

| family | spread | RMSE of the members' mean | spread/error | roughness |
|---|---|---|---|---|
| stationary | 0.4/0.4/0.5/0.5/0.5 | 0.4/0.4/0.4/0.4/0.4 | 1.05/1.06/1.11/1.11/1.12 | 1.21 |
| cyclic | 2.6/3.3/4.5/6.1/7.6 | 3.0/3.9/5.2/7.2/8.8 | 0.85/0.84/0.86/0.86/0.89 | 1.49 |
| chaotic | 2.9/8.8/20.1/28.0/37.4 | 3.5/10.2/20.8/29.6/44.1 | 0.80/0.83/0.93/0.91/0.85 | 2.58 |
| noise | 2.0/2.7/5.1/7.1/11.0 | 2.4/3.3/5.5/8.2/13.3 | 0.84/0.81/0.89/0.86/0.84 | 2.19 |

   The flow SHRINKS the honest prior by ~15 % (U-shaped rank histograms at h1/h16/h64), members are jagged (chaotic
   members step 2.6x the system), the members' mean ≈ the twin (chaotic h16 29.6 vs 28.8). Per launch, wider fan <->
   larger error (h16 rank corr stationary +0.42, cyclic +0.51, chaotic +0.49, noise +0.32). Causality 0.
3. **Probability of the true 64-lead future (nats per number, every 8th validation launch), seeds 0-4:**
   diagonal Gaussian prior -0.28/-0.59/-0.18/-0.40/-0.16; flow +1.18/+0.77/+1.17/+1.02/+1.04; JOINT Gaussian
   N(F(Z), Σ), Σ = covariance of the out-of-fold departures over all 64 leads x K eyes (shrinkage to the diagonal
   chosen on held-out, λ = 0.01, edge of the grid) +1.41/+1.06/+1.47/+1.44/+1.23 (script `joint_gauss.py` in the job
   tmp, not kept). The flow's whole gain over the diagonal prior is CORRELATION across leads and eyes, and it captures
   less of it than a static joint Gaussian; no non-Gaussian gain is shown.
4. Reading: a ~2000-2700-dim joint target learned from ~7000 heavily overlapping launches per seed -> the flow
   underfits the joint structure (held-out stops improving early), and the imperfect velocity regression contracts
   the samples.

---

### F-43. Prior-centred flow, step 2 (JOINT Gaussian source): members become coherent, but the joint Gaussian ALONE stays the best distribution; the flow shrinks it ~15 % and lowers log p on every launch (D-045 step 2, 2026-11-12)

Runs `.tmps/runs_pf/pfj_seed{0..4}` (`launch_pf_joint.sh`), eval `.tmps/eval_pf/pfj/` (`summary.txt`,
`flow_summary.txt`, `hf_fan.png`, `hf_eval.png`, `flow_prob.png`). Shrinkage λ 3e-4 (seeds 0/2/3) / 1e-3 (1/4);
best held-out checkpoints at steps 1500-3500 of 20000. % of signal size, h1/h4/h8/h16/h64:

| family | spread | RMSE of the members' mean | spread/error | roughness |
|---|---|---|---|---|
| stationary | 0.3/0.3/0.4/0.4/0.4 | 0.4/0.4/0.4/0.4/0.4 | 0.86/0.86/0.87/0.86/0.84 | 0.83 |
| cyclic | 2.6/3.3/4.4/6.0/7.9 | 3.0/3.9/5.3/7.4/8.9 | 0.85/0.85/0.85/0.84/0.92 | 0.94 |
| chaotic | 2.7/9.3/18.9/25.8/37.5 | 3.4/9.8/19.5/28.1/42.9 | 0.79/0.94/0.98/0.92/0.88 | 0.92 |
| noise | 2.0/2.9/4.8/6.9/11.3 | 2.4/3.3/5.3/8.0/13.5 | 0.84/0.88/0.91/0.87/0.86 | 0.91 |

1. **Coherent members:** roughness 0.83-0.94 (step 1: 1.21-2.58); the joint source alone 0.97-1.08.
2. **The source alone is the honest one:** spread/error stationary 0.98-1.01, cyclic 0.99-1.10, chaotic 1.03-1.19,
   noise 1.00-1.11. The flow shrinks it by ~15 % again (U-shaped rank histograms at h1 and h64; chaotic h16 mixed: a
   hump in the middle plus too many truths below every member).
3. **Probability of the true 64-lead future, nats per number, seeds 0-4:** joint source alone
   +1.69/+1.26/+1.65/+1.79/+1.36; flow +1.57/+1.19/+1.52/+1.68/+1.24 -> the flow is LESS probable on 100 % of launches,
   by a near-constant ~0.1 nats per number (points parallel to the diagonal in `flow_prob.png`): a uniform contraction,
   not launch-specific information.
4. Accuracy: members' mean chaotic h16/h64 28.1/42.9 (twin 28.8/44.1): a small gain. Per launch, wider fan <-> larger
   error at h16: rank corr stationary +0.42, cyclic +0.53, chaotic +0.48, noise +0.32 (the source alone has the same
   width at every launch).
5. Reading: with ~7000 overlapping out-of-fold launches per seed, the departure from the twin's prediction is close to
   ONE fixed joint Gaussian; the flow finds no learnable non-Gaussian structure that survives held-out, and its
   imperfect (early-stopped) velocity contracts the samples. What it does carry is a per-launch width signal (point 4)
   that a fixed Gaussian cannot have -- untested whether a cheaper model (state-dependent scale) gets it without the
   contraction.

---

### F-44. H4 first measurement: scenarios from different SIGHT lengths of the twin are a quality ladder, not alternative futures — far too narrow; and the full history is out-of-distribution for cyclic/noise eyes (2026-11-12)

Probe `src/probes/sight_scenarios.py` on `twin_seed{0..4}`, validation (1937 launches/seed) -> `.tmps/eval_hf/sight/`
(`summary.txt`, `sight.png`, `sight_fan.png`). Scenario j = the twin reading only the last L_j steps,
L ∈ {32, 48, 64, 96, 128, 192, 256, 512, 1024, 2048, full} (11 scenarios; every sight >= 32 was scored in training).
User idea H4, design record `memory/conditional_forecast_design.md` §9.

1. **Longer sight = better, almost monotonically** (RMSE % of size at h16, sight 32 -> 2048): stationary 0.44 -> 0.41,
   cyclic 10.05 -> 5.98, chaotic 33.0 -> 28.2, noise 9.16 -> 6.62. The scenarios are nested views with less
   information, not equally plausible alternatives.
2. **The full history is worse than sight 2048 on cyclic and noise eyes** (cyclic h16/h32/h64 full 7.44/9.92/8.87 vs
   2048 5.98/7.50/7.71; noise 7.13/9.99/12.25 vs 6.62/9.17/11.72; chaotic and stationary: full ≈ best). Validation
   histories are 8000-10000 steps, longer than any training history (<= 7750): attention lags never trained.
   (Bears on every module-2 run read with full sight, not only H4.)
3. **Far too narrow:** scenario spread / error of their equal-weight mean, h1/h4/h8/h16/h32/h64: stationary
   0.10/0.14/0.18/0.22/0.27/0.28, cyclic 0.16/0.37/0.51/0.64/0.76/0.67, chaotic 0.28/0.46/0.47/0.49/0.51/0.47, noise
   0.15/0.36/0.46/0.54/0.62/0.58. Rank histograms: the truth lies outside all 11 scenarios most of the time (edge
   bins 2.5-5x uniform).
4. **Weak per-launch signal:** spread vs error at h16, median rank corr over eyes: chaotic +0.30, noise +0.13, cyclic
   +0.04, stationary +0.01 (the prior-centred flow, F-43: +0.32..+0.53).
5. Fans: scenarios of one launch are coherent, share the phase, differ mostly in amplitude; none reaches the large
   chaotic extreme near step 8440.
6. Accuracy of the scenarios' equal-weight mean ≈ the full-sight twin (chaotic h16 27.9 vs 27.6), better on cyclic
   (6.19 vs 7.44, because of point 2).
Reading: nested sight lengths share most of their information, so their disagreement measures "how much does extra
history change the answer", not "which futures are possible". As the scenario set of H4 they cover at most ~half of
the real error (chaotic) and carry little launch-specific signal.

---

### F-45. H4 attention-MASK scenarios collapse: any 256-step past block (+ the last 64 steps) gives nearly the same forecast as the whole window; mask training is a mild regularizer (D-046, 2026-11-12)

Runs `.tmps/runs_hf/mask_seed{0..4}` (`launch_mask.sh`: twin recipe + random block masks), probe
`src/probes/mask_scenarios.py` -> `.tmps/eval_hf/mask/` (`summary.txt`, `mask.png`, `mask_fan.png`). Validation, 1937
launches/seed, window 2048 = 8 blocks of 256, last 64 steps always read. % of signal size, h1/h4/h8/h16/h32/h64.

1. **Scenarios barely differ.** Spread / error of the 8 scenarios' mean: LOO stationary 0.01-0.02, cyclic 0.01-0.06,
   chaotic 0.02-0.04, noise 0.01-0.05; SINGLE stationary 0.02-0.05, cyclic 0.03-0.12, chaotic 0.05-0.09, noise
   0.02-0.11. The truth lies outside all 8 scenarios almost always (edge bins ~4x uniform). Per-launch spread vs error
   at h16: chaotic +0.22/+0.23 (LOO/SINGLE), others <= +0.11.
2. **One past block is (almost) as good as the whole window:** SINGLE best/worst at h16: cyclic 5.84/5.89 vs whole
   5.91; chaotic 28.06/28.33 vs 27.74; noise 6.65/6.74 vs 6.59 (the plain twin with sight 64 had cyclic 7.93, F-44: the
   long past does help, but ANY 256-step piece of it carries that help).
3. **Mask training slightly improves the whole-window forecast** (mask vs plain twin, same 2048 window): cyclic
   h32/h64 7.20/7.18 vs 7.50/7.71, chaotic h32/h64 36.01/41.47 vs 37.66/42.71, noise h64 11.21 vs 11.72; h1-h16 equal
   within ~0.4 (chaotic h8 20.33 vs 19.28 is the one loss).
4. Fans: all 16 scenarios lie on the whole-window forecast in every family; none reaches the chaotic extreme near 8440.
Reading: on this testbed the past is REDUNDANT -- a stationary generator, so every 256-step piece holds the same
information about the dynamics and the current state sits in the last 64 steps. The disagreement between attention
scenarios measures what the evidence leaves undecided about the forecast (epistemic), which is ~0 here; the real error
is what the history cannot tell (unpredictable chaos, noise), which no choice of attention can produce. For H4 on this
testbed the noising step would have to supply ~all of the width -> it reduces to a Gaussian around ~one prediction
(F-43). Attention scenarios could matter where the evidence is NOT redundant (non-stationary records, regime changes,
rare events seen once).

### F-46. Flow-matching decoder, step 1 (lead 1, seed 0): sharper and better-scored than the linear-Gaussian chain on the same latent members, slightly too wide, weak per-launch spread signal (D-048, 2026-11-12)

Runs `.tmps/runs_fd/fd_seed0` (cond: sample, default) and `fdtrue_seed0` (cond: true); eval `.tmps/eval_fd/<run>/`
(`summary.txt`, `metrics.json`, `scores.png`, `snapshot.png`). 2000 validation launches, M = 32, field units, obs
noise 0.05. Latent prior honest: out-of-fold lead-1 departure RMS 0.161 (z units) vs the twin's validation RMS 0.163.

| lead 1, vs observed x(t+1) | RMSE | CRPS | spread/RMSE | corr(spread, error) over launches |
|---|---|---|---|---|
| flow decoder (cond: sample) | **0.0581** | **0.0314** | 1.09 | +0.12 |
| linear D(z~) + iid residual | 0.0652 | 0.0337 | 1.02 | +0.01 |
| linear D(zhat), deterministic | 0.0642 | | | |
| linear D(z true) = decoding ceiling | 0.0509 | | | |
| persistence x(t) | 0.1099 | | | |

- With the true z the linear decoder is already at the noise floor (training residual 0.0508 vs obs noise 0.05): given
  a correct latent state there is almost nothing left that is non-linear. The whole gain is in how the latent ERROR
  becomes a field error.
- Where the gain lives: the error spectrum of the flow mean is about half the linear chain's at wavenumbers 1-8 and equal
  above ~10 (white observation noise). The snapshot shows a chaotic eddy that the linear chain puts at the wrong spot
  (|error| 0.6), while the flow nearly removes it. Caveat: the flow also reads the launch field x(t), which the
  linear chain does not, so part of the gain may be x(t) information rather than non-linearity. Not separated yet: a linear
  baseline on [z~, x(t)] is needed.
- Members: physical-looking fields carrying the observation-noise texture. Member spectrum = truth spectrum at every scale.
  Spread spectrum ≈ error spectrum at every scale (the spread has the right scale structure).
- Calibration: rank histogram hump-shaped (edges 0.68 of flat), so the flow is ~9 % too wide; the linear-Gaussian chain
  is flat (1.02).
- Per-launch signal: weak (+0.12), but present where the linear chain has none (+0.01).
- cond: true (decoder trained on the true z): mean RMSE 0.0610, CRPS 0.0325, spread/RMSE 1.08, corr +0.01, so it is
  worse than cond: sample on every score. Given the true z it decodes to 0.0546 (8 members; the ceiling is 0.0509).
  Training on the whole Gaussian latent distribution, paired with real outcomes, is what carries the gain (H5 as corrected by the user).
- "flow | z true" in the cond: sample run (0.0612) is a mean of 8 members, so it carries extra sampling noise
  (~0.063²/8). It is not comparable to the 32-member rows.

### F-47. Pure-noise flow decoder (z~ only) ignores the latent state: realistic members at random x-positions, climatological mean (D-049, 2026-11-13)

Run `.tmps/runs_fd/fdnoise_seed0`, eval `.tmps/eval_fd/fdnoise_seed0/` (`scores.png`, `snapshot.png`). Lead 1, seed 0,
2000 validation launches, M = 32, field units.

| lead 1, vs observed x(t+1) | RMSE | CRPS | spread/RMSE |
|---|---|---|---|
| flow, source noise, z~ only | 0.503 | 0.241 | 0.98 |
| flow, source noise, true z | 0.526 | | |
| linear D(z~) + iid residual | 0.065 | 0.034 | 1.02 |

- Members are realistic fields (spectrum = truth at every wavenumber; eddies, fronts, the y-banded jet all present), but
  the eddies sit at RANDOM x-positions: the member mean is zonally uniform (a climatology) and the error is the eddies.
  Conditioning on the TRUE z is no better -> the flow does not use z for "where". Calibration looks fine only because a
  climatology is calibrated; spread-error corr +0.88 is just "more eddies, more error".
- Cause (structural, not training): the velocity net is x-translation equivariant -- circular convolutions in x, and
  z~ enters only by FiLM (one scale/shift per channel, the same at every cell). Checked numerically: rolling the input by
  8 or 16 cells rolls the velocity by the same amount to 5e-7 (exact for shifts that are multiples of 4, the pooling
  factor; so position is known only mod 4 cells). With a pure-noise source nothing
  in the input fixes an x-position, so the output distribution is x-shift invariant whatever z says. y is not
  symmetric (replicate padding), which is why the y-structure is right. In D-048 the launch field x(t) supplied the
  positions -- so F-46's gain was carried by x(t) for "where".
- Consequence: z must enter SPATIALLY (a learned map z -> feature grid, or coordinate channels) for a z-only decoder.

### F-48. Pure-noise flow decoder with z~ as a learned SPATIAL map beats the linear decoder from z~ alone; x(t) was not the source of F-46's gain (D-050, 2026-11-13)

Run `.tmps/runs_fd/fdzmap_seed0`, eval `.tmps/eval_fd/fdzmap_seed0/`. Lead 1, seed 0, 2000 validation launches,
M = 32, field units, same latent members for both decoders.

| lead 1, vs observed x(t+1) | RMSE | CRPS | spread/RMSE | corr(spread, error) |
|---|---|---|---|---|
| flow, pure noise, z~ spatial map (zmap 32) | **0.0593** | **0.0320** | 1.18 | +0.16 |
| linear D(z~) + iid residual | 0.0652 | 0.0337 | 1.02 | +0.01 |
| (F-46 flow from noised x(t), reads x(t)) | 0.0581 | 0.0314 | 1.09 | +0.12 |
| linear D(z true), ceiling | 0.0509 | | | |

- Eddies now sit where the truth has them (snapshot). The gain is again at large scales: the error spectrum of the flow
  mean is ~0.6x the linear chain's at k 1-8, equal above ~10 (white obs noise). Snapshot: the NE eddy's SSH error
  ~0.25 vs ~0.5 for the linear chain; SST is at the noise floor for both.
- Answers the F-46 caveat: with NO access to x(t) the flow reaches 0.0593, within 0.0012 of the x(t)-reading flow ->
  the gain is non-linear decoding of the latent state, not launch-field information.
- Too wide: dome-shaped rank histogram, spread/RMSE 1.18; the spread spectrum sits above the error spectrum at k > 10
  (the members' small-scale noise is a bit too strong). Per-launch spread signal weak (+0.16).
- Flow given the TRUE z: 0.0622, worse than the linear ceiling 0.0509 -- it was trained on noisy z~ (cond: sample), so
  it decodes a z as "z with forecast error around it", not as an exact state.
- **Seeds 0-4** (`fdzmap_seed{0..4}`, cross-seed figure `.tmps/eval_fd/fdzmap_seeds.png`): the flow wins on EVERY seed.

  | seed | 0 | 1 | 2 | 3 | 4 | mean |
  |---|---|---|---|---|---|---|
  | RMSE flow | 0.0593 | 0.0618 | 0.0586 | 0.0635 | 0.0603 | **0.0607** |
  | RMSE linear | 0.0652 | 0.0650 | 0.0641 | 0.0679 | 0.0648 | 0.0654 |
  | CRPS flow / linear | .0320/.0337 | .0327/.0334 | .0319/.0335 | .0333/.0342 | .0324/.0337 | |
  | spread/RMSE flow | 1.18 | 1.25 | 1.22 | 1.26 | 1.21 | |

  RMSE gain 0.0047 +- 0.0010 (7 %), CRPS gain 0.0012 (smaller: over-dispersion eats part of it; seeds 1, 3 only
  ~0.0008). Error power flow/linear = 0.5-0.85 at k 1-8 on every seed, 1.0 above k ~ 10. Over-dispersion (1.18-1.26)
  is systematic, not a seed accident; the linear chain is calibrated (1.00-1.03).

### F-49. At lead 1 the latent forecast error is Gaussian in EVERY family: no ramp, no uniform (D-051 step A, 2026-11-13)

Seed 0, lead 1, prior fitted on 7703 out-of-fold launches, read on 2000 validation launches against the true z(t+1);
eval `.tmps/eval_fp/seed0/` (`summary.txt`, `pit.png`, `shapes.png`, `cyclic_band.png`). Marginal fair CRPS, canonical
z units (M = 256), family prior vs Gaussian: stationary 0.3784 vs 0.3784, cyclic 0.0382 vs 0.0379 (+0.8 %), chaotic
0.0386 vs 0.0380 (+1.5 %), noise equal; all 43 channels +0.4 % (worse).

- Cyclic: ML drives the reach scale κ to 0 on all 16 channels (no plateau ahead). Errors aligned to the direction of
  travel have mean -0.008 σ and skewness -0.02, symmetric and Gaussian near the crest, between, and mid-cycle alike.
  The forced Φ-ramp asymmetry (σ_b 1.4σ behind, σ_t 0.85σ ahead) is the best fit the shape allows, and it is slightly
  wrong. Why: at lead 1 the forecaster already knows the phase; the band of ch 0 (period 296) is ~0.04 wide on a cycle of
  amplitude 1.5. The error is measurement-like noise, not phase uncertainty; the cycle moves only ~0.6 σ per step.
- Chaotic: errors are peaked (Gaussian); the uniform window puts too little mass at ẑ and none in the tails (PIT
  hump-shaped, too wide in the middle, ~0.65-0.75 at the edges).
- Reading: the family shapes describe the error once the forecast has LOST information (phase drift, chaotic
  divergence), which needs lead time; at lead 1 nothing has been lost yet. The shapes must be tested at longer leads.

### F-50. A launch-conditioned network sharpens p(z(t+1)) — via the chaotic CENTRE, not via the family shape (D-052, 2026-11-14)

Seed 0, lead 1, 2000 validation launches; `.tmps/eval_fn/seed0/` (`summary.txt`, `pit.png`, `bands.png`,
`spread_error.png`). CRPS, canonical z units:

| family | fixed Gaussian | network, Gaussian | network, family shape |
|---|---|---|---|
| stationary (7) | 0.3783 | 0.3783 | 0.3784 |
| cyclic (16) | 0.0379 | 0.0360 | 0.0363 |
| chaotic (17) | 0.0380 | **0.0287** | 0.0289 |
| noise (3) | 0.0218 | 0.0218 | 0.0218 |
| all 43 | 0.0922 | 0.0878 | 0.0881 |

- The family SHAPE adds nothing at lead 1 (family net +0.3 % vs Gaussian net, every family): consistent with F-49.
  The chaotic uniform even bends the PIT (dips near 0.15 / 0.85); the Gaussian net's PIT is flat in every family.
- The gain is the per-launch conditioning, and for chaotic channels it is mostly the CENTRE: the network's median has
  RMSE 0.753 σ vs ẑ's 0.967 σ (-22 %), and a Gaussian at that centre with a fixed width already gets 0.4175 of the net's
  0.4092 (σ units) -> centre ~80 % of the gain, per-launch width the rest. It is not a damping of the forecast step
  (corr(shift, step) -0.07). So module 2's lead-1 forecast of chaotic channels is improvable from the channel's own
  last ~16 steps (delay embedding) + ẑ — a finding for module 2.
- Spread follows error only for chaotic (spread 0.37-1.08 σ over launches); cyclic, stationary, noise barely vary.
  **Correction (2026-11-14, F-51):** these spread-error numbers measured the error from ẑ, not from the network's own
  centre. Measured from each distribution's median: corr(spread, |error|) at lead 1 = cyclic +0.07, chaotic +0.31.
  (Seed-0 lead-1 CRPS unchanged after the cycle-window fix of F-51: 0.0922 / 0.0878 / 0.0881.)

### F-51. Family-shape network at leads 1-64: the network wins at every lead, the family shape still adds nothing (D-052, 2026-11-14)

Seed 0, out-of-fold priors at leads 8/32/64 (`.tmps/runs_fn/prior_lead{a}`, `make_priors.py`), eval
`.tmps/eval_fn/seed0_lead{1,8,32,64}/`. CRPS on the true z(t+a), canonical z units, 2000 validation launches.
Cycle window fixed first: a full period of past + ẑ at the target (the "last period ending at ẑ" window is empty for
leads >= the period; checked on a synthetic cycle at leads 1-64).

| lead | all: fixed Gauss / net Gauss / net family | cyclic | chaotic | RMSE of centre, cyclic (ẑ -> net) | chaotic |
|---|---|---|---|---|---|
| 1 | 0.0922 / 0.0878 / 0.0881 | -4 % | -24 % | 1.00 -> 0.97 σ | 0.97 -> 0.75 σ |
| 8 | 0.1628 / 0.1344 / 0.1347 | -11 % | -34 % | 0.97 -> 0.82 σ | 0.79 -> 0.67 σ |
| 32 | 0.2834 / 0.2492 / 0.2476 | -27 % | -15 % | 0.95 -> 0.69 σ | 0.88 -> 0.80 σ |
| 64 | 0.2963 / 0.2713 / 0.2713 | -28 % | -9 % | 0.91 -> 0.68 σ | 0.89 -> 0.85 σ |
(% = net family vs fixed Gaussian; stationary and noise ~0 at every lead.)

- Family shape vs the same network all-Gaussian: within ±1 % at every lead and family (best: chaotic lead 32, -1.1 %;
  worst: noise lead 64, +1.6 %). The shapes do not show up in the errors, even when the forecast has lost information.
- Gains come from conditioning on the launch, mostly through the CENTRE. Cyclic: the gain GROWS with lead. Module 2's
  long-lead cyclic forecast is jagged around a smooth truth (band figure, ch 0 at lead 32), and the sliding cos/sin
  fit + net cleans it (0.95 -> 0.69 σ). Chaotic: the gain SHRINKS with lead as predictability is lost (-34 % at 8 ->
  -9 % at 64), the right physics.
- Spread is honest per launch where it matters: measured from each model's own median, corr(spread, |error|) cyclic
  +0.07 / +0.15 / +0.34 / +0.39, chaotic +0.31 / +0.61 / +0.45 / +0.46 at leads 1 / 8 / 32 / 64. At lead 32 the binned
  spread-error curves of both families lie on the diagonal. Stationary and noise have no per-launch spread signal.
- Fixed Gaussian at long leads is too wide for chaotic (hump PIT): its Σ is from out-of-fold errors, ~10 % larger
  than the twin's validation error; the networks, trained on the same out-of-fold errors, are near flat.
- Reading for module 2: a small per-channel network over the channel's own recent past improves ẑ itself (cyclic at long
  leads, chaotic at short ones), so the forecaster is not using each channel's own trajectory fully.

### F-52. A launch-conditioned p(z) makes p(x) sharper and its spread honest per launch — most at long lead (D-053, 2026-11-14)

Seed 0, 2000 validation launches, M = 32, field units (obs noise 0.05). Same decoder recipe and launches; only p(z)
changes (fixed Gaussian N(ẑ, Σ_a) vs the network). The linear decoder D(z~) + iid residual is read on the same members.

| | lead 1: Gauss p(z) | lead 1: net p(z) | lead 32: Gauss p(z) | lead 32: net p(z) |
|---|---|---|---|---|
| flow RMSE | 0.0594 | 0.0586 | 0.2181 | **0.2066** |
| flow CRPS | 0.0320 | 0.0317 | 0.0681 | **0.0601** |
| flow spread/RMSE | 1.18 | 1.15 | 1.06 | 1.04 |
| flow corr(spread, error) over launches | +0.16 | +0.18 | +0.25 | **+0.58** |
| linear RMSE / CRPS | 0.0652 / 0.0337 | 0.0619 / 0.0327 | 0.2422 / 0.0774 | 0.2241 / 0.0680 |
| (persistence / linear D(ẑ)) | 0.1099 / 0.0642 | | 0.8030 / 0.2376 | |

- Lead 32: field RMSE -5 %, CRPS -12 %, and the per-launch spread now spans ~0.13-0.30 and follows the error
  (corr +0.25 -> +0.58; scatter on the diagonal) — the decoder passes the latent per-launch uncertainty to the field.
  Lead 1: small gain (-1 % CRPS), as expected from F-50 (p(z) itself gains only 4.5 % there).
- The flow beats the linear decoder under both priors at both leads (lead 32 net: 0.2066 vs 0.2241 RMSE).
- Snapshot (lead 32): the spread sits on the small eddies, where the error is; members create / drop small eddies.
- Still: rank histogram dome-shaped per cell (members too spread per cell, spread/RMSE 1.04-1.15), the F-48 issue.
- Estimated distributions (user: "give me the estimated distribution on prediction too";
  `src/probes/plot_prediction_distribution.py`, `.tmps/eval_fd/fdB_l{1,32}_net/distribution/`): latent densities per
  family (chaotic net ~3x narrower than the fixed Gaussian, truth inside; cyclic family shape visibly skewed per launch);
  field p(x) at single cells -- at the widest cell the flow's members are centred on the truth (lead 1) or skewed with
  an eddy / no-eddy tail (lead 32), where the linear members are broad and off-centre; widest cell through 150 launches:
  truth inside flow 5-95 % 90 % (lead 32), 98 % (lead 1, too wide); at lead 32 the flow band there is near-climatological.

### F-53. The exaggerated prior's shapes do reach the field, but every exaggeration costs skill; noise-uniform hurts most (D-054, 2026-11-15)

Seed 0, validation, same decoders as F-52 (not retrained).

| | latent CRPS (z), net -> exaggerated | field flow RMSE / CRPS, net -> exaggerated | linear RMSE |
|---|---|---|---|
| lead 1 | all 0.0879 -> 0.1414 (noise 0.022 -> 0.626, cyclic +45 %, stationary +9 %, chaotic =) | 0.0586 / 0.0317 -> **0.1149 / 0.0545** | 0.0619 -> 0.1273 |
| lead 32 | all 0.2492 -> 0.2987 (noise 0.170 -> 0.626, cyclic +47 %, stationary +8 %) | 0.2066 / 0.0601 -> 0.2194 / 0.0672 | 0.2241 -> 0.2528 |

- Lead 1 field RMSE doubles and passes persistence (0.1099); lead 32 loses ~11 % CRPS (still ~ the fixed-Gaussian
  decoder's 0.0681). Latent shapes look as asked (latent.png): narrow stationary, skewed cyclic flipping at the crest,
  flat noise over the whole range.
- Cyclic skew is often the WRONG way: in the lead-32 launch, ch 0 and ch 4 put their mass ahead along s while the truth
  sits behind, where the ramp has ~zero density. The sliding fit's direction of travel at the target is not a reliable
  sign of where the truth goes (consistent with F-49/F-51: errors along s are symmetric).
- The shapes DO pass through the decoder: at lead 1 the widest cell's flow p(x) gets a sharp edge and a one-sided tail;
  the linear decoder turns the uniform noise draws into huge field swings (-4..2 at that cell), the flow far less.
- Chaotic as the family network's own plateau density (user correction; first a hard window, then exactly the blue
  family-net curve with soft edges and tails -- the exaggerated curve now lies on it) instead of the network Gaussian:
  field scores unchanged in both versions (lead 1 flow 0.1149 / 0.0545; lead 32 0.2195 / 0.0672). The plateau is visible in the latent densities;
  in the field the linear members inherit its hard edges (widest lead-32 cell bounded ~0..3), the flow smooths them
  into tails and keeps the truth inside.
- Noise back on its family shape (user, the family net's Gaussian; the rest unchanged: stationary 0.5 w, cyclic
  ramp, chaotic family plateau): field flow RMSE / CRPS lead 1 0.0612 / 0.0327 (net prior 0.0586 / 0.0317), lead 32
  0.2110 / 0.0645 (net 0.2066 / 0.0601; fixed Gaussian 0.0681). Spread/RMSE 1.09 (lead 1) and 1.00 (lead 32), better
  calibrated than the net prior (1.15, 1.04); spread-error corr +0.20 / +0.60. So the noise uniform was the damage
  (lead 1 RMSE doubled); what remains (+3 % / +7 % CRPS vs the net prior) comes from the narrow stationary and the
  cyclic skew. Lead-1 widest cell: flow p(x) centred on the truth, skewed with a right tail.

### F-54. Retrained on the exaggerated prior, the decoder matches / slightly beats the network-prior decoder (D-055, 2026-11-15)

Seed 0, 2000 validation launches, members from the exaggerated prior; field units.

| flow decoder | lead 1 RMSE / CRPS | lead 32 RMSE / CRPS | spread/RMSE (1 / 32) | corr(spread, error) (1 / 32) |
|---|---|---|---|---|
| fixed-Gaussian prior (F-52) | 0.0594 / 0.0320 | 0.2181 / 0.0681 | 1.18 / 1.06 | +0.16 / +0.25 |
| network prior (F-52) | 0.0586 / 0.0317 | 0.2066 / 0.0601 | 1.15 / 1.04 | +0.18 / +0.58 |
| exaggerated prior, net-prior decoder NOT retrained (F-53) | 0.0612 / 0.0327 | 0.2110 / 0.0645 | 1.09 / 1.00 | +0.20 / +0.60 |
| **exaggerated prior, decoder retrained** | **0.0586 / 0.0316** | **0.2053 / 0.0593** | 1.13 / 1.03 | +0.15 / **+0.63** |

- Retraining recovers the whole cost of the exaggerated shapes and at lead 32 is the best so far (CRPS 0.0593,
  spread-error corr +0.63). The linear decoder on the same members is far behind (0.2277 / 0.0729) and under-dispersed
  (U-shaped rank histogram); the flow stays over-dispersed per cell (dome, the F-48 issue).
- Widest lead-32 cell through 150 launches: truth inside flow 5-95 % 85 % (slightly low); the flow median stays near the
  local mean and the truth's peaks touch the upper band edge. Lead-32 middle cell: the flow distribution sits on the
  truth, the linear one beside it.

### F-55. Seeds 0-4 confirm: the network p(z) is the big gain at lead 32; the exaggerated prior (retrained) is a small, mostly consistent extra (F-52 / F-54, 2026-11-16)

Per seed the full chain (out-of-fold priors, family networks, decoders on three priors, first_launch 320); runs
`.tmps/runs_fd/fdS{1..4}_l{1,32}_{gauss,net,dramatic}` (`launch_seeds_B.sh`), seed 0 = fdB / fdD. Figure
`.tmps/eval_fd/seeds_priors.png`. Flow decoder, field units, means over 5 seeds:

| | lead 1 RMSE / CRPS | lead 32 RMSE / CRPS | spread/RMSE (1 / 32) | corr(spread, error) (1 / 32) |
|---|---|---|---|---|
| fixed-Gaussian p(z) | 0.0607 / 0.0325 | 0.2324 / 0.0739 | 1.22 / 1.05 | +0.15 / +0.22 |
| network p(z) | 0.0596 / 0.0320 | 0.2084 / 0.0615 | 1.18 / 1.02 | +0.13 / +0.40 |
| exaggerated p(z), retrained | 0.0596 / 0.0319 | **0.2076 / 0.0610** | 1.14 / **1.00** | +0.11 / **+0.43** |

- Network vs fixed Gaussian, lead 32 CRPS per seed: -12, -25, -15, -23, -6 % (all seeds); lead 1: -0.6 to -2.8 %.
- Exaggerated vs network, lead 32 CRPS: -1.3, -1.3, -0.5, +0.3, -1.2 % (4 of 5 better, mean -0.8 %); lead 1 within
  ±0.3 %. Calibration is best with the exaggerated prior at both leads (spread/RMSE 1.14 / 1.00).
- Spread follows error at lead 32 for 4 of 5 seeds (+0.27 to +0.63); seed 3 stays at +0.27 with every prior. At lead 1 the
  per-launch spread signal is weak for all priors (+0.03 to +0.21).
- The flow beats the linear decoder on every seed, lead and prior (lead 32 means 0.2076-0.2324 vs 0.2284-0.2475).

### F-56. The kernel-aware decoder is exact from the true latent, but loses to the flow on forecasts: the flow's edge was compensating p(ẑ), and the exaggerated prior is badly overconfident (D-056, 2026-11-16)

Seeds 0-4, validation (2000 launches), M = 32, field units; means over seeds.

Reconstruction from the TRUE z (every seed): RMSE 0.0502-0.0507 (obs noise 0.05, linear ceiling 0.0509), mean σ
0.0499-0.0504, 90 % interval coverage 89.8-89.9 %, |K μ - S| / |S| ~ 5e-7. σ map flat at the noise level with bumps on
small eddies. p(x | z) is learned exactly and calibrated.

| forecast | kernel RMSE / CRPS / spread/RMSE | flow RMSE / CRPS / spread/RMSE | latent log score log p_ẑ(z_true) |
|---|---|---|---|
| lead 1 fixed Gaussian | 0.0643 / 0.0335 / 1.02 | 0.0607 / 0.0325 / 1.22 | 62.5 |
| lead 1 network | 0.0617 / 0.0326 / 1.01 | 0.0596 / 0.0320 / 1.18 | **63.5** |
| lead 1 exaggerated | 0.0675 / 0.0353 / **0.84** | 0.0596 / 0.0319 / 1.14 | **-36.6** |
| lead 32 fixed Gaussian | 0.2470 / 0.0804 / 1.07 | 0.2324 / 0.0739 / 1.05 | **12.7** |
| lead 32 network | 0.2266 / 0.0723 / 1.02 | 0.2084 / 0.0615 / 1.02 | 6.6 |
| lead 32 exaggerated | 0.2387 / 0.0812 / **0.82** | 0.2076 / 0.0610 / 1.00 | **-77.5** |

- As the theory of §17 predicts: with a faithful decoder the field forecast is only as good as p(ẑ). The kernel decoder
  is calibrated where p(ẑ) is (spread/RMSE 1.01-1.07 for Gaussian / network, against the flow's 1.18-1.22 at lead 1: no
  double counting) but loses in CRPS on every seed (lead 32 network +8 to +32 %).
- So the flow's advantage (F-52, F-55) is NOT decoding: trained on forecast draws, it learned to correct p(ẑ) (blur,
  shrink, re-centre). The exaggerated prior "won" with the flow because the flow undid the exaggeration: under the
  faithful decoder it is the worst (U-shaped rank histogram, spread/RMSE 0.82-0.84) and its latent log score is far
  below the others (-37 / -78 vs +63 / +7..13) -- narrow stationary and one-sided cyclic ramps put ~zero density
  where the truth falls.
- Network vs fixed Gaussian: the network wins CRPS at both leads, but at lead 32 its latent log score is LOWER (6.6 vs
  12.7; seed 1 -3.5): sharper, with heavier misses in the tails.
- Latent log score = the prior-dependent part of the exact field log-likelihood (Laplace split). It now ranks priors
  directly and is the honest target for improving p(ẑ).

### F-57. The independent distribution forecaster (sinh-arcsinh, channel queries) matches module 1 at long leads but trails it at short leads; module 1's lr is unstable under the log score (D-057, 2026-11-16)

Seed 0, run `.tmps/runs_df/df_seed0` (lr 1e-4, dropout 0.1, 4000 steps, best held-out NLL 0.403), eval
`.tmps/eval_df/seed0/` (`summary.txt`, `rmse_by_lead.png`, `log_score_by_lead.png`, `pit.png`, `shape_params.png`,
`densities.png`, `bands_lead{8,32}.png`). Validation targets [8000, 10000), canonical z.

Training (diagnosis, `.tmps/runs_df/diag*`, `long_*`): with module 1's lr 1e-3 the train AND held-out log score improve
for 150-400 steps, then rise to near climatology (widths inflate, |grad| 0.1 -> 10-90). Not weight decay (wd 0 the same),
not the shapes (all-Gaussian the same), not SDPA (checked exact at this batch), not cured by β-NLL 0.5 or 1. lr 1e-4
trains monotonically; lr 2e-4 peaks (0.404 at step 1750) then collapses. Dropout 0.4 stalls at ~1.0; 0.1 reaches 0.40.
Reading: curvature of the log score grows ~1/w² as cyclic widths sharpen, so a fixed step becomes too large.

| lead | RMSE median: dist. forecaster / module 1 / persistence | marginal log score / ch | joint latent log score (module-3 priors: gauss, net, exaggerated) |
|---|---|---|---|
| 1 | 0.387 / 0.291 / 0.430 | +0.72 | 45.2 (64.9, 66.1, -38.4) |
| 8 | 0.560 / 0.379 / 0.850 | -0.06 | 15.3 |
| 32 | **0.588 / 0.603** / 1.276 | -0.36 | -0.2 (12.9, 7.2, -68.1) |
| 64 | **0.624 / 0.625** / 1.344 | -0.53 | -7.4 |

- Per family: cyclic matches module 1 to lead ~15 and beats it after (lead 32 0.141 vs 0.179); chaotic is far worse at
  short leads (lead 8 0.715 vs 0.373: the median lags and smooths the fast wiggles) and slightly better past lead ~30;
  stationary worse at every lead (lead 1 0.920 vs 0.701); noise worse to lead ~25, equal after.
- Calibration (PIT): stationary flat; chaotic flat from lead 8 on, dome at lead 1 (too wide); cyclic dome growing with lead
  (too wide at 32 / 64, though its centre is best there); noise dome at lead 1.
- Learned shapes: chaotic δ = 1.72 at lead 1 (10-90 % 1.47-1.95) -- a flat middle, as the user's prior said -- falling
  below 1 (heavier tails, 0.8-0.9) past lead 5; chaotic ε spread ±0.6 over launches, median ~0. Cyclic skew small
  (|ε| median 0.06) but it does follow the cycle (bands figure: ε oscillates with the phase, ±0.1-0.15 at lead 8).
- The joint log score stays below the module-3 priors (which sit on module 1's ẑ): the short-lead centre is the gap,
  not the copula or the shape. The model is the first p(ẑ) here that never reads ẑ.
- **Addendum (2026-12-03, back to D-057, §24):** lead-8 lag measures (eval re-run, same numbers as above): median late
  by / amplitude ratio, median over channels: cyclic 0 / 1.01, noise 1 / 0.98 (on the truth, much closer than the
  Kalman D-058: 1 / 0.97, 4 / 0.95), stationary 8 / 0.62, chaotic "14" / 0.70. The chaotic bands (`bands_lead8.png`,
  ch 17) show a SMOOTHED, damped median that follows the slow drift but not the spikes; the 14-step shift is a
  best-correlation artefact of a smoothed curve on an oscillating signal, not a real 14-step delay. Module 1 (MSE)
  follows the spikes. Candidate cause (untested): under the log score the gradient on μ is (z − μ)/w², so wide chaotic
  channels get weak centre corrections next to narrow cyclic ones; β-NLL (`df.beta_nll`, untested at lr 1e-4) removes it.

### F-58. Potential-well Kalman forecaster: the median follows the truth at short leads, but one well per channel cannot carry a channel past ~a quarter period (D-058 step 1, 2026-11-17)

Seed 0. Runs `.tmps/runs_kf/kf_seed0` (reader physics, lr 1e-4; best held-out NLL 0.892 at step 1750, then drifts =
overfit), `kf_static_seed0` (constant physics, 0.959), `kf_seed0_lr3e4` (collapsed again, |grad| 30: F-57's instability).
Eval `.tmps/eval_kf/{seed0,static_seed0}/` (rmse_by_lead with D-057 dashed, bands, tendency, physics, pit, ...).
Validation, canonical z, RMSE of the forecast mean:

| lead | Kalman reader / static / D-057 / module 1 | cyclic: Kalman / module 1 | log score per ch (Kalman / D-057) | joint latent log score (Kalman; priors gauss, net) |
|---|---|---|---|---|
| 1 | **0.330** / 0.363 / 0.387 / 0.291 | 0.105 / 0.084 | **+0.741** / +0.724 | 44.4 (64.9, 66.1) |
| 8 | 0.636 / 0.651 / 0.560 / 0.379 | 0.229 / 0.107 | -0.488 / -0.056 | -2.0 |
| 32 | 0.816 / 0.831 / 0.588 / 0.603 | 0.638 / 0.179 | -0.965 / -0.362 | -20.5 (12.9, 7.2) |

- The user's wish is met at short leads: at lead 8 the cyclic and noise medians trace the truth's turns with a narrow
  band (bands_lead8). Lead 1 is the best of the new models (RMSE and log score).
- The filter does its job: stationary √r ≈ 0.75 (wiggle read as noise), cyclic ≈ 0.03, chaotic ≈ 0.01; tendency m
  sits near the long-term mean (drift √q ~1e-3). Physics: cyclic periods 60-300 steps, damping ratio ~0.13 (oscillate);
  chaotic period ~30, ratio ~1.5 (relax); stationary spread over both regimes.
- Long leads fail: cyclic error grows like a single damped sinusoid's (0.64 at lead 32 vs 0.18), noise reaches
  climatology. One 1-D well = one frequency per channel; the channels mix several periods, and a mode's phase is spread
  over several channels (module 1's docstring), which a per-channel well cannot read. Reading physics per launch gains
  little (lead 1 0.363 -> 0.330, lead 32 0.831 -> 0.816).
- Proposed next (to the user): COUPLED wells, U = ½ (y - m)ᵀ 𝐊 (y - m) over all channels (normal modes = several periods
  per channel, phase shared across channels), still linear = exact Kalman (state 129).
- **Addendum (2026-11-17, user: "the median is slower than truth for chaotic signal", bands_lead8):** the chaotic median
  is not lower in frequency (mean period truth 44 -> median 41 on ch 17) but a DELAYED, SHRUNK copy of the present.
  The filter is on time: ŷ_t matches z_t with no shift and v̂ ≈ the true velocity (ratio 0.97-1.07). The delay comes
  from the forecast propagation. Chaotic ch 17 (the bands channel), validation:

  | lead | median late by (steps, best-correlation shift) | std median / std truth | e^(-0.055 a) |
  |---|---|---|---|
  | 1 | 0 | 0.99 | 0.95 |
  | 4 | 3 | 0.84 | 0.80 |
  | 8 | 7 | 0.62 | 0.64 |
  | 16 | 14 | 0.40 | 0.41 |

  All 17 chaotic channels at lead 8: late by 5-8 steps, amplitude 0.39-0.92. Mechanism: the learned well is overdamped
  (ch 17: period 32, γ 0.75, ζ 1.9, σ 0.24; eigen-rates -0.69 and -0.055 per step) -> the velocity is forgotten in
  ~1.4 steps, so the median moves with the launch's motion ~1 step and then relaxes toward m at 0.055 / step: late by
  ≈ a - 1 and shrunk by e^(-0.055 a), matching the measured ratios. Reading: a chaotic channel's next turn is not set
  by its own (y, v); a confident underdamped swing is often wrong and the log score punishes it, so training hedges
  (kill momentum, put the motion into σ and the band). Noise channels show the same effect, weaker (lead-8 median
  aligns at t+2..t+5, 27-67 % of the true 8-step change); cyclic channels are on time (t+7..t+8, 83-95 %).
  Probe scripts: session tmp only (`lag_probe.py`, `chaotic_slow.py`), not kept.

### F-59. Position-dependent friction γ e^{λ (y − m)²} is learned (cyclic λ ≈ +0.44) but does not remove the chaotic lag; a small cyclic long-lead gain only (D-059, 2026-11-17)

Seed 0. Run `.tmps/runs_kf/kf_lambda_seed0` (friction gauss, from scratch, lr 1e-4, 4000 steps; best held-out NLL 0.886
at step 1750 vs D-058's 0.892, the same plateau and mild overfit after). Eval `.tmps/eval_kf/lambda_seed0/` (D-058 dashed
on the RMSE / log-score figures); D-058 control re-evaluated with the new lag measures in `.tmps/eval_kf/seed0/`.
Validation, canonical z:

| | D-059 (λ) | D-058 (λ = 0) |
|---|---|---|
| RMSE lead 1 / 8 / 32 / 64 | 0.331 / 0.637 / 0.810 / 0.857 | 0.330 / 0.636 / 0.816 / 0.861 |
| cyclic RMSE lead 32 / 64 | 0.621 / 0.694 | 0.638 / 0.702 |
| chaotic RMSE lead 8 | 0.821 | 0.818 |
| log score / ch, lead 1 / 32 | +0.743 / −0.934 | +0.741 / −0.965 |
| lead-8 median: late by (steps) / amplitude ratio, chaotic | 7 / 0.61 | 7 / 0.58 |
| same, noise / cyclic | 4 / 0.96, 1 / 0.96 | 4 / 0.95, 1 / 0.97 |

- Learned λ (validation launches, median and 5–95 %): cyclic **+0.44** (+0.04..+0.47, at the +0.5 bound): free through
  the middle, braking at the crests, as the user intended; chaotic **−0.11** (−0.31..+0.22): the OPPOSITE (more
  friction near the tendency), damping ratio 1.47 -> 1.63 (σ 0.24 -> 0.25): the hedge is kept, if anything stronger;
  noise +0.04, stationary ≈ 0 (wide).
- The chaotic bands at lead 8 are indistinguishable from D-058's (`bands_lead8.png`).
- Reading: consistent with §21's argument -- a per-channel friction law, linear or not, leaves a 2-D state (y, v) that
  cannot time a chaotic turn, so under the log score the hedge stays optimal. The term does help the cyclic shape
  (λ at the bound: the bound may be limiting it).

### F-60. The published QG double gyre (D-060, `refsol`): 3-layer vorticity, 4 h steps over 2 years, strongly inhomogeneous, and SLOW (decorrelation ~48 days) (2026-12-03)

Probe `src/probes/qg_inspect.py` -> `.tmps/qg_inspect/` (`summary.txt`, `snapshots.png`, `mean_std_memory.png`,
`point_series.png`, `continuity.png`); array `.tmps/qg_data/refsol_zeta.npy` (float32 [4381, 3, 129, 129]).

1. **Content.** Only one field: relative vorticity `zeta` of a 3-layer QG model (run at 513², projected to 129²),
   4381 snapshots (index 0..4380). Fortran unformatted, 3 records of 129×129 float64, a[i, j] = [y, x] (orientation
   fixed from the maps: a first transposed version drew the jet north-south). No streamfunction / SSH in this group.
   2 years / 4380 intervals -> **4 h per snapshot (inferred)**. Record continuous (step change max/median 1.4).
2. **Inhomogeneous, as wanted.** Western boundary current + separated, meandering eastward jet at y ≈ 40-60 (layer 0
   temporal std up to ~250 on the jet vs ~0-20 elsewhere); two opposite gyres in the time mean; deep layers
   variable along the walls and gyre edges. Walls are not zero (|zeta| up to 78 at the wall).
3. **Scales per layer:** spatial rms of the time mean / mean temporal std = 124 / 25 (layer 0), 32 / 5.2 (layer 1),
   4.6 / 3.5 (layer 2). The time mean dominates the top layers; layer 0 is ~7x larger than layer 2.
4. **Slow at the 4 h step.** Decorrelation time (ACF < 1/e) median 289 / 295 / 337 steps (~48-56 days) for layers
   0 / 1 / 2, and 50-64 % of cells do not decorrelate within 400 steps (67 days). Interior cells move smoothly over
   months (red spectra, no clean lines); jet cells switch between levels as meanders/eddies pass. The whole record
   holds only ~15 decorrelation times.
Consequences to decide with the user (not decided here): which layers form the field; grid 129 vs regrid; time
step (4 h vs sub-sampling); the split of a short record into training / validation / truth; per-layer scaling; and
every step-based setting of the eye and the forecaster (predictability windows/leads, spectral window, forecast
leads) was calibrated on the synthetic testbed's 60-300-step dynamics and must be re-read in days.

### F-61. First QG layer-1 eyes (seed 0, elements A1–B3): every eye is a level with ONE training-time bump — the eyes split the short record in time — and the truth period is a shifted state that even PCA-16 barely decodes (2026-12-03)

Run `.tmps/runs/qg_l1_seed0` (`config/config_qg.yaml`, 8000 steps); figures `<run>/figs_qg/` (`masks_by_layer.png`,
`eyes_over_variability.png`, `eye_series.png`, `stability.png`, `summary.txt`) by `src/probes/qg_eyes.py`; reference
decode script in the session tmp (`decode_ref.py`, not kept).

1. **Training curves look healthy:** by step 1000 every eye is above the energy floor (e/e_ref 1.0–1.5), sizes on the
   ladder (10250 → 199 cells), off-diagonal corr² 0.002–0.006, batch recon error ~0.02. Eye–eye |corr| on training:
   median 0.02, max 0.06. Masks settle (IoU vs previous copy 0.992 at the end; vs final 0.906 at step 4000).
2. **But every eye is level-dominated** (amp_ratio 0.01–0.04; |mean| 1.6e4–8.2e5 vs std 5e2–8e3) and **its training
   series is flat except ONE isolated excursion, each eye at a different time** (`eye_series.png`). Masks are speckled
   single cells over layers 0–1 (layer-2 share 0.03–0.22), not regional footprints. Reading: 16 mutually uncorrelated
   readings were demanded from a training record of ~10 memories (~290 steps each), so each eye selected cells that
   cancel except during one episode — the decorrelation is satisfied by splitting TIME, a memorization of the record.
3. **Truth period: eyes drift smoothly away** from their training level; decode R² (ridge, fitted on training)
   training / truth: trained eyes 0.98/−0.97, 0.99/−1.69, 0.99/−1.74 (layers 0/1/2); untrained init masks
   0.93/−9.1, 0.95/−10.5, 0.97/−6.5; PCA-16 0.98/+0.25, 0.99/+0.15, 0.99/+0.15.
4. **The record itself is non-stationary at this length:** on the truth slice, 57–63 % of each layer's anomaly energy
   (vs the training mean) is the truth-period MEAN SHIFT. Two years ≈ 15 memories; the last 8 months sit in a
   different state. Even the variance-optimal linear basis (PCA-16) explains only 15–25 % on truth.
Open (to decide with the user): the eye failure (time-splitting, item 2) and the data limit (item 4) are separate.

### F-62. Weight tests on the QG layer-1 eye: the one-episode-per-eye pattern survives every weight change; it is made by training, not present in the record; the original synthetic weights generalize least badly (2026-12-03)

User: "test all" three weight variants of `config_qg` (seed 0, one change each): `qg_l1_worig_seed0` (original
synthetic weights slow 1 / energy 0.2 / size 0.3), `qg_l1_white03_seed0` (decorrelation 0.3), `qg_l1_slow2_seed0`
(slowness 2); reference `qg_l1_seed0` (re-matched, B2d). Probe `src/probes/qg_compare_eyes.py` (new: episode share =
share of an eye's training anomaly energy in its busiest 100-day window); figures `<run>/figs_qg/` (qg_eyes,
qg_dynamics incl. `dynamics.gif`, `eye_series_raw.png`).

| run | median amp_ratio | episode share median [min-max] | cells layer 0/1/2 | decode R² train/truth L0, L1, L2 | median |corr| |
|---|---|---|---|---|---|
| re-matched (B2d) | 0.021 | 0.91 [0.89-0.95] | 0.64/0.22/0.14 | 0.98/−0.97 0.99/−1.69 0.99/−1.74 | 0.02 |
| original weights | 0.040 | 0.90 [0.88-0.95] | 0.80/0.14/0.06 | 0.98/−0.02 0.99/−0.10 0.99/−0.02 | 0.02 |
| decorrelation 0.3 | 0.016 | 0.90 [0.87-0.94] | 0.62/0.23/0.15 | 0.98/−4.30 0.99/−5.66 0.99/−6.68 | 0.04 |
| slowness 2 | 0.022 | 0.91 [0.88-0.93] | 0.64/0.22/0.14 | 0.98/−1.21 0.99/−1.49 0.99/−1.54 | 0.06 |

References for the episode share (same record, same window): untrained init masks 0.47 [0.33-0.67], PCA-16 scores
0.32, 200 active single cells 0.47, an AR(1) with the measured 290-step memory 0.41 (5-95 % 0.30-0.55).
1. **Training makes the time-splitting** (0.90 vs 0.3-0.5 for anything untrained), and no tested weight removes it —
   not even a 3x weaker decorrelation. Every run: one wave packet (1-3 swings of ~60-100 days) per eye, packets
   staggered over training; speckled masks.
2. **Original synthetic weights generalize least badly** on the truth slice (decode R² ≈ 0, vs −1 to −7), with eyes more
   concentrated on layer 0 (0.80). Still below PCA-16 (+0.15/+0.25).
3. Late in training the energy floor and size ladder are inactive in every run (hinges satisfied by step ~1000), so
   decorrelation, slowness and coverage shape the eyes. Untested hypothesis: the per-batch COVERAGE decode rewards
   readings that act as a TIME basis (one bump per eye spans a short record's variation), together with decorrelation.
   Next single test candidates: coverage off (lambda_recon 0), or fewer eyes (K 8 ~ the number of memories).

**CORRECTION to F-61 item 4 and to the agent's reading of `.tmps/qg_inspect/field_shift.png` (2026-12-04, user asked
"you saying the dynamic changes after the red line?"): it does NOT.** Null test (session tmp `null_split.py`): the share
of the next 243 days' anomaly energy that is a mean shift against everything before is 63-67 % at a split at day 182,
64-65 % at day 243, 59-65 % at day 365 and 57-63 % at the red line (day 487) — the truth slice is not special. Window
variability (rms about the window's own mean, layer 0) 30.8 (days 0-243), 30.8 (243-487), 31.3 (487-730). So "the last
8 months sit in a different state" and "the slow oscillation stops after the line" were wrong: the flow is slow
(~48-day memory, slower wandering beyond), so ANY 8-month stretch is ~60 % "away" from the preceding mean. The PCA view
was training-fitted (it swings most inside training by construction). Gyre-mean vorticity (layer 0) is flat over the
whole record. Consequence: the trained eyes' drift at the line is the eyes MEMORIZING the 487 training days (masks tuned
so the training sums stay steady except one episode), not a change of the field. Prediction, not run: eyes trained on
[0, 1460) would start drifting at day 243.

### F-63. Time-ordered (streaming) batches remove the time-splitting: eye readings become ordinary ocean signals; but the masks never settle, eyes correlate over the whole record, and the truth decode stays negative (2026-12-04)

Run `.tmps/runs/qg_l1_stream_seed0` = `config_qg` (re-matched weights) + `batch_mode: stream` (128 snapshots one day
apart = a 128-day stretch, advancing one snapshot per step, wrapping; B3a). Figures `<run>/figs_qg/` (qg_eyes,
qg_dynamics incl. `dynamics.gif`, `eye_series_raw.png`, `stability.png`).

| | random batches (`qg_l1_seed0`) | streaming (`qg_l1_stream_seed0`) |
|---|---|---|
| episode share median [min-max] (untrained refs 0.3-0.5) | 0.91 [0.89-0.95] | **0.51 [0.28-0.75]** |
| median amp_ratio | 0.021 | 0.036 |
| cells layer 0/1/2 | 0.64/0.22/0.14 | 0.73/0.17/0.10 |
| decode R² train/truth L0, L1, L2 | 0.98/−0.97 0.99/−1.69 0.99/−1.74 | 0.81/−1.43 0.82/−1.86 0.84/−1.39 |
| eye-eye median |corr| over the whole training slice | 0.02 | 0.41 |
| mask IoU vs previous copy (250 steps) at the end | 0.992 | 0.89 (flat ~0.92 throughout) |

1. **No more one-episode eyes:** every reading wanders and oscillates (30-60-day swings + slow drift) through training,
   and keeps the same character on the truth slice (`eye_series_raw.png`). Training decode drops 0.98 → 0.82: the eyes
   no longer memorize the training days.
2. **The masks never settle:** ~8 % of active cells change every 250 steps for the whole run; overlap with the final
   masks grows linearly. The eyes follow the window they are currently on (the last step's window = days ~260-388),
   so "the" eye depends on where the stream stopped.
3. **Eyes are decorrelated only within a 128-day stretch** (off-diag corr² 0.03 in-batch), not over the record
   (median |corr| 0.41) -> partly redundant as a set; the ridge decode on truth stays negative (PCA-16: +0.15/+0.25).
4. Masks still speckled; layer 2 barely used (0.10). Training log: energy/size hinges inactive from step ~1000;
   slowness 0.097 at lag 12 inside the stretch.

### F-64. Whole-trajectory training (user rule B3b): stable, decorrelated eyes with mostly ongoing oscillations; 4 of 16 eyes still one-episode, and the oscillations live in the always-seen second half of training and stop on the truth slice (2026-12-04)

Run `.tmps/runs/qg_l1_traj_seed0` = `config_qg` with `batch_mode: trajectory`, t0 per step in days 0-243. Figures
`<run>/figs_qg/` (qg_eyes, qg_dynamics).

| | random (`qg_l1_seed0`) | 128-day stream (F-63) | whole trajectory |
|---|---|---|---|
| episode share median [min-max] | 0.91 [0.89-0.95] | 0.51 [0.28-0.75] | 0.53 [0.42-0.90] |
| median amp_ratio | 0.021 | 0.036 | 0.018 |
| cells layer 0/1/2 | 0.64/0.22/0.14 | 0.73/0.17/0.10 | 0.65/0.21/0.14 |
| decode R² train/truth L0, L1, L2 | 0.98/−0.97 0.99/−1.69 0.99/−1.74 | 0.81/−1.43 0.82/−1.86 0.84/−1.39 | 0.96/−0.67 0.98/−1.22 0.98/−0.95 |
| eye-eye median |corr| (training) | 0.02 | 0.41 | 0.02 |
| mask IoU vs previous copy at the end | 0.992 | 0.89 | 0.990 |

1. Best of the three: masks settle, eyes stay decorrelated over the record, truth decode least negative (still below
   PCA-16 +0.15/+0.25).
2. 12/16 eyes carry ongoing 30-60-day oscillations through training; 4 (eyes 9-12) are still one-episode readings.
3. Several eyes' oscillations GROW toward days ~250-487 and stop at the red line (eyes 2, 3, 8, 14, 15), replaced by
   smooth drift on the truth slice. The field does not change at the line (F-61 correction), so this is still a fit to
   the training trajectory. Note: with t0 in days 0-243, days 243-487 are in EVERY step's trajectory while day 0 is
   only in the steps that start there -> the second half of training is weighted more, and that is where the fitted
   oscillations sit (reading, untested).
4. Masks still speckled; layer 2 share 0.14.
5. **Addendum (2026-12-04, user: "the field dynamics is dying like that?") — it is not.** Band-pass 20-80 days over the
   whole record, rms test/train (session tmp `band.py`): field cells (active half) median 0.97 / 1.08 / 1.28 (layers
   0/1/2); untrained init masks 0.63-1.46 (typ. ~1.1); random speckle masks with the trained eyes' cell counts
   0.37-1.68 (typ. ~1.2); TRAINED eyes 0.37-1.14 (typ. ~0.63). The ocean keeps oscillating; only the trained sums lose
   ~40 % of their oscillation on the test slice -> the masks are still partly fitted to the training trajectory's
   eddy positions (not a code effect: the same reader produces all rows).
6. **Why the eyes' oscillation dies at the truth slice (2026-12-04, user: "check why dynamics are dying out from start
   of test phase") — the eyes picked cells that happened to swing IN PHASE during training.** 20-80-day variance of
   each eye = own-cell part (sum m² var) + cross-cell part (sum m_i m_j cov). Trained eyes: the own-cell part GROWS
   on truth (rms ratio 0.94-1.37, typ. 1.2, the ocean is livelier there), but 90-98 % of the training oscillation is
   cross-cell, and that part falls to 0.10-0.44 of its training variance (eyes 3, 8, 11: 0.14, 0.18, 0.10); only eyes
   5-7 keep it (0.9-1.3). Init masks: cross-cell variance test/train 0.3-3.7 (typ. ~1.4), no loss. Rolling 90-day
   band rms (trained eyes, median / training rms) TRACKS HOW OFTEN TRAINING SAW EACH DAY: ~0.6-0.8 on days 30-150
   (in few trajectories), ~0.9-1.0 on days 243-487 (in every trajectory), 0.36-0.40 on the never-seen truth; the
   drop begins as the window reaches the red line, no cliff inside training. Reading: the terms that reward signal
   (energy floor / coverage / slowness) are satisfied by choosing cells whose sample covariance is positive on the
   ~10 independent 50-day swings of the training record; those covariances are partly chance and do not hold out.
   Overfitting of the cell-cell covariance, weighted toward the always-seen days (confirms item 3's reading). The
   field is not dying. Figure `.tmps/runs/qg_l1_traj_seed0/figs_qg/oscillation_decay.png` (edge rises in panel 2 =
   FFT wraparound); script session tmp `decay_mech.py` (not kept). Implication, not tested: anything that limits the
   masks' freedom to pick covariance (smoother / fewer-cell / spatially regular masks, or a held-out-days check during
   training) should help; equal coverage of training days (t0 over the whole slice, or wrap) would remove the
   weighting part.

### F-65. One fixed batch = the whole training slice every step (user, 2026-12-04): eyes train cleanly, but on the truth slice all 16 readings become ONE common slow drift (|corr| 0.97) and the decode is the worst so far (2026-12-04)

Run `.tmps/runs/qg_l1_onebatch_seed0` = `config_qg` + `train.traj_t0_max=0` (start fixed at 0 -> idx = [0, t_fit - lag)
every step: no sampling, no mixing; no code change, spectral windows are off). Test = snapshot 2920 on, the step right
after training. Figures `<run>/figs_qg/` (qg_eyes, `eye_series_raw.png`, `dynamics.gif`, `oscillation_decay.png`).
1. Training clean: energy floor met (e/e_ref 1.00-1.47), sizes 10273 -> 200 cells, |corr| median 0.01, masks settled
   (IoU vs previous copy 0.996).
2. Truth slice: every eye leaves its training level in a smooth monotone drift for ~120 days, then plateaus near day
   620; oscillations mostly gone. The 16 drifts are ONE movement: eye-eye |corr| median 0.97 (training 0.01), first
   common mode = 98 % of the departure, median departure 5.9 training std. (Whole-trajectory run F-64: 0.83 / 94 % /
   3.0 std.) Decode R² train/truth 0.98/−4.39, 0.99/−5.54, 0.995/−4.40 (L0/1/2) — worse than F-64 (−0.67/−1.22/−0.95).
3. 20-80-day swing (median eye, 90-day windows / training rms): ~0.95 over days 50-300, then FALLS INSIDE TRAINING to
   ~0.55 by day 400 and 0.35-0.40 on truth, with every day now equally seen -> the day-weighting reading of F-64 item 6
   is not the main cause. Cross-cell (in-phase) part on truth: 7 eyes keep it (0.9-1.4 of training variance), 9 lose
   it (0.20-0.43).
Reading (untested): decorrelating 16 eyes over ONE fixed 487-day record lets the masks cancel, in-sample, the slow
shared wander that every cell carries; after the record ends that wander points in a direction no mask was tuned
against, so it enters every eye at once and swamps the oscillations.
Addendum (user: "eyes are binary non-negative masks ... the kernel is oscillating, not converging"). Checked on the 33
mask copies (session tmp `mask_conv.py`, figure `<run>/figs_qg/mask_convergence.png`):
- NOT binary: sigmoid(logit/temp) with temp 1.0 throughout (temp0 = temp1 = 1, no anneal). Most weight is faint: the
  small eyes are spread low values, not cell sets — cells > 0.5 per eye 9668 ... 217, 264, 18, 3, 2, 3, 0 (eyes 9-15);
  their nominal 200-1000 cells are sums of weights < 0.5.
- Not converged, but not oscillating either: after step 500 every eye keeps changing at a near-constant ~0.3 % of its
  weight per 250 steps to the end (a bump to 1.3 % at steps 5000-5500); distance to the final mask falls monotonically
  (no return to earlier states).
- The test drift is made early and does not come from the changing masks: readings over the whole record with FROZEN
  masks of each copy give test departure / truth |corr| = 1.2 / 0.68 (init), 11.4 / 0.97 (step 1000), then 10.0, 9.7,
  8.9, 8.0, 7.1, 6.4, 5.9 / 0.97 (step 8000). Every copy, frozen, drifts on truth.

### F-66. Binary straight-through eyes (user, 2026-12-04): truth decode up from −4..−5.5 to ≈ 0, the common test drift weakens; but the masks never converge (they keep flipping), and the clean training oscillations stop AT the red line (2026-12-04)

Run `.tmps/runs/qg_l1_ste_seed0` = `config_qg` with `model.binary: ste` (new: `src/models/encoder.py`, forward mask =
sigmoid > 0.5, gradient = sigmoid's; default `soft` unchanged) and `train.traj_t0_max: 0` (one fixed whole-slice
batch, F-65). Figures `<run>/figs_qg/` (qg_eyes, `eye_series_raw.png`, `dynamics.gif`, `mask_convergence.png`,
`oscillation_decay.png`).

| | soft, one batch (F-65) | binary STE, one batch |
|---|---|---|
| decode R² train/truth L0, L1, L2 | 0.98/−4.39 0.99/−5.54 0.995/−4.40 | 0.98/**+0.13** 0.99/−0.12 0.995/−0.09 |
| truth departure (training std) / eye-eye |corr| on truth | 5.9 / 0.97 | 2.1 / 0.58 |
| eye-eye |corr| training | 0.01 | 0.01 |
| mask change per 250 steps (late) | ~0.3 % | ~3-200 % of the eye's cells, no trend |
| IoU vs previous copy at end / vs final at step 4000 | 0.996 / 0.94 | 0.854 / 0.54 |
| cells per eye | soft counts 10273 -> 200 (small eyes = faint hazes) | true cells 10774 -> 116 |

1. Masks are 0/1 (histogram: two spikes). Eyes 8-15 sit 73-97 % in layer 0; smallest eyes are real cell sets.
2. Training readings: large, regular 60-100-day oscillations in eyes 0-11. On truth they STOP within days of the red
   line (eyes 3, 6, 9, 11 sharpest) and become a slow drift. In-phase (cross-cell) part = 0.73-0.99 of training
   oscillation; on truth it falls to 0.06-0.16 of its training variance in eyes 2, 3, 4, 6, 10 (median eye 90-day band
   rms 0.37-0.40 of training on truth, ~0.9-1.0 on days 150-270).
3. The masks do not converge: per-copy change stays high to step 8000 (user's "the kernel is oscillating, not
   converging" holds for binary eyes; for the soft eyes it was a slow monotone creep, F-65 addendum).
Reading (agent, untested): 2908 training snapshots against 49 923 cells -> the mask has more freedom than the record
has samples, so the losses can SHAPE each reading's training series (smooth, large, decorrelated) out of chance cell
combinations; nothing constrains the same combination after the record ends. Binary masks restrict that freedom
(hence the better truth decode) but not enough, and the flipping says the objective has no single optimum on this
record.

### F-67. Train-until-stable (binary STE, one batch, up to 100 000 epochs): the eyes NEVER stabilize, and what they converge to is not a mask but a reading — the cosine harmonics of the training interval, n = 1..16, one per eye (2026-12-04)

User: "the training should be converged by multi epoch ... do multi epoch until the kernel is stable. It seems that
kernel changes to make oscillation." New: `train.stop_change / stop_every / stop_patience` (train.py; off by default):
stop once no eye flips > 0.1 % of its cells per 250 steps for 8 checks. `config_qg`: max_steps 100000 (cap),
snap_every 1000. Run `.tmps/runs/qg_l1_ste_stable_seed0`; figures `<run>/figs_qg/` (qg_eyes, `eye_series_raw.png`,
`dynamics.gif`, `mask_convergence.png`, `reading_across_epochs.png`); session tmp `same_reading.py`.
1. **No convergence in 100 000 epochs:** median eye flips 21-60 % of its cells per 250 steps throughout (max eye
   1-3x its size, once 31x); loss flat (L 0.014-0.015) the whole time. Truth as at 8000 epochs (F-66): decode R²
   +0.12/−0.05/−0.01, departure ~1.7 std, |corr| 0.5-0.8 for every copy.
2. **The cells change, the reading does not:** copies 1000 epochs apart keep only 18-70 % of the cells (IoU) but the
   training reading correlates 0.95-1.00. Over 92 000 epochs the large eyes keep their reading (0.85-0.97) with
   IoU 0.53-0.69; small eyes drift to other readings. Many cell sets give the same training series -> the masks
   wander inside that set; the objective fixes the READING, not the cells.
3. **The reading is the interval's Fourier basis:** best match of each eye's training series with cos(nπt/T_fit),
   n = 1..40: n = 13, 8, 15, 14, 16, 10, 12, 11, 9, 7, 4, 5, 6, 2, 1, 3 (every n from 1 to 16 exactly once),
   r 0.65-0.93 (eyes 2, 3: 0.93, 0.92). Soft one-batch eyes (F-65): scattered n, r 0.37-0.69. (Init masks reach
   r 0.61-0.97 with low n, because slow drift looks like cos(πt/T); the 1..16 permutation is the signature.)
   This is the textbook SFA free-response result: slowness + decorrelation on a fixed interval, given enough freedom
   (49 923 cells vs 2908 snapshots), yields cos(nπt/T) — a property of the training WINDOW, not of the ocean. It ends
   at the window's end, which is why the oscillations stop exactly at the red line (F-64 .. F-66).
User's hypothesis confirmed: the kernel changes to MAKE the oscillation.

### F-68. Ternary (−1/0/+1) straight-through eyes (user test, 2026-12-04): no stationary signal — the level stays, the training-window oscillations stay and stop at the red line, training is less healthy and the truth decode worse than binary (2026-12-04)

Run `.tmps/runs/qg_l1_tern_seed0` = `config_qg` + `model.binary=ternary` (new mode in `src/models/encoder.py`:
tanh rounded at ±0.5 forward, tanh gradient; breaks D-005's non-negativity on purpose, a test) + `max_steps=8000`,
`snap_every=250` (as F-66). `qg_eyes` made sign-aware (|mask| counts, −1..+1 colours, same-sign IoU); stability check
in train.py now compares rounded masks (identical for binary). Figures `<run>/figs_qg/`.

| | binary STE, 8000 (F-66) | ternary STE, 8000 |
|---|---|---|
| decode R² truth L0, L1, L2 | +0.13 −0.12 −0.09 | −2.06 −2.96 −2.98 |
| truth departure (training std) / eye-eye |corr| truth | 2.1 / 0.58 | 2.0 / 0.75 |
| eye-eye |corr| training median / max | 0.01 / 0.09 | 0.02 / 0.70 |
| cosine signature (distinct n of 16, r) | 14, r 0.53-0.93 | 12, r 0.45-0.86 |
| loss at end | 0.014 | 29.5 (size term 2.1 × 14: eyes 12, 14, 15 off the ladder, 2813-14541 cells) |
| IoU vs previous copy at end | 0.85 | 0.45 |

1. The level is NOT cancelled: amp_ratio 0.01-0.18, |mean| up to 1.75e6. Nothing in the loss asks for a zero level, and
   the energy floor (second moment, D-037) counts the level as signal, so the signs build a larger level, not a
   difference reading.
2. Eyes 0-8 carry the same clean training-window oscillations as binary, ending at the red line (`eye_series_raw.png`);
   truth = slow drift. Masks flip even more (cells kept between copies 0.04-0.68).
3. As predicted before the run: signs add freedom; they neither remove the made-up oscillations nor the drift.

### F-69. Variance-following binary eyes, no shape term (user, 2026-12-04): best truth decode so far (≈ PCA-16), the cells do favour high variance, but the readings are now the LOWEST training-window cosines (n = 1–6) with duplicate eyes, and the masks never settle (~79 % of cells flip per 250 steps)

User: "from the loss, remove explicit shape and let it follow the high-variance region; return to binary non-negative
mask". New: `train.energy_mode: reward` (train.py; default `floor`): l_energy = −mean log(e_i/e_ref), no ceiling, on the
centred variance (`signal_moment: variance`, the level no longer counts). Run `.tmps/runs/qg_l1_varfollow_seed0` =
`config_qg` + `model.binary=ste train.energy_mode=reward train.signal_moment=variance train.lambda_size=0
train.lambda_energy=0.24` (agent's weight: reward pull = decorrelation pull at init, grad report
`.tmps/grad_report/qg_reward/`; at 7.2 it was 30x). One fixed batch, train-until-stable, cap 100 000. Figures `<run>/figs_qg/`.
1. Never stable: median eye flips ~79 % of its cells per 250 steps for all 100 000 steps (F-67: 21–60 %); IoU vs previous
   copy 0.43. Loss flat from step ~1000. Masks are exact 0/1 speckle, 5335–6683 cells each, every eye 0.60–0.67 / 0.22 /
   0.13–0.18 by layer.
2. Variance is followed as a CELL choice: selected cells' temporal std / domain mean 1.58 / 2.04 / 1.51 (layers 0/1/2);
   e/e_ref 0.06–0.50. Not as regions: speckle over the whole basin, denser on the jet.
3. Readings = clean cos(nπt/T_fit), n = 5,2,3,4,2,6,2,2,1,2,1,4,1,3,1,3 (r 0.95–0.99 except eyes 6, 7: 0.70, 0.74); flat
   after the red line. Duplicate eyes (|corr| > 0.95): {8,10,12,14}, {1,4,9}, {2,13,15}, {3,11}; off-corr² 0.16.
4. Truth decode R² L0/L1/L2 = +0.22 / +0.17 / +0.15 (binary F-66 +0.13/−0.12/−0.09; PCA-16 +0.25/+0.15/+0.15).
Reading (agent, untested): the reward builds large high-variance cell sets, which average like PCA (hence the decode);
slowness still selects the window's cosines, now the lowest ones, and the reward outweighs decorrelation, so several
eyes share one cosine. Flipping: many 6000-cell sets give the same sum, and the gradient keeps swapping cells.
Addendum (user: "why is the kernel still varying during test?" — it is not: the whole record, truth included, is read
through the final frozen mask; the masks move only in training. User then asked for the development over training).
Probe `src/probes/qg_mask_evolution.py` -> `<run>/figs_qg/mask_evolution.gif` (101 copies, every 1000 steps; kept /
new / dropped cells), `mask_evolution_curves.png`, `mask_evolution_strip.png`.
5. Two phases: the masks FORM in the first ~2000 steps (IoU drops to ~0.1, reading corr with final 0.6–0.8 -> 1.0), then
   a steady state: IoU 0.43 for every eye to step 100 000 while each copy's training reading correlates 0.98–1.00 with
   the final one (one eye 0.88–0.98).
6. The churn is mostly the deep layers. Copies from step 10 001 on, median eye: layer 0 has a FIXED core of 1855
   always-on cells (the shape is visibly the same from step ~14 000) plus 5238 flickering cells (on 30 % of the
   time), IoU 0.61; layer 1: 118 fixed, 4760 flicker (on 16 %), IoU 0.27; layer 2: 3 fixed, 5102 flicker (on 13 %),
   IoU 0.13. Reading (agent, untested): with no per-layer scaling (A5) layers 1–2 are 7x / 50x weaker, so their cells
   barely change the sum; the loss does not care which of them are on, and the straight-through updates flip them at
   random. The eye = a stable layer-0 core + a cloud of undetermined cells.

### F-70. More eyes (K 32, 64) with the F-69 setup (user, 2026-12-04): nothing gained — the same ~6 directions, the extra eyes are duplicate copies of the same low training-window cosines, truth decode unchanged and falling behind PCA-K

User: "it is not bad, increase K and test it". Runs `.tmps/runs/qg_l1_varfollow_K{32,64}_seed0` = F-69 command +
`model.K=32 / 64` (everything else unchanged, incl. lambda_energy 0.24). Figures `<run>/figs_qg/` (qg_eyes, qg_dynamics,
qg_mask_evolution). PCA-K reference and distinct-reading count: session tmp `pca_ref.py`, `distinct.py` (same ridge decode
as qg_eyes).

| K | truth decode R² L0/L1/L2, eyes | PCA-K | distinct readings (groups at |corr| 0.95) | participation ratio | cosine n used |
|---|---|---|---|---|---|
| 16 (F-69) | 0.22 / 0.17 / 0.15 | 0.25 / 0.15 / 0.15 | 8 | 4.6 | 1–6 |
| 32 | 0.22 / 0.16 / 0.15 | 0.27 / 0.18 / 0.17 | 9 | 4.6 | 1–6 (28/32 eyes r > 0.9) |
| 64 | 0.23 / 0.16 / 0.16 | 0.30 / 0.18 / 0.18 | 9 | 4.5 | 1–6 (60/64 eyes r > 0.9) |

1. Extra eyes copy existing ones: at K 64, 19 eyes read cos(πt/T), 16 read n = 2, 14 read n = 3. Mask dynamics as K 16
   (forming in ~2000 steps, then IoU 0.43 per copy, reading corr with final ≈ 1).
2. PCA itself gains little with K on truth (0.25 -> 0.30 in layer 0): the record limits any linear basis (F-61
   correction), but the eyes do not even take that small gain.
Reading (agent, untested): the variance reward outweighs decorrelation (λ_energy 0.24 matched at K 16; the
decorrelation term is a MEAN over pairs, so each pair's push weakens as K grows), and slowness keeps every eye on the
slowest training-window cosines; nothing pushes an eye to a new direction once n = 1–6 are taken.
(The slowness part of this reading is wrong: see F-71.)

### F-71. Loss reduction (user, 2026-12-04): slowness was not the cause — removing it changes nothing; reconstruction + variance alone collapses all eyes onto one reading; and the cosine readings that "stop at the red line" are the RECORD's own basis — PCA does exactly the same (CORRECTS F-67's reading and the agent's diagnosis)

Runs (K 16, F-69 setup, other weights unchanged): `.tmps/runs/qg_l1_noslow_seed0` (`lambda_slow=0`) and
`.tmps/runs/qg_l1_recvar_seed0` (only coverage 0.3 + variance reward 0.24: slow, white, var hinge, size = 0). Session tmp
`distinct.py`, `pca_cos.py`.

| | truth decode R² L0/L1/L2 | distinct readings / participation ratio | cosine n |
|---|---|---|---|
| F-69 (with slowness) | 0.22 / 0.17 / 0.15 | 8 / 4.6 | 1–6 |
| no slowness | 0.22 / 0.16 / 0.15 | 8 / 4.6 | 1–6 (same multiset) |
| coverage + variance only | 0.21 / 0.18 / 0.15 | **1 / 1.0** (all |corr| 1.00) | all n = 1 |
| PCA-16 | 0.25 / 0.15 / 0.15 | 16 | 1, 2, …, 16 in order |

1. Slowness is irrelevant in the variance-reward setup: its pull was already ~1 % of decorrelation (grad report:
   0.46 × |g_slow| / |g_white| = 0.010). The agent's "slowness makes the window cosines" diagnosis was wrong here.
2. Without decorrelation, the variance reward (pull ~10x coverage at 0.24 vs 0.3) sends all 16 eyes to the same
   high-variance cells: one reading, the slowest trend. Coverage at this weight does not separate them. The truth
   decode is still 0.21 -> this R² hardly distinguishes 1 direction from 6 on this record.
3. **PCA-16 scores of the training slice ARE cos(nπt/T), n = 1..16 in order (r 0.85–0.97).** A slow red field on a
   window of ~15 memories has the window's cosines as its Karhunen–Loève basis. So the cosine readings (F-67, F-69, F-70)
   are not an eye artefact: any decorrelated basis fitted on this record gives them. PC1–6 hold 35/21/15/8/5/4 % of the
   anomaly variance (PC1–16 97.8 %).
4. **PCA also "stops at the red line":** 20–80-day band rms truth/training of the projected PC scores 0.49, 1.49, 0.90,
   then 0.08–0.36; the no-slowness eyes 0.22–0.64. The oscillations ending at the line (F-64..F-70) are what a
   training-fitted basis does on this record, eyes or PCA.
Reading (agent): the eyes' real shortfall against PCA is REDUNDANCY (6 directions of 16), not the cosines; and the
record (2 years, ~15 memories, truth ~60 % a slow shift) caps any linear basis near R² 0.3.

### F-72. Variance + coverage + decorrelation, balanced, K 32 (user, 2026-12-04: "I want to see even small kernels can get information"): best eyes so far (layers 1–2 above PCA-32, 13 distinct readings) — but NO small eye forms: every eye is a ~1900-cell layer-0 core plus ~3700 randomly flickering cells

Run `.tmps/runs/qg_l1_3terms_K32_seed0`: F-69 setup + `model.K=32 train.lambda_slow=0 train.lambda_var=0
train.lambda_energy=0.18 train.lambda_white=1 train.lambda_recon=5.1` (weights by the agent: each term's pull = the
decorrelation pull at init, grad report `.tmps/grad_report/qg_K32_3terms/`: energy 5.47, recon 0.197 per unit λ).
New probe `src/probes/qg_eye_info.py` (per eye: cells, layer shares, std of its cells, UNIQUE information = drop-one
loss of the ridge decode of all 3 layers, each unit-scaled) -> `<run>/figs_qg/eye_info.{png,txt}`.
1. Truth decode R² L0/L1/L2 0.246 / 0.190 / 0.180 (F-70 K 32: 0.224 / 0.160 / 0.154; PCA-32 0.274 / 0.175 / 0.167).
   Distinct readings 13 (F-70: 9), participation ratio 5.3 (4.6); still cosines n = 1–6.
2. No small eyes: cells per eye 5124–6404 (F-70 K 32: 5343–6468). Unique R² on truth −0.001..+0.013 (one eye 0.013,
   most 0.000–0.005); no relation to size within this narrow range.
3. Each eye = a stable core (on in ≥ 95 % of copies after step 10 000) of 1787–2147 cells (layer 0 1810, layer 1 99,
   layer 2 4, medians) + ~3700 cells on at any time out of ~14 700 that flicker.
Reading (agent, untested): the optimizer is Adam (lr 0.05), which scales every logit's step to ~lr however small its
gradient. Cells the loss does not care about (most of layers 1–2, edge cells of layer 0) therefore random-walk across
the 0/1 edge; at any time ~25 % of them are on. That floor of random cells gives every eye the same ~5500-cell size,
so no eye can be small, whatever the loss. A fix that is not a shape term: let unimportant cells rest at "off"
(plain SGD, or Adam with a large eps, or a tiny uniform per-cell cost).
Addendum (user: "so basically all eyes give a stationary signal?"; session tmp `stationary.py`): yes in effect — every
eye carries only the slow part. Variance share at periods > 120 days: eyes 0.98 (0.73–1.00) training, ~1.0 truth;
20–80-day (eddy) share 0.00 (truth max 0.02). Single active layer-0 cells: slow 0.88 / 0.68, eddy 0.03 (up to 0.14 /
0.54). Eye std truth/training 0.26 (cells 0.62): large slow swings in training (window cosines), nearly flat on truth.
Summing ~5500 scattered cells cancels out-of-phase eddies; only the basin-wide drift survives. Small eyes would be
needed to see eddies -> the SGD / let-cells-rest test of item 3 is also the test of whether eyes can see dynamics.
(The "small eyes would see eddies" part is wrong: F-73 — even single cells are ~97 % slow.)

### F-73. "What do their children give?" (user, 2026-12-04): layer 2 as built gives NO children on QG (all 32 eyes labelled cyclic with synthetic-step windows), and untrained spatial children carry nothing new — because the QG field itself is slow down to a single cell

Session tmp `child_peek.py`, `patch_scale.py`; parent run `qg_l1_3terms_K32_seed0` (F-72).
1. `train_layer2.py` is synthetic-only (`generate_field`) and splits only NON-cyclic eyes. The labeller on the 32 QG eyes:
   32 cyclic (p_long 0.97–1.00). Its windows are synthetic steps: horizon h_long 64 steps = 11 days on QG, against a
   ~48-day memory (F-60), so every slow reading is "predictable" -> nothing would be split. Element C (family measure
   re-read in days) is the open decision.
2. No-training peek: each eye's cells split into 4 spatial clusters (k-means on position; children sum to the parent
   exactly) -> 128 children of 726–2110 cells: slow share 0.98, eddy (20–80 d) share 0.00 (truth max 0.21), all
   labelled cyclic, participation ratio 5.1 (parents 5.3); truth decode 0.127 / 0.097 / 0.153 (parents 0.246 / 0.190 /
   0.180: more inputs, overfit).
3. Compact square layer-0 patches on the active quarter of cells (40 each): eddy share median 0.03 (1 cell), 0.01 (2x2),
   0.00 (4x4 and larger); slow (> 120 d) share 0.87 -> 0.99. **The field is slow-dominated at every scale**, so the eyes'
   "stationary-looking" readings (F-72 addendum) are mainly the field, not the eye size; smaller eyes or children would
   not reveal eddy dynamics in variance terms. Family distinctions on QG will be among SLOW motions (tens to hundreds
   of days), which is what element C must set the windows for.

### F-74. First QG layer 2 (user, 2026-12-04: "use 48 days horizon and split every eye"): children take all 4 families, but only the stationary ("slow") children are new — small level-heavy pieces that keep the 30–60-day wiggle; cyclic and noise children are the same window cosines, the family measure overfits this record, and the children decode truth worse than the parents

Code: `train_layer2.py` reads QG (parent's `data.source`), new `layer2.split: all` (default `noncyclic`), empty truth
keys for QG; `predictability.py` new `pred.g_floor` (default null; 0 = floor g at 0 inside the chaotic hinge only).
Run `.tmps/runs/qg_l2_3terms_K32_seed0` = `train_layer2 --config-name config_qg layer2.parent_run=<qg_l1_3terms_K32_seed0>
layer2.split=all train.spectral.pred.h_long=288 train.spectral.pred.g_floor=0 layer2.lambda_div=0.068
layer2.lambda_copy=155` (8000 steps). New probe `src/probes/qg_children.py` -> `<run>/figs_qg/children_{families,
series,maps}.png`, `children_summary.txt`.
0. Why g_floor (agent's fix, not asked): with only h_long changed, g on the readings is −1 .. −4000 (the RFF ridge
   overfits a ~15-memory record) and the chaotic hinge made the family loss 3111 (|g_family| 2.0e3 vs 1.4e-2 on the
   synthetic). Scaling ALL windows x4.5 (s_short 9, s_long 36, h_gain 99) did not help (g median −5..−7, p_long
   median −0.4..−0.7). With the floor: family loss 0.58, |g_family| 1.2e-2; sibling weights re-matched by the
   synthetic ratios (div 0.98, copy 0.99 of the family pull) -> 0.068 / 155.
1. Parents with the 48-day horizon: 14 cyclic, 18 noise. All 32 split, 128 children, none faded; max sibling |corr|
   0.90 (= copy_thr). Families: slow (stationary) 51, cyclic 36, fast (chaotic) 3, noise 38; 28 parents have 3
   families among their children, 3 have 4.
2. **Slow children are the only new reading:** median 466 cells (others ~2000), level-dominated (e.g. 5.8e4 ± 0.2e4),
   carrying visible 30–60-day wiggles (eddy share 0.10 training / 0.03 truth; every other family 0.00). Placed south of
   the jet and in the north-west (`children_maps.png`). They drift down on the truth slice.
3. Cyclic and noise children both read the training-window cosines that flatten after the red line; what separates
   them is p_long, and many noise / fast children have p_long between −20 and −110 (the 48-day ridge forecast is far
   worse than the mean): the family measure overfits this record. The 3 fast children have g 0.25–0.42 but p_long
   −30..−110: not chaos, measure failure.
4. Truth decode from the 128 live children −1.70 / −0.86 / −0.25 (parents 0.246 / 0.190 / 0.180): more inputs,
   drifting level-heavy children -> overfit.
Reading (agent): the 2-year record cannot support the predictability-based family typing at these horizons; layer 2
adds the small stationary pieces, the rest is a re-split of the same slow window modes.

### F-75. Region eyes (one disc per eye: learned centre + radius, all layers): the readings KEEP their signal on truth — no more flattening at the red line — but the 16-eye linear decode of the field fails on truth (R² −9..−13) and the big discs overlap (2026-12-07)

User (2026-12-07): "always it fails to make a kernel that makes an interpretable signal in test; we need a solution in this
step". Data checks first (`.tmps/qg_highpass/`, scripts kept there):
1. **High-pass alone does not fix it** (`hp_check.py`, `summary.txt`, `hp_eofs_scores.png`): PCA-16 fitted on causally
   high-passed training data (cut 120 / 60 / 30 / 15 days) still swings in training and goes flat on truth; score std
   truth/train 0.31 (raw) -> 0.50 / 0.32 / 0.16 / 0.18; truth R² L0 0.25 -> 0.13 / 0.07 / 0.04 / 0.02. The EOFs are
   phase-locked arrangements of the training jet eddies: any basis fitted to the cell-cell covariance of ~500 days
   memorizes where the eddies happened to be.
2. **Fixed compact regions keep their signal** (`region_check.py`, `fixed_regions.png`): discs r = 2-16 on the active
   quarter, 20-80-day band rms truth/train median 1.28-1.33 (speckle of the same size 1.09-1.21).
   -> the loss of signal on truth is made by the masks' FREEDOM (~50 000 cells vs ~500 days), not by the field.
Code: `model.footprint: region` (`src/models/encoder.py`, default `free` unchanged): each eye = one disc, the same in all
3 layers (B2c), mask = cells within radius (binary STE, 1-cell sigmoid edge for the gradient); 3 numbers per eye; radii
start on the size ladder (eye 0 r ~40 -> eye 15 r ~3), centres random. `train.py`: gradient norms over all mask
parameters (`_grad_norm`; identical to before for free masks). Grad report at init (`.tmps/grad_report/qg_region/`):
energy 1.39 x decorrelation, size 0 (ladder met), recon 0.02, slow 0.002 -> config_qg weights kept, ONE change.
Run `.tmps/runs/qg_l1_region_seed0` = `config_qg` + `model.footprint=region` (100 000 steps, cap reached; median eye
flips 3 % of its cells per 250 steps = disc-edge jitter; IoU vs final at step 50 000 0.956). Figures `<run>/figs_qg/`.
Hold-out numbers (`holdout_check.py`, daily readings; band = 20-80-day rms truth/train, std = total std truth/train,
cos_r = fit to the training-window cosines):

| | band med [min-max] | std | drift (train std) | cos_r | eye |corr| truth |
|---|---|---|---|---|---|
| region eyes | 1.37 [0.95-1.67] | 1.25 | 2.33 | 0.75 | 0.60 |
| free binary, config_qg (F-66) | 0.90 [0.27-1.91] | 0.29 | 1.57 | 0.67 | 0.58 |
| free 3-term K 32 (F-72) | 1.20 [0.33-1.71] | 0.28 | 0.47 | 0.96 | 0.97 |
| untrained init masks | 1.32 [0.60-1.58] | 0.78 | 0.90 | - | 0.56 |

1. **The readings stay alive on truth** (`eye_series.png`): same character across the red line; eyes 12, 14, 15 see
   truth-period events larger than anything in training. No cosine fitting beyond what the slow field gives.
2. **Where:** big discs in the two gyres (eyes 0-2 nested, NW), mid discs south-west, the smallest discs at the jet's
   separation / along the jet axis (x ~ 50-90, y ~ 40-55). The discs mostly do NOT sit on the jet core: with
   `signal_moment: second` the gyre LEVEL counts as signal (D-037), so the large discs collect gyre-mean vorticity.
3. **Redundancy:** eye-eye |corr| on training median 0.28, max 0.95 (nested big discs).
4. **Decode fails on truth:** ridge R² training/truth 0.95/−11.5, 0.97/−12.5, 0.98/−9.0 (L0/1/2). Reading (agent,
   untested): the eyes now report real truth-period departures (drift 2.3, up to ~10 train-std for eyes 12/14), and a
   linear map fitted on 500 days extrapolates them across 50 000 cells; untrained masks also gave −6.5..−10.5 (F-61).
   The decode measures "is the training map valid out of range", not "is the eye's signal real".
Open for the user: accept region eyes as the layer-1 form; then (a) energy on variance instead of the level so discs
go to the jet, (b) the decode readout (bounded / per-region), (c) ellipses if discs are too rigid.

### F-76. Space-coverage term on region eyes (user, 2026-12-08: "add eye kernels that search non-variable places — the eye's principle is find a readable signal whatever it is, sin x, x or 2"): the basin is now 97 % observed and two eyes read quiet places; signal on truth kept; but the jet separation at the western wall stays unobserved (2026-12-08)

Code: `train.lambda_cover` (train.py, default 0) x `enc.uncovered()` (encoder.py): region eyes = each cell's distance
outside its nearest disc / basin side (geometric, so an empty corner pulls from any distance; the binary edge's gradient
vanishes 2 cells away); free masks = relu(1 − Σ masks). Grad report (`.tmps/grad_report/qg_region_cover/`): cover pull
0.082 x decorrelation per unit λ -> λ_cover 12 (matched). Run `.tmps/runs/qg_l1_region_cover_seed0` = F-75 run +
`train.lambda_cover=12`, nothing else (100 000 steps, cover loss 0.0009 at the end; IoU vs final at 50 000 0.979).
Figures `<run>/figs_qg/` incl. `coverage.png` (`.tmps/qg_highpass/coverage_check.py`).

| | cells observed | variance observed L0 / L1 / L2 | band truth/train | std truth/train | decode R² truth L0/L1/L2 |
|---|---|---|---|---|---|
| region (F-75) | 0.65 | 0.65 / 0.79 / 0.81 | 1.37 | 1.25 | −11.5 / −12.5 / −9.0 |
| region + cover | **0.97** | 0.85 / 0.98 / 0.98 | 1.43 | 1.31 | −12.6 / −14.7 / −9.2 |

1. Coverage reached mostly by the big eyes: eye 0 grew to 30 969 cells (the size ladder's 2x tolerance), a basin-wide
   disc centred south reaches the jet axis eastward, another covers the south-east. Small eyes unchanged in place.
2. Quiet-place eyes appear: eyes 2 and 5 (std 796 / 901, the lowest among the large eyes) read a nearly flat level with
   small wiggles — the "y = 2" type the user asked for. All readings stay alive across the red line, as in F-75.
3. Unobserved: an eastern wedge (x > 110, y 20–60, quiet) and the WESTERN-WALL JET SEPARATION (x < 20, y 40–65) —
   the most variable cells of layer 0, hence only 0.85 of layer-0 variance observed with 0.97 of cells. Why the eyes
   avoid it is not measured (reading, untested: a disc there would correlate with the nested NW / SW discs, which
   decorrelation punishes).
4. Unchanged problems: nested NW discs (eye-eye |corr| max 0.95), and the ridge decode on truth (F-75 item 4).
