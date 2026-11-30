# V5.3: observable finite-stream coverage certificates

## Scope and correction of the V5.2 claims

This appendix replaces the earlier Clopper–Pearson probe interval and the
numerical claims obtained from reconstructed probe counts or assumed warm-up
miss counts. Those quantities were not observed binomial counts. Moreover,
adaptively selected, nonstationary probe outcomes need not be identically
distributed Bernoulli trials even when actual counts are available. We do not
claim exact Clopper–Pearson coverage for this experiment.

The replacement below uses the actual unclipped doubly robust (DR)
actionability estimates and actually observed calibrated- and served-slate
hits. It is conservative. It may be too wide to establish a practically useful
lower floor, especially in sparse groups. No claim of non-vacuity is made in
advance. These intervals certify **realized coverage in the specified finite
evaluation stream**, conditional on positive actionability. They do not prove
that the nominal 90% target was attained or that future users will receive 90%
coverage.

The implemented certificate is in `src/honestslate_v53_certificates.py`.
Historical V5.2 files remain historical artifacts; their former intervals must
not be relabeled as V5.3 certificates.

## Observable quantities and assumptions

Condition on the completed warm-up history. Before observing any evaluation
outcomes, fix the audited group family of size G, an upper bound H on the
number of evaluation rounds, and a positive probability floor p_min,g for each
group. Group identities and the current calibrated slate may depend on past
observations and the current context. Group membership must be assigned before
the current probe. The V5.3 implementation fixes each group's evaluation probe
probability at warm-up end; the theorem also permits predictable probabilities
bounded below by the declared floor.

For a round t in group g, define:

- A_t ∈ {0,1}: at least one satisfying item exists in that round's candidate pool.
- h_t ∈ {0,1}: the pre-probe calibrated slate contains a satisfying item.
- Z_t ∈ {0,1}: an independent Bernoulli full-pool probe with known probability p_t.
- s_t ∈ {0,1}: the actually served slate contains a satisfying item, including
  full-pool exploration. Therefore s_t = h_t + Z_t(A_t − h_t).
- π_t ∈ [0,1]: a predictor determined before the current probe or current probe
  outcome is read. It may otherwise be misspecified and learned adaptively.

The equality for s_t and the known-actionability branches require
set-invariant per-round potential satisfaction outcomes: adding items or
changing the slate must not change whether a particular candidate is
satisfying. The probe is independent conditional on the enlarged pre-probe
history, including that round's potential outcomes and chosen calibrated
slate. Outcomes may be nonstationary and depend on past observations.

This theorem does **not** apply to the separate choice-overload/interference
stress model, where satisfaction changes with the served slate, or to delayed
feedback without a separately justified adapted estimator. The current wrapper
implements only the immediate-feedback `bandit_dr` contract. An input marked
`bandit_dr` still has to satisfy the stated data-generating assumptions.

If h_t=1, A_t is known to equal 1. If the calibrated slate already contains
the complete pool, A_t is observed directly. On a partial-slate miss, use

\[
\widehat A_t = \pi_t + \frac{Z_t}{p_t}(A_t-\pi_t).
\]

The apparent A_t in this formula is accessed only when Z_t=1, when the full
pool was actually served. On the two known-actionability branches set
Â_t=A_t. Do not clip Â_t: it can lie outside [0,1]. Read π_t before updating it
with the current probe. All evaluation rounds, including nonactionable rounds,
must contribute their estimator to the recorded total.

The evaluation logger records, for each group, its visit count n_g, unclipped
DR total S_g=ΣÂ_t, observed calibrated hits C_g=Σh_t, and observed served hits
U_g=Σs_t. The hidden actionable count N_g=ΣA_t is used only by offline
evaluation, never as certificate input. Physical constraints give
0≤C_g≤U_g≤N_g≤n_g.


### Bandit-precision-scaled effective mass

Inside the online empirical-Bayes pooling layer (Eq. 2 of the main text), effective subgroup actionability mass accumulates as `M_{g,t+1} = M_{g,t} + sqrt(p_{g,t}) * clip(A_hat_t, 0, 1)`, matching the inverse-standard-error precision of Bandit-DR updates and reducing identically to `+1` under full-feedback `Session-Act` (`p_{g,t} = 1`). Because `p_{g,t}` is predictable prior to drawing `Z_t` and the pooling shift remains bounded, both the concentration certificate and the raw-state telescoping identity hold unchanged.

## Theorem: simultaneous finite-stream actionable-count intervals

For group g let

\[
v_g=\frac{1-p_{\min,g}}{p_{\min,g}},\qquad
b_g=\max\{1,v_g\},\qquad
x=\log\frac{2GH}{\delta}.
\]

For 0<p_min,g<1 and n≥1 set

\[
R_g(n)=\frac{b_gx}{3}
       +\sqrt{2n v_g x+\left(\frac{b_gx}{3}\right)^2}.
\]

Set R_g(0)=0; if p_min,g=1, set R_g(n)=0 for every n, since actionability is
then observed on every round. With probability at least 1−δ, simultaneously
for every audited group and every evaluation time with at most H total rounds,

\[
|S_g-N_g|\le R_g(n_g).
\]

The group family, H, and floors may be functions of the completed warm-up;
the statement holds conditionally on that history and hence also
unconditionally. Taking the smallest observed probability after evaluation
without a pre-evaluation guarantee is not justified by this theorem.

### Proof

Let e_t=Â_t−A_t. It is zero on the known-actionability branches. On a
partial-slate miss,

\[
e_t=(Z_t/p_t-1)(A_t-\pi_t).
\]

Conditionally on the pre-probe information, E[e_t]=0,

\[
|e_t|\le\max\{1,(1-p_t)/p_t\}\le b_g,\qquad
\mathbb E[e_t^2]\le(1-p_t)/p_t\le v_g.
\]

Thus the sum of errors on the predictably selected visits to group g is a
martingale. Its predictable quadratic variation after n visits is at most
n v_g. This is a deterministic bound conditional on warm-up, not a plug-in
estimate from realized miss counts. Adaptive predictions, group arrivals,
and predictors do not invalidate the zero conditional mean.

The scalar Freedman inequality bounds the chance that a martingale with
increments bounded above by b reaches r while its predictable variation is
at most V by exp{−r²/[2(V+br/3)]}. Applying the inequality to both signs gives
twice this bound. For fixed group g and visit count n, use V=n v_g and solve

\[
\frac{r^2}{2(nv_g+b_gr/3)}=x.
\]

The positive root is exactly R_g(n) above. In particular,
sqrt(2 n v_g x)+b_g x/3 is **not** the root and is not used. The valid but
looser expression sqrt(2 n v_g x)+2 b_g x/3 could be substituted.

For each n, Freedman's crossing event includes any global evaluation time
at which that group has made n visits, because its variation is then at most
n v_g. A union bound over both signs, G groups and n=1,…,H gives total
failure probability at most 2GH exp(−x)=δ. Zero visits have zero error.
The argument therefore also covers an evaluation stopping time bounded by
the predeclared cap. It does not permit retrospectively increasing the cap
after inspecting the results. □

Primary reference for the scalar inequality: J. A. Tropp (2011),
“Freedman's inequality for matrix martingales,” Section 1.2 (scalar theorem),
https://tropp.caltech.edu/papers/Tro11-Freedmans-Inequality.pdf.

## From actionable counts to observed coverage

Intersect [S_g−R_g,S_g+R_g] with the physical constraints [U_g,n_g] and the
integers to obtain [L_g,V_g]. The implementation rounds conservatively at
floating-point boundaries. On the simultaneous event, N_g lies in this
intersection.

For N_g>0 the realized calibrated and served coverages are C_g/N_g and
U_g/N_g. Their corresponding intervals are

\[
\left[\frac{C_g}{V_g},\frac{C_g}{\max(1,L_g)}\right],\qquad
\left[\frac{U_g}{V_g},\frac{U_g}{\max(1,L_g)}\right],
\]

with upper endpoints capped at 1. When V_g=0 conditional coverage is
undefined, and the implementation returns no coverage interval. When
L_g=0<V_g, the intervals are explicitly conditional on there being at least
one actionable round; they do not establish that the conditional metric is
defined. A zero numerator in such a group does not establish successful
coverage.

If every audited group has L_g>0, simultaneous worst-group intervals follow
by taking the minimum of the group lower endpoints and the minimum of the
group upper endpoints. Otherwise the implementation withholds this
worst-group interval instead of silently omitting potentially empty groups.

On a concentration failure event or invalid input, the statistical interval
can contradict the physical constraints. An empty intersection triggers an
explicit `inconsistent_interval_fallback` status and the universal physical
interval [U_g,n_g]. The inconsistency is not concealed. This fallback does
not decrease coverage of the confidence procedure. Structurally impossible
inputs, incomplete DR logs and invalid probe probabilities raise errors.

These are confidence intervals for realized finite-stream ratios, not
binomial-proportion intervals. No independence or identical distribution of
the hit indicators is assumed. Simultaneity covers the declared groups and
evaluation times within **one** run. It does not cover all datasets, seeds,
methods, or adaptively chosen final configurations unless a further
predeclared multiplicity allocation is supplied.

## Exact raw-threshold identity and its limited implication

In the current core the raw group state is updated without projection:

\[
\theta_{g,t+1}=\theta_{g,t}+\eta_g(\gamma_g\widehat A_t-h_t).
\]

Within the evaluation phase η_g and γ_g are constant. Therefore, pathwise,

\[
\theta_{g,T}-\theta_{g,0}
  =\eta_g(\gamma_gS_g-C_g).
\]

The EB-adjusted serving threshold can differ from the raw state. This
identity concerns the raw state only; its validity does not require the
serving threshold to equal the raw state. The serving adjustment influences
which hits occur but does not change the additive raw recurrence. A
different implementation that projects or clips the raw update would require
explicit projection residuals and would not share this identity unchanged.

Combining the identity with the event above, whenever N_g>0,

\[
\left|\frac{C_g}{N_g}-\gamma_g\right|
\le\frac{|\theta_{g,T}-\theta_{g,0}|}{\eta_gN_g}
   +\frac{\gamma_g R_g(n_g)}{N_g}.
\]

This is a valid finite-stream error bound, with the learning-rate factor and
the raw displacement retained. It can be uninformative. It does not alone
bound the raw displacement, prove convergence, or establish a strict
coverage floor. The directly observable ratio intervals above avoid using
the hidden N_g as an input.

For a fixed probe probability p_g and requested served target q=1−α, the
feasible algebraic calibration target is γ_g=(q−p_g)/(1−p_g), provided
0≤p_g≤q<1. The calibrated target is γ_g, not q. On each round,

\[
\mathbb E[s_t\mid\text{pre-probe information}]
  =(1-p_g)h_t+p_g A_t.
\]

This is a conditional expectation identity, not an equality between the
realized served and calibrated coverage ratios. The finite realized served
coverage includes probe noise. The new certificate handles that quantity
directly through the actually observed served hits U_g; it does not replace
realized probes by their expected counts.

## Implementation validation

`tests/test_v53_certificates.py` verifies the exact Freedman root, the
full-observation limit p=1, undefined zero-actionability cases, conservative
sparse-feedback behavior, rejection of incomplete logs, and invariance to
all evaluator-only truth and reported metric fields. It also enumerates
all probe paths in a small adaptive process to check arithmetic and
bookkeeping. Enumeration is a software regression check; the theorem above,
not Monte Carlo or finite enumeration, establishes the mathematical claim.

Reproduce the unit checks with:

```bash
python -m unittest discover -s tests -p test_v53_certificates.py -v
```
