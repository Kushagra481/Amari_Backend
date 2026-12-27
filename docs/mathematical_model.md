# Mathematical model

Symbols: pixel `p`, Gaussian `i`, pose perturbation `tau = [rho, theta]`, exposure `(a, b)`, and `x = [tau, a, b]`.

## 1. Residual and Jacobian

MonoGS perturbs from the left, `T <- exp(tau) T`. A camera-frame point `X` then moves by `[I | -[X]x] tau`.

Rendering at a fixed pixel after the surface moved shows what was displaced from its old position. With the rendered
image `I`, rendered depth `D`, surface point `X_p` back-projected at `D/O`, and `G = d pi/dX [I | -[X]x]` (2 x 6):

```
d I_p / d tau = - grad I_p  G
d D_p / d tau = e_z^T [I | -[X]x] - grad D_p  G
d r_p / d (a, b) = [e^a I_p, 1]            for the colour residual r_p = e^a I_p + b - I*_p
```

`jacobian.rs` checks these against finite differences on an analytically rendered plane. `tests/test_monogs_integration.py`
checks the result against finite differences of MonoGS's CUDA rasterizer.

**Approximation 1: one surface per pixel.** All Gaussians blended in a pixel are taken to move with the point at its
rendered depth. Depth residuals where depth changes by more than 5 % per pixel are left out because they violate this.

## 2. Fisher information

MonoGS minimises an L1 loss, the negative log-likelihood of Laplace noise with scale `s`. The Fisher information of a
Laplace location parameter is `1/s^2`, so

```
F = sum_p F_p,     F_p = J_p^T W_p J_p,     W_p = O_p^2 / (s_rgb^2 kappa)   or   1 / (s_depth^2 kappa)
```

- `s` comes from the median absolute residual, `s = median / ln 2`, which ignores outliers.
- `O_p` multiplies the colour residual in MonoGS's loss, which scales its precision.
- `kappa` corrects for correlation. Neighbouring residuals are not independent; for lag-one correlation `r` per axis,
  `(1+r)/(1-r)` samples carry the information of one. Values in the thousands are normal: a residual image has a few
  hundred independent patches, not 300 000 pixels.
- MonoGS's factor of 0.9 to 0.1 between colour and depth is a loss weight, not a statement about noise, and is not used.

**Approximation 2.** `kappa` is one number per frame, from a separable first-order model. It scales `F` and therefore
affects absolute values and comparisons with the prior. Everything the policy compares within a view is independent of it.

## 3. Exposure is marginalised

A brightness change can look like motion. `F` is kept as 8 x 8 over pose and exposure, and the pose information is the
Schur complement `F_tt - F_te (F_ee + P_e)^-1 F_et` with a unit-variance prior `P_e`. Dropping the exposure columns
instead would overstate the pose information.

## 4. Observability

Translation is divided by the median depth, so that all six directions are dimensionless. Then:

| Quantity | Meaning |
| --- | --- |
| `lambda_min(F)` | information along the weakest direction |
| rank | eigenvalues above `6 eps lambda_max`: arithmetic |
| observable directions | directions the images constrain better than the motion prior: the scene |
| `log det(F + P)` | information volume |
| `v^T F v`, `1 / (v^T F^-1 v)` | information along `v`, the others known or estimated |

The regulariser is the prior `P = diag(1/sigma^2)`. MonoGS starts each frame at the previous pose, so the motion between
frames (default 5 % of the depth, 0.05 rad) bounds the error before any image is used. `eps` thus has a meaning and is not
a numerical patch. Conditioning and observability are reported separately: a matrix can be well conditioned and carry
little information, or badly conditioned with every direction well constrained.

**Comparing views.** Raw eigenvalues and determinants depend on units, noise and pixel count. The policy compares with a
reference `R = F_ref + P = L L^T` through the eigenvalues of `L^-1 (F + P) L^-T`. They are the fractions of information
kept per direction, and they are invariant to all three (tested). If the smallest is `q`, then no direction's posterior
standard deviation has grown by more than `1/sqrt(q)`.

## 5. What a Gaussian contributes

A pixel blends Gaussians with weights `w_pi = alpha_pi T_pi / O_p`, which sum to one. Its Jacobian is linear in them. After
removing a set `S`:

```
F(S) = sum_p (1 - w_p(S))^2 F_p,         w_p(S) = sum_{i in S} w_pi
```

The square makes contributions interact. Two Gaussians that share a pixel equally each appear to be worth 75 % of its
information, together 100 %. Adding up individual removal costs is wrong in both directions, depending on overlap.

Define the attribution `A_i = sum_p w_pi F_p`. These add up: `sum_i A_i = F`. Since `1 - 2w <= (1-w)^2 <= 1 - w` on [0, 1],

```
F - 2 A(S)  <=  F(S)  <=  F - A(S),      A(S) = sum_{i in S} A_i
```

in the positive-semidefinite order, for **any** set and any overlap. The Schur complement preserves this order, so the
bound also holds after marginalising exposure. This is what makes a guarantee for a whole set affordable: it takes one
8 x 8 sum per view and no assumption of independence.

**Approximation 3: removal reveals nothing.** What was hidden behind a removed Gaussian becomes visible in reality.
**Approximation 4: linearisation.** All of this is local to the current pose and map.

### Computing the attributions

The rasterizer blends colours, `C(p) = sum_i alpha_pi T_pi c_i`, so the gradient of `sum_p v(p) C(p)` with respect to `c_i`
is `sum_p alpha_pi T_pi v(p)`. With `v = F_p[j,k] / O_p` this is `A_i[j,k]`. A symmetric 8 x 8 matrix has 36 entries and a pass
carries three: twelve backward passes yield the exact attribution of every Gaussian. The thirteenth yields rendered mass
and residual.

## 6. Policy

For each reference view, a Gaussian has two shares, both fractions of that view's total:

- **pose share**: the largest eigenvalue of `L^-1 A_i L^-T`, its share of information in the direction it matters most for
  (or the mean over directions when `directional` is off);
- **visual share**: rendered mass divided by pixels.

"Important" means above the average share of the view. That gives four classes: both, localisation, visual, redundant.

When the map exceeds its budget it is reduced to the low watermark, by the least harmful means first:

1. **Archive** leaves outside every window view, longest unseen first. Reversible.
2. **Consolidate** the most similar pairs. A pair qualifies if one Gaussian can represent it: Runnalls' bound on the KL
   divergence is at most `ln(2)/2`, the value at which two equal Gaussians stop being unimodal (2 sigma apart), and the
   colours differ by less than the median photometric residual. The originals are archived.
3. **Evict with certificate**, smallest visual share first, as long as `F - 2 A(S)` keeps at least `1/g^2` of the information
   in every direction of every reference view. `g` is the tolerated growth of the pose standard deviation (1.05).
4. **Evict without certificate** if the budget still demands it, by `max(pose share, visual share)`: a Gaussian matters as
   much as its most important role. Both are fractions, so no weights are needed. `Report.uncertified` counts these.

Step 4 is where a small budget overrules the guarantee. The budget is hard; the guarantee is reported, not assumed.

**No optimality claim.** The certified set is chosen greedily. `log det F(S)` under the quadratic model is not submodular, so
the usual `1 - 1/e` bound does not apply.

**The reference moves.** A view that is measured again gets the current map as its new reference. The certificate limits the
loss between two measurements and not the loss since the start. Feedback watches the absolute level.

## 7. Feedback

A Schmitt trigger on the ratio of the current worst-direction standard deviation, or of the residual, to its running median:
above 1.5 the mode becomes `Guarded`, below 1.2 for three updates it returns. The median covers the
last 10 updates in either mode, so the trigger reacts to changes and a lasting shift of level becomes the new normal.
`Guarded` lowers `g` to 1.02, widens retrieval by a quarter of the image, and doubles the border inside which nothing is
archived.
