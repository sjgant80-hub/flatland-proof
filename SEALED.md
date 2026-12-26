# SEALED — flatland-proof, round 1

Written **before the first number**. Nothing below is changed after a result is seen. `node scripts/seal.mjs --check`
re-verifies this file and every kernel byte for byte in CI; `data/run.json` records the digest it ran under.

**The question.** Can a learner infer the existence and the parameters of a hidden coordinate purely from constraints
on its observable slice, and beat every matched learner that refuses to posit one?

---

## 0 · THE KILL CONDITION, in these words

> **If HIDDEN-AXIS reports an axis on FLAT or on SHUFFLED data, the result is VOID regardless of how well it did on
> the real generators.** A learner that always finds a hidden dimension has found nothing.

An axis is **reported** on a generator when the held-out-within-slice adaptation gain is **>= 1.10**. That is the only
rule, it is fixed here, and it is not widened later. FLAT has no hidden coordinate by construction. SHUFFLED is
SPHERE's own points with slice membership permuted, so its marginals are identical and its structure is destroyed.

---

## 1 · Generators (deterministic from seed 0x5EEDC0DE)

Observable input `x` in R^2, uniform on [-1.5, 1.5]^2. 24 points per slice. One hidden value per slice, shared by
every point in that slice, never shown to any learner. Shared shapes, fixed:

```
phi(x) = sin(2.1*x1 + 0.4) + 0.7*cos(1.3*x2 - 0.9) + 0.45*sin(0.9*x1*x2)
psi(x) = cos(1.7*x1 - 0.3) - 0.6*sin(2.3*x2 + 1.1)
```

| id | hidden value per slice | y | hidden parameter to recover | true value |
| --- | --- | --- | --- | --- |
| `SPHERE` | `h ~ U(-0.95R, 0.95R)` | `sqrt(R^2 - h^2) * phi(x)` | `R` | **1.3** |
| `TORUS` | `h ~ U(0, 2pi)` | `phiP(x1 + w*h) + 0.6*psiP(x2 - w*h)` | winding `w` | **3** |
| `HELIX` | `h ~ U(0, 5)` | `phi(x)*cos(2pi*h/p) + psi(x)*sin(2pi*h/p)` | pitch `p` | **2.5** |
| `PRODUCT` | `(a, b) ~ U(0, 2pi)^2` | `cos(a)*phi(x) + sin(b)*psi(x)` | the factorisation | **2 factors** |
| `OFFSET` | `c ~ N(0, 0.6^2)` | `phi(x) + c` | a shared offset, not a coordinate | **offset only** |
| `FLAT` | none | `phi(x) + eps`, `eps ~ N(0, 0.35^2)` per point | **nothing to find** | **no axis** |
| `SHUFFLED` | none | SPHERE's `(x, y)` pairs, slice membership permuted | **nothing to find** | **no axis** |

`phiP`, `psiP` are the 2pi-periodic shapes `sin(t) + 0.5*sin(2t + 0.7)` and `cos(t) - 0.4*cos(3t - 0.2)`.
Observation noise `N(0, 0.08^2)` is added to `y` on every generator except FLAT, whose noise is its only content.

`OFFSET` is a plausible-but-wrong **generator**: a real shared per-slice value that is an offset rather than a
coordinate. A method that cannot tell it from SPHERE is measuring "something is shared", not "an axis".

## 2 · The learners — identical architecture, identical weight count

Every learner is the **same network**: inputs `[x1, x2, s1, s2, s3]`, two hidden layers of 24 tanh units, linear head.
**769 weights, every learner, by construction** (24*5 + 24 + 24*24 + 24 + 24 + 1). The only difference is what the
three slots carry. A slot fed a constant contributes nothing a bias cannot already contribute, so no learner has more
*functional* capacity over `x` than any other: the slots are structural freedom, not capacity.

| learner | slots | free values fitted per unseen slice |
| --- | --- | --- |
| `SLICE-ONLY` | all three constant 0 | **0** |
| `HIDDEN-AXIS` | slot 1 free, 2 and 3 constant 0 | **1** (a coordinate) |
| `HIDDEN-AXIS-2` | slots 1,2 free | 2 (dimension sweep) |
| `HIDDEN-AXIS-3` | slots 1,2,3 free | 3 (dimension sweep) |
| `CONTROL-OFFSET` | all three constant 0 | **1** — an output offset, closed-form optimum |
| `CONTROL-SCALE` | all three constant 0 | **1** — an output scale, closed-form optimum |
| `CONTROL-BOTH` | all three constant 0 | **2** — output scale and offset, closed-form optimum |
| `MEAN` | — | 0; predicts the training mean (the absurd control) |

`CONTROL-OFFSET`, `CONTROL-SCALE` and `CONTROL-BOTH` are the **plausible controls**: the same weights, the same or a
larger per-slice adaptation budget, fitted to their exact optimum, and no structural freedom to use it as a
coordinate. `MEAN` is the absurd control and is no bar on its own. **If HIDDEN-AXIS cannot beat the best plausible
control it won on capacity or on adaptation, not on positing an axis.**

Training: 240,000 Adam steps for every learner at every data budget, so no budget is better optimised than another.
Cosine learning rate 3e-3 -> 3e-4, beta 0.9 / 0.999. Per-slice coordinates are trained jointly with the weights at 10x
the weight learning rate. Weight initialisation is the same seed and the same shape for every learner.

Latent per-slice values during training are not weights and are counted separately: HIDDEN-AXIS one per training
slice, the offset and scale controls one per training slice, CONTROL-BOTH two, SLICE-ONLY none. Both counts are
printed.

## 3 · The three scores, fixed here

- **S1 held-out error.** 120 fresh test slices never trained on. 6 of a slice's 24 points are context, the other 18 are
  held out. A learner fits its per-slice free values on the 6, then predicts the 18. Score is NMSE: mean squared error
  divided by the variance of `y` on those held-out points. Lower is better.
- **S2 sample efficiency.** S1 at **400 / 40 / 4** training slices. The claim under test is that positing the axis buys
  generalisation from less, so the advantage must be reported as a curve across the budget, not as one number.
- **S3 parameter recovery.** (a) Spearman |rho| between the recovered coordinate and the true hidden value over the 120
  test slices — needs no disclosure at all. (b) The generator's own parameter, recovered: `R`, `w`, `p`, the
  factorisation. The hidden axis has no unit of its own, so 30 **calibration slices** (separate from the 120) disclose
  their true hidden value to fix the affine map from the recovered coordinate to the hidden axis. **Nothing about R, w
  or p is ever disclosed.** `R` is then recovered on the 120 from the learner's own geometry:
  `R_hat(s) = |h_hat(s)| / sqrt(1 - rho_s^2)` where `rho_s` is the slice's predicted amplitude over a fixed probe grid
  divided by the amplitude at `h_hat = 0`. Mean and standard deviation across the 120 slices are the estimate and its
  error bar.

## 4 · Tolerances, fixed here and never widened

| what | threshold |
| --- | --- |
| an axis is reported | adaptation gain >= **1.10** |
| the recovered coordinate tracks the truth | Spearman \|rho\| >= **0.50** |
| a coordinate counts as used (dimension sweep) | NMSE(q) <= **0.95** x NMSE(q-1) |
| the win is structural, not capacity | HIDDEN-AXIS beats the best plausible control by >= **1.25x** |
| `R` recovered | \|R_hat - R\| / R <= **0.15** |
| `w` recovered | exactly 3 |
| `p` recovered | \|p_hat - p\| / p <= **0.15** |
| ruler control ratio | **1.25**, the same margin, with a plausible control required |

## 5 · The function-class sweep

Six fixed random function classes at **matched weight count and matched measured roughness** (each class's input
frequency is rescaled until its measured Lipschitz constant on a fixed 41x41 grid is within 2% of a common target):
`RFF-0.5`, `RFF-1`, `RFF-2`, `RFF-3` (random Fourier features, amplitude ~ k^-alpha), `MLP-2`, `MLP-4` (random tanh
nets), `POLY-5`, `PL-16` (piecewise linear, 16 knots). For each, a slice family is built from the class's own basis and
HIDDEN-AXIS is run against SLICE-ONLY. Four properties are **measured, not assumed**: spectral decay exponent (log-log
fit of the DCT amplitude spectrum), effective rank (exp of the entropy of the normalised singular values of the
slice-by-grid matrix), Lipschitz constant (max gradient on the grid), intrinsic dimension of the output set
(participation ratio of that matrix's spectrum). The reported finding is the **rank correlation between each property
and recoverability across the classes** — whichever property wins.

## 6 · Predictions, so the result can contradict them

- **P1** HIDDEN-AXIS beats SLICE-ONLY on SPHERE, TORUS, HELIX and PRODUCT.
- **P2** On SPHERE, `CONTROL-SCALE` matches HIDDEN-AXIS, because the sphere's hidden value enters as a pure amplitude
  and a per-slice scale is the right structure for it. **The sphere alone therefore proves nothing.**
- **P3** HIDDEN-AXIS beats the best plausible control by >= 1.25x on TORUS, HELIX and PRODUCT.
- **P4** The null does **not** fire: adaptation gain < 1.10 on FLAT and on SHUFFLED. This is the prediction most likely
  to be wrong — fitting one free scalar to six context points can chase the leading component of within-slice noise,
  and if it does, the method is dead as it stands.
- **P5** The advantage grows as the data budget shrinks.
- **P6** Effective rank of the slice-function family predicts recoverability; the Lipschitz constant does not.
- **P7** TORUS and HELIX need two coordinates, not one, because their hidden axis is a circle and one real scalar
  cannot cover a circle without a cut.

## 7 · What a red looks like

A red is kept and named, never widened away. If the null fires it is reported first and loudest and the claim is dead
for this method; the next substrate is constraining the hidden coordinate (a bottleneck, a sparsity prior, an
information penalty), not another generator. A result that passes on the generators and fails the null is a **VOID**,
not a partial win.

---

Seed `0x5EEDC0DE`. Every number in this build reproduces from it with `node src/run.mjs`.

> Powered by the Konomi architecture, created by Thomas Frumkin.

> DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.
