// generators.mjs — the objects. Each builds slices of an observable 2-D cross-section of something with one more
// coordinate than the learner can see. The hidden value is shared by every point in a slice and is never shown to any
// learner; the generator's own parameter (the radius, the winding, the pitch, the factorisation) is never shown either.
// Two of them have no hidden coordinate at all, and those two are the whole experiment.
//
// Sealed in SEALED.md section 1, before the first number. Pure and deterministic from the seed.
import { prng, gauss, permutation } from './rng.mjs';

export const D = 2;                       // observable coordinates a learner sees
export const XLO = -1.5, XHI = 1.5;       // the observable window
export const MPTS = 24;                   // points per slice
export const OBS_NOISE = 0.08;            // observation noise on y
export const FLAT_NOISE = 0.35;           // FLAT's only content

// the two fixed shapes, and their periodic forms
export const phi = (x1, x2) => Math.sin(2.1 * x1 + 0.4) + 0.7 * Math.cos(1.3 * x2 - 0.9) + 0.45 * Math.sin(0.9 * x1 * x2);
export const psi = (x1, x2) => Math.cos(1.7 * x1 - 0.3) - 0.6 * Math.sin(2.3 * x2 + 1.1);
export const phiP = (t) => Math.sin(t) + 0.5 * Math.sin(2 * t + 0.7);
export const psiP = (t) => Math.cos(t) - 0.4 * Math.cos(3 * t - 0.2);

export const TRUTH = { R: 1.3, w: 3, p: 2.5, factors: 2 };

/** The sealed roster. `hidden` is how many coordinates the object really has; 0 means there is nothing to find. */
export const GENERATORS = [
  { id: 'SPHERE',   hidden: 1, recover: 'R',             truth: TRUTH.R,       why: 'a sphere crossing the plane: the slice radius and the height obey r^2 + h^2 = R^2' },
  { id: 'TORUS',    hidden: 1, recover: 'winding',       truth: TRUTH.w,       why: 'a ring: the slice shape advances a whole number of turns as the hidden angle goes once around' },
  { id: 'HELIX',    hidden: 1, recover: 'pitch',         truth: TRUTH.p,       why: 'a helix: the slice rotates through the two shapes once per pitch along the hidden axis' },
  { id: 'PRODUCT',  hidden: 2, recover: 'factorisation', truth: TRUTH.factors, why: 'two independent hidden angles, one per factor: a single coordinate cannot carry both' },
  { id: 'OFFSET',   hidden: 1, recover: 'offset only',   truth: null,          why: 'a real shared per-slice value that is an offset, not a coordinate: the plausible-but-wrong object' },
  { id: 'FLAT',     hidden: 0, recover: 'nothing',       truth: null,          why: 'no hidden coordinate exists. Every slice is the same shape and independent noise' },
  { id: 'SHUFFLED', hidden: 0, recover: 'nothing',       truth: null,          why: "the sphere's own points with slice membership permuted: identical marginals, no structure" },
];

/** Allocate a dataset shell. X is S*MPTS*D, Y is S*MPTS, H is S*hd (the truth, kept for scoring only). */
const shell = (id, S, M, hd) => ({
  id, D, S, M, hd,
  X: new Float64Array(S * M * D), Y: new Float64Array(S * M), H: new Float64Array(S * Math.max(1, hd)),
});

/**
 * build(id, S, seed, M) → a dataset of S slices of M points.
 * Every generator draws its observable points the same way from the same stream, so the only difference between two
 * generators is how the hidden value enters y.
 */
export function build(id, S, seed, M = MPTS) {
  const spec = GENERATORS.find((g) => g.id === id);
  if (!spec) throw new Error(`no generator ${id}`);
  if (id === 'SHUFFLED') return shuffleSlices(build('SPHERE', S, seed, M), seed ^ 0x5417);
  const d = shell(id, S, M, spec.hidden);
  const r = prng(seed);
  for (let s = 0; s < S; s++) {
    // the hidden value(s) for this slice
    let h1 = 0, h2 = 0;
    if (id === 'SPHERE') h1 = (2 * r() - 1) * 0.95 * TRUTH.R;
    else if (id === 'TORUS') h1 = r() * 2 * Math.PI;
    else if (id === 'HELIX') h1 = r() * 5;
    else if (id === 'PRODUCT') { h1 = r() * 2 * Math.PI; h2 = r() * 2 * Math.PI; }
    else if (id === 'OFFSET') h1 = gauss(r) * 0.6;
    // FLAT needs no line: it has no hidden value, and h1 is already 0
    if (spec.hidden >= 1) d.H[s * Math.max(1, spec.hidden)] = h1;
    if (spec.hidden >= 2) d.H[s * spec.hidden + 1] = h2;
    for (let m = 0; m < M; m++) {
      const o = (s * M + m) * D;
      const x1 = XLO + (XHI - XLO) * r(), x2 = XLO + (XHI - XLO) * r();
      d.X[o] = x1; d.X[o + 1] = x2;
      let y = 0;
      if (id === 'SPHERE') y = Math.sqrt(Math.max(0, TRUTH.R * TRUTH.R - h1 * h1)) * phi(x1, x2);
      else if (id === 'TORUS') y = phiP(x1 + TRUTH.w * h1) + 0.6 * psiP(x2 - TRUTH.w * h1);
      else if (id === 'HELIX') y = phi(x1, x2) * Math.cos(2 * Math.PI * h1 / TRUTH.p) + psi(x1, x2) * Math.sin(2 * Math.PI * h1 / TRUTH.p);
      else if (id === 'PRODUCT') y = Math.cos(h1) * phi(x1, x2) + Math.sin(h2) * psi(x1, x2);
      else if (id === 'OFFSET') y = phi(x1, x2) + h1;
      else if (id === 'FLAT') y = phi(x1, x2) + gauss(r) * FLAT_NOISE;
      d.Y[s * M + m] = y + (id === 'FLAT' ? 0 : gauss(r) * OBS_NOISE);
    }
  }
  return d;
}

/**
 * shuffleSlices(d, seed) → the same (x, y) pairs with slice membership permuted. Identical marginals, and any value
 * shared inside a slice is gone. The second null.
 */
export function shuffleSlices(d, seed) {
  const n = d.S * d.M, perm = permutation(n, seed), W = d.D || D;   // a stranger's file has as many columns as it has
  const out = { id: 'SHUFFLED', D: W, S: d.S, M: d.M, hd: 0, X: new Float64Array(n * W), Y: new Float64Array(n), H: new Float64Array(d.S) };
  for (let i = 0; i < n; i++) {
    const src = perm[i];
    for (let k = 0; k < W; k++) out.X[i * W + k] = d.X[src * W + k];
    out.Y[i] = d.Y[src];
  }
  return out;
}

/** The fixed probe grid every amplitude is read on: g x g points across the observable window. */
export function probeGrid(g = 7) {
  const X = new Float64Array(g * g * D);
  for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) {
    const o = (i * g + j) * D;
    X[o] = XLO + (XHI - XLO) * (g === 1 ? 0.5 : i / (g - 1));
    X[o + 1] = XLO + (XHI - XLO) * (g === 1 ? 0.5 : j / (g - 1));
  }
  return { X, n: g * g };
}

/** The variance of y over a set of row indices — the denominator every error is normalised by. */
export function variance(Y, rows) {
  if (!rows.length) return 0;
  let m = 0;
  for (const i of rows) m += Y[i];
  m /= rows.length;
  let v = 0;
  for (const i of rows) v += (Y[i] - m) * (Y[i] - m);
  return v / rows.length;
}
