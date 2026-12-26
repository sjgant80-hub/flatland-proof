// learners.mjs — ONE network, eight learners. Every learner has the same inputs [x1, x2, slot1, slot2, slot3], the same
// two hidden layers of 24 tanh units, the same linear head and therefore the SAME 769 weights, by construction. The
// only difference between them is what the three slots carry:
//
//   SLICE-ONLY        every slot a constant 0                  — refuses to posit a coordinate
//   HIDDEN-AXIS       slot 1 free, one value per slice          — posits exactly one
//   HIDDEN-AXIS-2/3   slots 1-2 / 1-3 free                      — the dimension sweep
//   CONTROL-*         slots constant, a per-slice OUTPUT offset / scale / both, at its exact optimum
//   MEAN              the training mean (the absurd control)
//
// A slot fed a constant contributes nothing a bias cannot already contribute, so no learner holds more capacity over x
// than another. The slot is structural freedom, not capacity. That is the whole comparison, and it is why the counts
// are equal rather than merely close.
//
// Training discipline carried from the predecessor (fold-confinement/kernel/students.mjs): Adam, cosine learning rate,
// one deterministic pass order, no randomness after the seed. Fixed STEP COUNT rather than epochs, so a small data
// budget is not also a worse-optimised one.
import { prng, gauss, permutation, mean } from './rng.mjs';

export const SLOTS = 3, H1 = 24, H2 = 24;
export const STEPS = 240000, LR0 = 3e-3, LR1 = 3e-4, LR_SLOT = 10;
const B1 = 0.9, B2 = 0.999, EPS = 1e-8;
const tanh = Math.tanh;

/** The weight count, which every learner shares. 24*(D+3) + 24 + 24*24 + 24 + 24 + 1. */
export const countWeights = (D, h1 = H1, h2 = H2) => { const i = D + SLOTS; return h1 * i + h1 + h2 * h1 + h2 + h2 + 1; };

/** The free values a learner fits on an unseen slice, and whether they can act as a coordinate. */
export const LEARNERS = [
  { id: 'SLICE-ONLY',     q: 0, adapt: 'none',   plausible: false, role: 'the floor: it refuses to posit a coordinate' },
  { id: 'HIDDEN-AXIS',    q: 1, adapt: 'slot',   plausible: false, role: 'one free coordinate, used as a coordinate' },
  { id: 'CONTROL-SCALE',  q: 0, adapt: 'scale',  plausible: true,  role: 'plausible control: one free value, an output scale at its exact optimum' },
  { id: 'CONTROL-OFFSET', q: 0, adapt: 'offset', plausible: true,  role: 'plausible control: one free value, an output offset at its exact optimum' },
  { id: 'CONTROL-BOTH',   q: 0, adapt: 'affine', plausible: true,  role: 'plausible control: TWO free values, scale and offset, at their exact optimum' },
  { id: 'MEAN',           q: 0, adapt: 'mean',   plausible: false, role: 'the absurd control: the training mean, and no bar on its own' },
];
export const SWEEP = [0, 1, 2, 3];        // the dimension sweep: how many coordinates the learner may posit

// --------------------------------------------------------------------------- the network
function net(D, seed, h1 = H1, h2 = H2) {
  const r = prng(seed), inp = D + SLOTS;
  const mk = (n, fan) => Float64Array.from({ length: n }, () => gauss(r) / Math.sqrt(fan));
  return {
    D, inp, h1, h2,
    W1: mk(h1 * inp, inp), b1: new Float64Array(h1),
    W2: mk(h2 * h1, h1), b2: new Float64Array(h2),
    W3: mk(h2, h2), b3: new Float64Array(1),
    a1: new Float64Array(h1), a2: new Float64Array(h2),
    d1: new Float64Array(h1), d2: new Float64Array(h2),
  };
}
const slots = (n) => ({ m: new Float64Array(n), v: new Float64Array(n) });
function moments(N) {
  return { W1: slots(N.W1.length), b1: slots(N.b1.length), W2: slots(N.W2.length), b2: slots(N.b2.length), W3: slots(N.W3.length), b3: slots(1) };
}

/** forward(N, X, off, sl) → the prediction, with the three slot values in sl. */
export function forward(N, X, off, sl) {
  const { h1, h2, D } = N;
  for (let j = 0; j < h1; j++) {
    let z = N.b1[j]; const w = j * N.inp;
    for (let i = 0; i < D; i++) z += N.W1[w + i] * X[off + i];
    for (let i = 0; i < SLOTS; i++) z += N.W1[w + D + i] * sl[i];
    N.a1[j] = tanh(z);
  }
  for (let j = 0; j < h2; j++) {
    let z = N.b2[j]; const w = j * h1;
    for (let i = 0; i < h1; i++) z += N.W2[w + i] * N.a1[i];
    N.a2[j] = tanh(z);
  }
  let o = N.b3[0];
  for (let i = 0; i < h2; i++) o += N.W3[i] * N.a2[i];
  return o;
}

const ZERO = new Float64Array(SLOTS);

/**
 * train(data, { q, seed, steps }) → a trained learner.
 * q free slots are trained jointly with the weights, one value per training slice, at LR_SLOT times the weight rate.
 * Everything else is deterministic from the seed: the initialisation, the pass order and the schedule.
 */
export function train(data, { q = 0, seed = 1, steps = STEPS, oracle = false } = {}) {
  const { X, Y, S, M, D } = data;
  const N = net(D, seed), A = moments(N);
  const hs = new Float64Array(S * SLOTS);          // every learner carries three, only q of them move
  // THE ORACLE: the slots are handed the generator's own hidden value and never trained. It is not one of the sealed
  // learners; it is the upper bound they are read against, and it can only make the sealed learners look worse.
  if (oracle) for (let s = 0; s < S; s++) for (let i = 0; i < q; i++) hs[s * SLOTS + i] = data.H[s * Math.max(1, data.hd || 1) + i] || 0;
  const aHS = slots(S * SLOTS);
  const n = S * M, order = permutation(n, seed ^ 0x0DE4);
  const sl = new Float64Array(SLOTS);
  let t = 0;
  for (let step = 0; step < steps; step++) {
    const idx = order[step % n], s = (idx / M) | 0, off = idx * D;
    const frac = steps <= 1 ? 1 : step / (steps - 1);
    const lr = LR1 + 0.5 * (LR0 - LR1) * (1 + Math.cos(Math.PI * frac));
    t++;
    const bc1 = 1 - Math.pow(B1, t), bc2 = 1 - Math.pow(B2, t);
    for (let i = 0; i < SLOTS; i++) sl[i] = i < q ? hs[s * SLOTS + i] : 0;
    const out = forward(N, X, off, sl), err = out - Y[idx];
    const upd = (arr, m, i, g) => {
      m.m[i] = B1 * m.m[i] + (1 - B1) * g;
      m.v[i] = B2 * m.v[i] + (1 - B2) * g * g;
      arr[i] -= lr * (m.m[i] / bc1) / (Math.sqrt(m.v[i] / bc2) + EPS);
    };
    // head
    for (let i = 0; i < N.h2; i++) { N.d2[i] = err * N.W3[i] * (1 - N.a2[i] * N.a2[i]); upd(N.W3, A.W3, i, err * N.a2[i]); }
    upd(N.b3, A.b3, 0, err);
    // layer 2
    N.d1.fill(0);
    for (let j = 0; j < N.h2; j++) {
      const g = N.d2[j], w = j * N.h1;
      upd(N.b2, A.b2, j, g);
      for (let i = 0; i < N.h1; i++) { N.d1[i] += g * N.W2[w + i]; upd(N.W2, A.W2, w + i, g * N.a1[i]); }
    }
    for (let i = 0; i < N.h1; i++) N.d1[i] *= (1 - N.a1[i] * N.a1[i]);
    // layer 1, and the slots that are free
    const gSlot = new Float64Array(SLOTS);
    for (let j = 0; j < N.h1; j++) {
      const g = N.d1[j], w = j * N.inp;
      upd(N.b1, A.b1, j, g);
      for (let i = 0; i < D; i++) upd(N.W1, A.W1, w + i, g * X[off + i]);
      for (let i = 0; i < SLOTS; i++) { gSlot[i] += g * N.W1[w + D + i]; upd(N.W1, A.W1, w + D + i, g * sl[i]); }
    }
    for (let i = 0; i < q && !oracle; i++) {
      const k = s * SLOTS + i;
      aHS.m[k] = B1 * aHS.m[k] + (1 - B1) * gSlot[i];
      aHS.v[k] = B2 * aHS.v[k] + (1 - B2) * gSlot[i] * gSlot[i];
      hs[k] -= LR_SLOT * lr * (aHS.m[k] / bc1) / (Math.sqrt(aHS.v[k] / bc2) + EPS);
    }
  }
  // the value a slot takes when there is no context to fit it on: the mean of what training found
  const base = new Float64Array(SLOTS);
  for (let i = 0; i < q; i++) { let m = 0; for (let s = 0; s < S; s++) m += hs[s * SLOTS + i]; base[i] = m / S; }
  let ym = 0;
  for (let i = 0; i < n; i++) ym += Y[i];
  return {
    net: N, q, hs, base, oracle, trainMean: ym / n, weights: countWeights(D), latentsPerSlice: oracle ? 0 : q, trainSlices: S,
    predict: (Xs, off, sl2) => forward(N, Xs, off, sl2 || ZERO),
  };
}

// --------------------------------------------------------------------------- fitting one unseen slice
/** mse(model, X, Y, rows, sl, aff) → mean squared error over those rows under slot values sl and output affine aff. */
export function mse(model, X, Y, rows, sl, aff) {
  let m = 0;
  for (const i of rows) {
    let p = model.predict(X, i * model.net.D, sl);
    if (aff) p = aff.a * p + aff.b;
    m += (p - Y[i]) * (p - Y[i]);
  }
  return rows.length ? m / rows.length : 0;
}

export const GRID_LO = -4, GRID_HI = 4, GRID_N = 81, REFINE = 20;

/**
 * fitSlots(model, X, Y, rows, q) → the q slot values that best fit those rows. A deterministic grid over the sealed
 * range then bisection refinement, swept over the coordinates three times. No randomness, no gradient, no clock.
 */
export function fitSlots(model, X, Y, rows, q) {
  const sl = new Float64Array(SLOTS);
  for (let i = 0; i < q; i++) sl[i] = model.base[i];
  for (let sweep = 0; sweep < 3; sweep++) {
    for (let i = 0; i < q; i++) {
      let bestV = sl[i], bestE = Infinity;
      for (let g = 0; g < GRID_N; g++) {
        sl[i] = GRID_LO + (GRID_HI - GRID_LO) * g / (GRID_N - 1);
        const e = mse(model, X, Y, rows, sl);
        if (e < bestE) { bestE = e; bestV = sl[i]; }
      }
      let lo = bestV - (GRID_HI - GRID_LO) / (GRID_N - 1), hi = bestV + (GRID_HI - GRID_LO) / (GRID_N - 1);
      for (let k = 0; k < REFINE; k++) {
        const m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
        sl[i] = m1; const e1 = mse(model, X, Y, rows, sl);
        sl[i] = m2; const e2 = mse(model, X, Y, rows, sl);
        if (e1 < e2) hi = m2; else lo = m1;
      }
      sl[i] = (lo + hi) / 2;
    }
  }
  return sl;
}

/**
 * fitAffine(model, X, Y, rows, kind) → the exact least-squares optimum of a per-slice output scale, offset or both.
 * Closed form on purpose: the control gets its true optimum while the coordinate is fitted by search, so the
 * comparison errs in the control's favour.
 */
export function fitAffine(model, X, Y, rows, kind, sl) {
  if (kind === 'none') return { a: 1, b: 0 };
  const at = sl || model.base || ZERO;
  const P = rows.map((i) => model.predict(X, i * model.net.D, at)), T = rows.map((i) => Y[i]);
  if (kind === 'offset') return { a: 1, b: mean(T) - mean(P) };
  if (kind === 'scale') { let pp = 0, pt = 0; for (let i = 0; i < P.length; i++) { pp += P[i] * P[i]; pt += P[i] * T[i]; } return { a: pp > 1e-12 ? pt / pp : 1, b: 0 }; }
  if (kind === 'affine') {
    const mp = mean(P), mt = mean(T);
    let num = 0, den = 0;
    for (let i = 0; i < P.length; i++) { num += (P[i] - mp) * (T[i] - mt); den += (P[i] - mp) * (P[i] - mp); }
    const a = den > 1e-12 ? num / den : 1;
    return { a, b: mt - a * mp };
  }
  return { a: 1, b: 0 };
}
