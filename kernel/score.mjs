// score.mjs — the three sealed scores, the null decision, the dimension sweep and parameter recovery.
// Every threshold here is the one written in SEALED.md section 4 before the first number. None is widened.
import { spearman, mean, sd } from './rng.mjs';
import { variance, probeGrid, TRUTH, D as DOBS } from './generators.mjs';
import { fitSlots, fitAffine, mse, SLOTS } from './learners.mjs';

export const CONTEXT = 6;                 // points of an unseen slice a learner may fit its free values on
export const THRESH = Object.freeze({
  axis: 1.10,            // an axis is REPORTED at or above this adaptation gain
  recover: 0.50,         // the recovered coordinate tracks the truth at or above this correlation
  coordUsed: 0.95,       // a coordinate counts as used when it cuts the error to this share or less
  structural: 1.25,      // HIDDEN-AXIS must beat the best plausible control by this to call the win structural
  paramRel: 0.15,        // a recovered R or pitch counts when within this relative error
});

/** split(S, M) → for each slice, the CONTEXT rows a learner may fit on and the rows it is scored on. */
export function split(S, M, k = CONTEXT) {
  const ctx = [], held = [];
  for (let s = 0; s < S; s++) {
    const c = [], h = [];
    for (let m = 0; m < M; m++) (m < k ? c : h).push(s * M + m);
    ctx.push(c); held.push(h);
  }
  return { ctx, held };
}

/**
 * score(model, data, adaptKind, q) → the sealed held-out error and the adaptation gain.
 * A learner fits its free values on CONTEXT points of a slice it has never seen, then is scored on the other 18.
 * `nmseNoAdapt` is the same learner with no context at all: its slots at the mean of what training found, its output
 * affine at identity. The ratio of the two is the statistic the null kill condition reads.
 */
export function score(model, data, adaptKind, q) {
  const { X, Y, S, M } = data, { ctx, held } = split(S, M);
  const DD = model.net.D;              // the learner's own input width: a stranger's file has as many columns as it has
  const allHeld = held.flat(), varY = variance(Y, allHeld);
  let sum = 0, sumNo = 0, nRows = 0;
  const fitted = [];
  for (let s = 0; s < S; s++) {
    let sl = model.base, aff = null;
    if (adaptKind === 'slot') sl = fitSlots(model, X, Y, ctx[s], q);
    else if (adaptKind !== 'none' && adaptKind !== 'mean') aff = fitAffine(model, X, Y, ctx[s], adaptKind, model.base);
    fitted.push([...sl].slice(0, Math.max(1, q)));
    for (const i of held[s]) {
      const t = Y[i];
      let p, pNo;
      if (adaptKind === 'mean') { p = model.trainMean; pNo = model.trainMean; }
      else {
        p = model.predict(X, i * DD, sl);
        if (aff) p = aff.a * p + aff.b;
        pNo = model.predict(X, i * DD, model.base);
      }
      sum += (p - t) * (p - t); sumNo += (pNo - t) * (pNo - t); nRows++;
    }
  }
  const nmse = varY > 0 ? (sum / nRows) / varY : 0;
  const nmseNoAdapt = varY > 0 ? (sumNo / nRows) / varY : 0;
  return { nmse, nmseNoAdapt, gain: nmse > 0 ? nmseNoAdapt / nmse : 1, fitted, varY, rows: nRows };
}

/**
 * scoreOracle(model, data, q) — the same held-out score with the generator's own hidden value put straight into the
 * slots. It is the ceiling: how well the slice could be predicted if the hidden coordinate were simply known. The gap
 * between it and HIDDEN-AXIS is what inferring the coordinate costs.
 */
export function scoreOracle(model, data, q) {
  const { X, Y, S, M, hd } = data, { held } = split(S, M);
  const allHeld = held.flat(), varY = variance(Y, allHeld);
  const sl = new Float64Array(SLOTS), DD = model.net.D;
  let sum = 0, n = 0;
  for (let s = 0; s < S; s++) {
    for (let i = 0; i < SLOTS; i++) sl[i] = i < q ? (data.H[s * Math.max(1, hd || 1) + i] || 0) : 0;
    for (const i of held[s]) { const p = model.predict(X, i * DD, sl); sum += (p - Y[i]) * (p - Y[i]); n++; }
  }
  return varY > 0 ? (sum / n) / varY : 0;
}

/** reportsAxis(gain) — THE KILL CONDITION'S OWN TEST. Sealed at 1.10 and never widened. */
export const reportsAxis = (gain) => gain >= THRESH.axis;

// --------------------------------------------------------------------------- recovery
const corr = (a, b) => {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  const ma = mean(a.slice(0, n)), mb = mean(b.slice(0, n));
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
  return da === 0 || db === 0 ? 0 : num / Math.sqrt(da * db);
};

/**
 * circularLinear(h, theta) — Mardia's circular-linear correlation between a recovered scalar and a true ANGLE.
 * Reported BESIDE the sealed Spearman, never instead of it: Spearman is the wrong statistic for an angle, and saying
 * so is not the same as moving the threshold.
 */
export function circularLinear(h, theta) {
  const c = theta.map(Math.cos), s = theta.map(Math.sin);
  const rc = corr(h, c), rs = corr(h, s), rcs = corr(c, s);
  const den = 1 - rcs * rcs;
  if (Math.abs(den) < 1e-12) return 0;
  return Math.sqrt(Math.max(0, (rc * rc + rs * rs - 2 * rc * rs * rcs) / den));
}

/** The angle a two-coordinate learner recovered for each slice. */
export const anglesOf = (fitted) => fitted.map((f) => Math.atan2(f[1] ?? 0, f[0] ?? 0));

/**
 * calibrate(hHat, hTrue) → the affine map from the recovered coordinate to the hidden axis's own unit:
 *   hTrue ~= alpha * hHat + beta          (forward)
 * `atZero` is the recovered coordinate at which that map reads zero, -beta/alpha, which is where the amplitude of a
 * sphere's widest slice is read. Note the direction: the map is APPLIED forward. The first version of recoverRadius
 * applied it backwards, as (hHat - beta) / alpha, and returned a radius of 5.49 against a true 1.3 with a standard
 * deviation of 4.46 - absurd enough that the number itself found the defect.
 */
export function calibrate(hHat, hTrue) {
  const mh = mean(hHat), mt = mean(hTrue);
  let num = 0, den = 0;
  for (let i = 0; i < hHat.length; i++) { num += (hHat[i] - mh) * (hTrue[i] - mt); den += (hHat[i] - mh) * (hHat[i] - mh); }
  const alpha = den > 1e-12 ? num / den : 1;
  return { alpha, beta: mt - alpha * mh, atZero: alpha === 0 ? 0 : (0 - (mt - alpha * mh)) / alpha };
}

/**
 * recoverRadius(model, data, cal) → R, from the learner's own geometry and nothing else.
 * For every unseen slice: the amplitude of its predicted surface over the fixed probe grid, divided by the amplitude
 * the same learner predicts at the calibrated zero of the hidden axis, is the slice's radius as a share of the largest.
 * r = rho*R and r^2 + h^2 = R^2 give R = |h| / sqrt(1 - rho^2). Nothing about R is ever disclosed.
 */
export function recoverRadius(model, fitted, cal, grid = probeGrid()) {
  const amp = (slotValue) => {
    const sl = new Float64Array(SLOTS); sl[0] = slotValue;
    let m = 0;
    for (let i = 0; i < grid.n; i++) { const p = model.predict(grid.X, i * model.net.D, sl); m += p * p; }
    return Math.sqrt(m / grid.n);
  };
  const a0 = amp(cal.atZero);
  const est = [];
  let jn = 0, jd = 0;
  let skipped = 0;
  for (const f of fitted) {
    const hCal = cal.alpha * f[0] + cal.beta;        // the recovered hidden value, in the hidden axis's own unit
    const rho = a0 > 1e-9 ? amp(f[0]) / a0 : 1;
    if (!(rho < 1 - 1e-6) || !Number.isFinite(rho)) { skipped++; continue; }
    const R = Math.abs(hCal) / Math.sqrt(1 - rho * rho);
    if (Number.isFinite(R) && R > 0 && R < 20) est.push(R); else skipped++;
  }
  // The sealed estimate is the MEAN of the per-slice readings above, and it stays the sealed estimate. Dividing by
  // sqrt(1 - rho^2) per slice is ill-conditioned near the widest slice, where rho approaches 1, so that mean carries a
  // wide error bar by construction. Beside it, and labelled as a post-hoc diagnostic rather than a score: the same
  // constraint solved once over every slice together, R^2 (1 - rho^2) = h^2, which is well conditioned.
  for (const f of fitted) {
    const hCal = cal.alpha * f[0] + cal.beta, rho = a0 > 1e-9 ? amp(f[0]) / a0 : 1, w = 1 - rho * rho;
    if (!Number.isFinite(w)) continue;
    jn += w * hCal * hCal; jd += w * w;
  }
  const joint = jd > 1e-12 ? Math.sqrt(jn / jd) : null;
  return { estimates: est, R: est.length ? mean(est) : null, sd: sd(est), used: est.length, skipped,
    jointR: joint, jointLabel: 'post-hoc diagnostic, not the sealed estimate: the same constraint solved once over every slice together instead of per slice' };
}

/** recoverWinding(angles, hTrue) → the whole number of turns the slice shape makes per turn of the hidden angle. */
export function recoverWinding(angles, hTrue, maxW = 8) {
  const scores = [];
  for (let k = 1; k <= maxW; k++) {
    let cr = 0, ci = 0;
    for (let i = 0; i < angles.length; i++) { const d = angles[i] - k * hTrue[i]; cr += Math.cos(d); ci += Math.sin(d); }
    scores.push({ w: k, align: Math.hypot(cr, ci) / angles.length });
  }
  scores.sort((a, b) => b.align - a.align);
  return { w: scores[0].w, align: scores[0].align, runnerUp: scores[1], all: scores };
}

/** recoverPitch(angles, hTrue) → the distance along the hidden axis that returns the slice to itself. */
export function recoverPitch(angles, hTrue, lo = 0.5, hi = 6, stepN = 5501) {
  let best = { p: lo, align: -1 };
  for (let k = 0; k < stepN; k++) {
    const p = lo + (hi - lo) * k / (stepN - 1);
    let cr = 0, ci = 0;
    for (let i = 0; i < angles.length; i++) { const d = angles[i] - 2 * Math.PI * hTrue[i] / p; cr += Math.cos(d); ci += Math.sin(d); }
    const align = Math.hypot(cr, ci) / angles.length;
    if (align > best.align) best = { p, align };
  }
  return best;
}

/**
 * dimensionOf(nmseByQ) → how many coordinates the data actually supports, by the sealed rule: a coordinate counts as
 * used when it cuts the held-out error to THRESH.coordUsed of the previous count or less. Counting stops at the first
 * coordinate that does not.
 */
export function dimensionOf(nmseByQ) {
  let q = 0;
  for (let k = 1; k < nmseByQ.length; k++) {
    if (nmseByQ[k] <= THRESH.coordUsed * nmseByQ[k - 1]) q = k; else break;
  }
  return q;
}

/**
 * binnedR2(hHat, hTrue, bins) — how much of the true hidden value knowing the recovered coordinate explains, with NO
 * assumption that the relation is monotone or linear: the recovered coordinate is cut into equal-count bins and the
 * variance of the truth within a bin is compared with its variance overall. Reported BESIDE the sealed Spearman, never
 * instead of it. It exists because a slice can fix the hidden value only up to the object's own symmetry — a sphere
 * cannot show which side of the equator a slice came from — and Spearman reads that as no recovery at all.
 */
export function binnedR2(hHat, hTrue, bins = 8) {
  const n = Math.min(hHat.length, hTrue.length);
  if (n < bins * 2) return 0;
  const order = [...Array(n).keys()].sort((a, b) => hHat[a] - hHat[b]);
  const all = order.map((i) => hTrue[i]);
  const mu = mean(all);
  const tot = all.reduce((a, v) => a + (v - mu) * (v - mu), 0);
  if (tot <= 0) return 0;
  let within = 0;
  const per = Math.floor(n / bins);
  for (let b = 0; b < bins; b++) {
    const lo = b * per, hi = b === bins - 1 ? n : (b + 1) * per;
    const seg = all.slice(lo, hi);
    const m = mean(seg);
    within += seg.reduce((a, v) => a + (v - m) * (v - m), 0);
  }
  return Math.max(0, 1 - within / tot);
}

export { spearman };
