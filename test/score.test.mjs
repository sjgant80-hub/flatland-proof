import { test } from 'node:test';
import assert from 'node:assert/strict';
import { split, score, scoreOracle, reportsAxis, dimensionOf, binnedR2, circularLinear, anglesOf, calibrate,
         recoverRadius, recoverWinding, recoverPitch, THRESH, CONTEXT, spearman } from '../kernel/score.mjs';
import { build, TRUTH, probeGrid, variance, D } from '../kernel/generators.mjs';
import { train, SLOTS } from '../kernel/learners.mjs';

/** A stand-in learner with a known shape, so a score can be checked against arithmetic rather than against itself. */
const standIn = (f) => ({ net: { D }, base: new Float64Array(SLOTS), trainMean: 0, predict: (X, off, sl) => f(X, off, sl || new Float64Array(SLOTS)) });
/** A dataset of S slices of M points, with y given by g(x1, x2, s). */
function made(S, M, g, hd = 1, H = null) {
  const d = { id: 'MADE', D, S, M, hd, X: new Float64Array(S * M * D), Y: new Float64Array(S * M), H: new Float64Array(S * Math.max(1, hd)) };
  for (let s = 0; s < S; s++) {
    if (H) for (let k = 0; k < Math.max(1, hd); k++) d.H[s * Math.max(1, hd) + k] = H(s, k);
    for (let m = 0; m < M; m++) {
      const o = (s * M + m) * D, x1 = (m % 5) * 0.3 - 0.6, x2 = ((m * 7) % 5) * 0.3 - 0.6;
      d.X[o] = x1; d.X[o + 1] = x2; d.Y[s * M + m] = g(x1, x2, s);
    }
  }
  return d;
}

test('the thresholds are exactly the sealed ones, and nothing widened them', () => {
  assert.deepEqual({ ...THRESH }, { axis: 1.10, recover: 0.50, coordUsed: 0.95, structural: 1.25, paramRel: 0.15 });
  assert.equal(CONTEXT, 6);
});

test('THE KILL CONDITION fires exactly at its sealed threshold and nowhere else', () => {
  assert.equal(reportsAxis(1.10), true, 'the threshold itself must report an axis');
  assert.equal(reportsAxis(1.0999999), false);
  assert.equal(reportsAxis(1.11), true);
  assert.equal(reportsAxis(0.5), false);
  assert.equal(reportsAxis(100), true);
});

test('a slice gives six points to fit on and the rest to be scored on, and the two never overlap', () => {
  const { ctx, held } = split(5, 24);
  assert.equal(ctx.length, 5);
  for (let s = 0; s < 5; s++) {
    assert.equal(ctx[s].length, 6);
    assert.equal(held[s].length, 18);
    assert.equal(new Set([...ctx[s], ...held[s]]).size, 24, 'a point is both fitted on and scored on');
    for (const i of ctx[s]) assert.ok(i >= s * 24 && i < (s + 1) * 24, 'a context point came from another slice');
  }
});

test('a coordinate counts as used only when it cuts the error to the sealed share or less', () => {
  assert.equal(dimensionOf([1, 0.5, 0.4, 0.39]), 2);
  assert.equal(dimensionOf([1, 0.95, 0.9]), 2, '0.95 exactly is a cut, by the sealed rule');
  assert.equal(dimensionOf([1, 0.950001, 0.5]), 0, 'counting must stop at the first coordinate that does not pay');
  assert.equal(dimensionOf([1]), 0);
  assert.equal(dimensionOf([1, 1.4, 0.1]), 0);
});

test('binned recovery is blind to how the coordinate is scaled, and reads nothing from noise', () => {
  const n = 160, h = Array.from({ length: n }, (_, i) => -2 + 4 * i / (n - 1));
  assert.ok(binnedR2(h, h) > 0.97);
  assert.ok(binnedR2(h.map((v) => Math.exp(v) * 3 - 1), h) > 0.97, 'a monotone rescaling changed the reading');
  assert.ok(binnedR2(h.map((v) => -v), h) > 0.97, 'a flipped coordinate reads as no recovery');
  const r = (() => { let s = 7; return () => (s = (s * 1103515245 + 12345) % 2147483648) / 2147483648; })();
  assert.ok(binnedR2(h.map(r), h) < 0.25, 'noise reads as recovery');
  assert.equal(binnedR2([1, 2], [1, 2]), 0, 'too few points must read zero, not a crash');
  assert.equal(binnedR2(h, h.map(() => 5)), 0, 'a constant truth must read zero');
});

test('circular-linear correlation sees an angle a rank correlation cannot', () => {
  const n = 200, th = Array.from({ length: n }, (_, i) => 2 * Math.PI * i / n);
  const hHat = th.map((t) => Math.cos(t));
  assert.ok(circularLinear(hHat, th) > 0.6, 'a clean cosine of the angle reads as no relation');
  assert.ok(Math.abs(spearman(hHat, th)) < 0.3, 'the rank correlation was supposed to be blind to this');
  assert.deepEqual(anglesOf([[1, 0], [0, 1]]).map((a) => +a.toFixed(6)), [0, +(Math.PI / 2).toFixed(6)]);
  assert.equal(anglesOf([[1]])[0], 0, 'one coordinate has no angle and must not crash');
});

test('calibration gives the hidden axis a unit and nothing more', () => {
  const hHat = [0, 1, 2, 3, 4], hTrue = hHat.map((v) => 2.5 * v + 7);
  const c = calibrate(hHat, hTrue);
  assert.ok(Math.abs(c.alpha - 2.5) < 1e-9 && Math.abs(c.beta - 7) < 1e-9);
  assert.ok(Math.abs(c.atZero - -2.8) < 1e-9, 'the coordinate that maps to a true zero is wrong');
  const flat = calibrate([1, 1, 1], [1, 2, 3]);
  assert.equal(flat.alpha, 1, 'a constant coordinate must not divide by zero');
});

test('winding and pitch are recovered from a planted angle, and a wrong one is not accepted', () => {
  const n = 120, h = Array.from({ length: n }, (_, i) => 2 * Math.PI * i / n);
  const ang3 = h.map((t) => (3 * t + 0.4) % (2 * Math.PI));
  const w = recoverWinding(ang3, h);
  assert.equal(w.w, 3);
  assert.ok(w.align > 0.99 && w.runnerUp.align < 0.5, 'the winning winding is not clearly ahead');
  const z = Array.from({ length: n }, (_, i) => 5 * i / (n - 1));
  const p = recoverPitch(z.map((v) => (2 * Math.PI * v / 2.5 + 1) % (2 * Math.PI)), z);
  assert.ok(Math.abs(p.p - 2.5) < 0.02, `pitch came back ${p.p}`);
  assert.ok(p.align > 0.99);
});

test('the radius comes out of the learner\'s own geometry, and an unusable slice is skipped, not invented', () => {
  // a stand-in learner whose amplitude follows the sphere exactly: R must come back as R
  const R = TRUTH.R;
  const model = { net: { D }, base: new Float64Array(SLOTS),
    predict: (X, off, sl) => Math.sqrt(Math.max(0, R * R - (sl[0] * sl[0]))) * (X[off] + 0.5 * X[off + 1]) };
  const cal = { alpha: 1, beta: 0, atZero: 0 };
  const fitted = [-1, -0.5, 0, 0.4, 0.9].map((h) => [h]);
  const rec = recoverRadius(model, fitted, cal, probeGrid(7));
  assert.equal(rec.skipped, 1, 'the slice at the equator has no radius to read and must be skipped');
  assert.ok(Math.abs(rec.R - R) < 0.02, `R came back ${rec.R}`);
  assert.ok(rec.sd < 0.02, 'the sphere constraint does not hold across slices');
  const none = recoverRadius(model, [], cal, probeGrid(7));
  assert.equal(none.R, null, 'no slices must give no estimate, not a number');
  // THE DIRECTION OF THE CALIBRATION, pinned. With alpha 1 and beta 0 the forward map and its inverse are the same
  // map, so an identity calibration cannot catch a flipped one. Under a real calibration it can, and must: applying
  // it backwards is exactly the defect that returned a radius of 5.49 against a true 1.3.
  const scaled = { alpha: 0.25, beta: 0.1, atZero: -0.4 };
  const inCoord = (h) => (h - scaled.beta) / scaled.alpha;        // a hidden value, written in the coordinate's own units
  // this stand-in reads its slot in coordinate units and converts with the SAME forward map, exactly as a learner's
  // slot relates to the hidden axis: so a recoverRadius that inverts the map gets the wrong amplitude and the wrong R
  const scaledModel = { net: { D }, base: new Float64Array(SLOTS),
    predict: (X, off, sl) => { const h = scaled.alpha * sl[0] + scaled.beta; return Math.sqrt(Math.max(0, R * R - h * h)) * (X[off] + 0.5 * X[off + 1]); } };
  const rs = recoverRadius(scaledModel, fitted.map(([h]) => [inCoord(h)]), scaled, probeGrid(7));
  assert.ok(Math.abs(rs.R - R) < 0.05, `the calibration is applied the wrong way round: R came back ${rs.R}`);
  assert.ok(rs.jointR !== null && Math.abs(rs.jointR - R) < 0.1, `the joint diagnostic disagrees with the sphere: ${rs.jointR}`);
});

test('each way of adapting is the one it says, and the mean learner predicts the training mean', () => {
  const d = made(14, 24, (x1) => x1 * 2 + 1);
  const m = standIn((X, off) => X[off] * 2 + 1);
  m.trainMean = 7;
  const mean = score(m, d, 'mean', 0);
  // predicting a constant 7 against a target of 2*x1 + 1: the error is arithmetic, not the learner's own output
  const { held } = split(d.S, d.M), rows = held.flat();
  let want = 0;
  for (const i of rows) want += (7 - d.Y[i]) * (7 - d.Y[i]);
  assert.ok(Math.abs(mean.nmse - (want / rows.length) / variance(d.Y, rows)) < 1e-12, 'the mean learner did not predict the training mean');
  assert.equal(mean.gain, 1, 'the mean learner cannot gain from context: it has nothing to fit');
  // 'none' fits nothing; 'scale' and 'offset' do, and on an exactly-fitting learner they change nothing
  assert.ok(Math.abs(score(m, d, 'none', 0).nmse) < 1e-20, 'a learner that fits exactly does not score zero');
  for (const kind of ['scale', 'offset', 'affine']) assert.ok(Math.abs(score(m, d, kind, 0).nmse) < 1e-18, `${kind} made an exact fit worse`);
  // and on a learner that is off by a constant, the offset control recovers it and 'none' does not
  const off = standIn((X, o) => X[o] * 2 + 1 - 3);
  assert.ok(score(off, d, 'offset', 0).nmse < score(off, d, 'none', 0).nmse * 1e-6, 'the offset control did not recover a constant shift');
});

test('a target with no variance at all gives zero rather than infinity', () => {
  const flatY = made(14, 24, () => 5);
  const m = standIn(() => 0);
  const r = score(m, flatY, 'none', 0);
  assert.equal(r.nmse, 0, 'a constant target divided by its own zero variance');
  assert.equal(r.gain, 1, 'a zero error produced an infinite gain');
  assert.equal(r.nmseNoAdapt, 0, 'the no-context reading divided by a zero variance');
  assert.ok(Number.isFinite(r.nmse) && Number.isFinite(r.gain) && Number.isFinite(r.nmseNoAdapt));
  assert.equal(scoreOracle(m, flatY, 1), 0);
});

test('the ORACLE reads ONLY the slots it is given, and reads the right one on a two-factor object', () => {
  // slice s has hidden value s; a learner that simply returns its first slot should score perfectly
  const d = made(14, 24, (x1, x2, s) => s, 1, (s) => s);
  const m = standIn((X, off, sl) => sl[0] + sl[1] * 1000 + sl[2] * 1e6);
  assert.ok(Math.abs(scoreOracle(m, d, 1)) < 1e-20, 'slot 1 or 2 carried a value the oracle was not given');
  // two factors: the second slot must carry the SECOND value, not the next slice's first
  const two = made(14, 24, (x1, x2, s) => s * 10 + 3, 2, (s, k) => (k === 0 ? s * 10 : 3));
  const sum = standIn((X, off, sl) => sl[0] + sl[1]);
  assert.ok(Math.abs(scoreOracle(sum, two, 2)) < 1e-20, 'the two hidden values were not read from their own places');
});

test('the winding search covers its whole range, and the pitch search reaches its own end', () => {
  const n = 160, h = Array.from({ length: n }, (_, i) => 2 * Math.PI * i / n);
  for (const w of [1, 3, 8]) {
    const got = recoverWinding(h.map((t) => (w * t) % (2 * Math.PI)), h);
    assert.equal(got.w, w, `a winding of ${w} came back as ${got.w}: the search does not cover its range`);
  }
  // a pitch at the very top of the range must be reachable
  const z = Array.from({ length: 200 }, (_, i) => 12 * i / 199);
  const top = recoverPitch(z.map((v) => (2 * Math.PI * v / 6) % (2 * Math.PI)), z);
  // the grid step is (6 - 0.5) / 5500 = 0.001, so a correct search lands ON 6. A grid whose spacing or whose count is
  // off by one cannot reach the last value, and stops about two steps short.
  assert.ok(Math.abs(top.p - 6) < 0.0012, `a pitch of 6, the end of the range, came back as ${top.p}: the grid does not reach its own end`);
  // a pitch planted ABOVE the range pushes the search against its ceiling, where an extra point would show
  const over = recoverPitch(z.map((v) => (2 * Math.PI * v / 8) % (2 * Math.PI)), z);
  assert.ok(over.p <= 6 + 1e-12, `the search returned ${over.p}, past the end of its own range`);
  const bottom = recoverPitch(z.map((v) => (2 * Math.PI * v / 0.5) % (2 * Math.PI)), z);
  assert.ok(bottom.p >= 0.5 - 1e-9, 'the search went below the start of its own range');
});

test('binned recovery uses every point it is given, and the smallest usable count is usable', () => {
  // exactly 2 x bins points must be read, not refused
  const h16 = Array.from({ length: 16 }, (_, i) => i);
  assert.ok(binnedR2(h16, h16, 8) > 0.5, 'the smallest usable count was refused');
  assert.equal(binnedR2(Array.from({ length: 15 }, (_, i) => i), Array.from({ length: 15 }, (_, i) => i), 8), 0, 'a count below the floor was read anyway');
  // a tail the bins do not divide evenly must still be counted: here the last 5 points carry all the signal
  const n = 85, hHat = Array.from({ length: n }, (_, i) => i);
  // the tail carries variance OF ITS OWN, so a bin that drops it and a ninth bin that counts it again both move the
  // number. A tail that is internally constant would hide the second of those.
  const hTrue = hHat.map((i) => (i >= 80 ? (i % 2) * 1000 : i * 0.5));
  // the exact value, worked out by hand: 85 points in 8 bins means the last bin holds 15, five of which carry the
  // signal. Total variance is 85 * (1000^2 * 5/85 * 80/85); the within-bin part is the last bin's alone. A reading
  // that drops the tail, or counts it twice in an extra ninth bin, cannot land on this number.
  assert.ok(Math.abs(binnedR2(hHat, hTrue, 8) - 0.133414471100942) < 1e-12,
    `85 points in 8 bins read as ${binnedR2(hHat, hTrue, 8)}: the tail past the last whole bin was dropped, or counted twice in a ninth bin`);
});

test('a correlation against a constant is zero, not a division by zero', () => {
  const th = Array.from({ length: 40 }, (_, i) => 2 * Math.PI * i / 40);
  assert.equal(circularLinear(th.map(() => 3), th), 0, 'a constant coordinate gave a correlation');
  assert.ok(Number.isFinite(circularLinear(th.map(() => 3), th)));
  assert.ok(Math.abs(circularLinear([1, 2, 3], [0, 1, 2]) - 1) < 1e-9, 'three points, the fewest a correlation can use, were refused');
  assert.equal(circularLinear([1, 2], [0, 1]), 0, 'two points cannot carry a correlation');
});

test('a radius outside its own bounds is skipped, not reported', () => {
  const cal = { alpha: 1, beta: 0, atZero: 0 };
  const grid = probeGrid(7);
  // an amplitude that never falls: every rho is 1, so no slice has a radius to read
  const flat = standIn((X, off) => X[off] + 0.5 * X[off + 1]);
  const none = recoverRadius(flat, [[0.3], [0.6]], cal, grid);
  assert.equal(none.used, 0, 'a slice with no amplitude change produced a radius');
  assert.equal(none.R, null);
  assert.equal(none.skipped, 2);
  // an amplitude read at a zero reference: rho cannot be formed at all
  const zero = standIn((X, off, sl) => (sl[0] === 0 ? 0 : 1));
  const z = recoverRadius(zero, [[0.5]], cal, grid);
  assert.ok(z.R === null || Number.isFinite(z.R), 'a zero reference produced something that is not a number');
  // and a sphere whose radius is far outside the accepted band is skipped rather than reported
  const huge = standIn((X, off, sl) => Math.sqrt(Math.max(0, 900 - sl[0] * sl[0])) * (X[off] + 0.5 * X[off + 1]));
  const h = recoverRadius(huge, [[1], [2], [3]], cal, grid);
  assert.equal(h.used, 0, 'a radius of 30 was accepted inside a band that stops at 20');
  assert.equal(h.skipped, 3);
});

test('scoring an unseen slice uses only its six context points, and the no-context reading is the same learner', () => {
  const tr = build('SPHERE', 12, 0x5EEDC0DE), te = build('SPHERE', 8, 0x7E57C0DE);
  const m = train(tr, { q: 1, seed: 21, steps: 1500 });
  const a = score(m, te, 'slot', 1), b = score(m, te, 'slot', 1);
  assert.equal(a.nmse, b.nmse, 'scoring is not deterministic');
  assert.equal(a.rows, te.S * 18);
  const none = score(m, te, 'none', 0);
  assert.ok(Math.abs(none.nmse - a.nmseNoAdapt) < 1e-12, 'the no-context reading is not the same learner without context');
  assert.equal(none.gain, 1, 'a learner with nothing to fit must show no gain at all');
});
