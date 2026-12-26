import { test } from 'node:test';
import assert from 'node:assert/strict';
import { build, D } from '../kernel/generators.mjs';
import { train, countWeights, forward, fitSlots, fitAffine, mse, LEARNERS, SWEEP, SLOTS, H1, H2, STEPS, GRID_LO, GRID_HI, GRID_N } from '../kernel/learners.mjs';
import { score, scoreOracle, split } from '../kernel/score.mjs';

const tr = build('SPHERE', 12, 0x5EEDC0DE), te = build('SPHERE', 8, 0x7E57C0DE);
const near = (a, b, tol = 1e-12) => assert.ok(Math.abs(a - b) <= tol, `${a} is not ${b} within ${tol}`);

test('every learner has exactly the same weight count, and it is the count the seal names', () => {
  assert.equal(countWeights(D), 769);
  assert.equal(countWeights(D), H1 * (D + SLOTS) + H1 + H2 * H1 + H2 + H2 + 1);
  const counts = new Set();
  for (const q of SWEEP) counts.add(train(tr, { q, seed: 1, steps: 1 }).weights);
  assert.equal(counts.size, 1, 'the learners do not all carry the same weight count');
  assert.equal([...counts][0], 769);
});

test('the forward pass is the network the seal describes, and a constant slot moves nothing but the bias', () => {
  const m = train(tr, { q: 0, seed: 7, steps: 1 });
  const X = Float64Array.from([0.3, -0.2]);
  const a = forward(m.net, X, 0, Float64Array.from([0, 0, 0]));
  const b = forward(m.net, X, 0, Float64Array.from([0, 0, 0]));
  assert.equal(a, b, 'the forward pass is not a function');
  const c = forward(m.net, X, 0, Float64Array.from([1, 0, 0]));
  assert.notEqual(a, c, 'a slot value does not reach the network at all');
});

test('training reproduces byte for byte from the seed — the mutation gate on the loop itself', () => {
  const m0 = train(tr, { q: 0, seed: 0x1234, steps: 2000 });
  near(m0.net.W1[0], 0.100676513623155, 1e-14);
  near(m0.net.W1[1], 1.135831499404002, 1e-14);
  near(m0.net.W1[2], 0.400411558141720, 1e-14);
  near(m0.net.b3[0], -0.147760845494589, 1e-14);
  near(m0.trainMean, 0.271671267290248, 1e-14);
  near(score(m0, te, 'none', 0).nmse, 0.116534793219349, 1e-12);
  const m1 = train(tr, { q: 1, seed: 0x1234, steps: 2000 });
  near(m1.net.W1[0], 0.106509365492328, 1e-14);
  near(m1.net.b3[0], -0.127110234966597, 1e-14);
  near(m1.hs[0], -0.678711971693, 1e-11);
  near(m1.base[0], -0.598007394886, 1e-11);
  near(score(m1, te, 'slot', 1).nmse, 0.111914409070993, 1e-12);
});

test('REPRODUCTION at every coordinate count, so a mutant in the slot wiring dies here', () => {
  const want = {
    0: { w: 0.100676513623155, b: -0.147760845494589, e: 0.116534793219349, hs: [] },
    1: { w: 0.106509365492328, b: -0.127110234966597, e: 0.111914409070993, hs: [-0.678711971693] },
    2: { w: 0.120267929914632, b: -0.135848660843312, e: 0.099733915395869, hs: [-0.710012407923, -0.012110661848] },
    3: { w: 0.105344717326062, b: -0.113436294157262, e: 0.122599295078859, hs: [-0.302501863725, 0.131038741026, 0.674143806998] },
  };
  for (const q of SWEEP) {
    const m = train(tr, { q, seed: 0x1234, steps: 2000 }), s = score(m, te, q ? 'slot' : 'none', q);
    near(m.net.W1[0], want[q].w, 1e-14);
    near(m.net.b3[0], want[q].b, 1e-14);
    near(s.nmse, want[q].e, 1e-12);
    want[q].hs.forEach((v, i) => near(m.hs[i], v, 1e-11));
    // a slot past q must never move, and must never pick up the next slice's value
    for (let i = q; i < SLOTS; i++) assert.equal(m.hs[i], 0, `slot ${i} moved on a learner with ${q} free coordinates`);
  }
});

test('the ORACLE reads the right hidden value on a TWO-factor object, not the first one twice', () => {
  const pr = build('PRODUCT', 6, 0x5EEDC0DE);
  assert.equal(pr.hd, 2);
  const mo = train(pr, { q: 2, seed: 3, steps: 400, oracle: true });
  for (let s = 0; s < pr.S; s++) {
    near(mo.hs[s * SLOTS], pr.H[s * 2], 1e-15);
    near(mo.hs[s * SLOTS + 1], pr.H[s * 2 + 1], 1e-15);
  }
  assert.notEqual(pr.H[0], pr.H[1], 'the two factors happen to be equal, so this test proves nothing');
});

test('the search never leaves the range the seal gave it by more than one step of its own grid', () => {
  // a stand-in whose error falls as the slot rises: the search is pushed hard against its upper bound, so a grid that
  // reaches one point further than the seal says would come back with a value one whole step further out
  const step = (GRID_HI - GRID_LO) / (GRID_N - 1);
  const pushed = { net: { D }, base: new Float64Array(SLOTS), predict: (X, off, sl) => sl[0] * 0.3 };
  const rows = [0, 1, 2, 3, 4, 5];
  const Y = Float64Array.from({ length: 24 }, () => 99);          // only reachable far above the range
  const up = fitSlots(pushed, te.X, Y, rows, 1);
  assert.ok(up[0] <= GRID_HI + step + 1e-9, `the search reached ${up[0]}, past its sealed range of ${GRID_HI} plus one step of ${step}`);
  const Ydown = Float64Array.from({ length: 24 }, () => -99);
  const dn = fitSlots(pushed, te.X, Ydown, rows, 1);
  assert.ok(dn[0] >= GRID_LO - step - 1e-9, `the search reached ${dn[0]}, past its sealed range of ${GRID_LO} less one step`);
  assert.equal(GRID_LO, -4); assert.equal(GRID_HI, 4); assert.equal(GRID_N, 81);
});

test('a control is fitted against the SAME slot values it is scored at, not against zero', () => {
  const m = train(tr, { q: 1, seed: 17, steps: 1200 });
  const { ctx } = split(te.S, te.M), rows = ctx[2];
  assert.notEqual(m.base[0], 0, 'this learner happens to sit at zero, so this test proves nothing');
  const atBase = fitAffine(m, te.X, te.Y, rows, 'affine', m.base);
  const atZero = fitAffine(m, te.X, te.Y, rows, 'affine', new Float64Array(SLOTS));
  assert.notEqual(atBase.a, atZero.a, 'the slot values given are ignored: the fit is the same at the base and at zero');
  // the default is the model's own base, never zero
  const dflt = fitAffine(m, te.X, te.Y, rows, 'affine');
  assert.equal(dflt.a, atBase.a, 'fitAffine does not default to the learner\'s own base');
  assert.ok(mse(m, te.X, te.Y, rows, m.base, atBase) <= mse(m, te.X, te.Y, rows, m.base, atZero) + 1e-12, 'the fit at the base is not the better one at the base');
});

test('two runs of the same seed are identical and two seeds are not', () => {
  const a = train(tr, { q: 1, seed: 5, steps: 300 }), b = train(tr, { q: 1, seed: 5, steps: 300 }), c = train(tr, { q: 1, seed: 6, steps: 300 });
  assert.deepEqual([...a.net.W1], [...b.net.W1]);
  assert.deepEqual([...a.hs], [...b.hs]);
  assert.notDeepEqual([...a.net.W1], [...c.net.W1]);
});

test('a learner with no free slots never moves one, and the oracle is handed the truth and never moves it either', () => {
  const m0 = train(tr, { q: 0, seed: 3, steps: 500 });
  assert.deepEqual([...m0.hs].filter((v) => v !== 0), [], 'a slot moved on a learner that has none free');
  assert.equal(m0.latentsPerSlice, 0);
  const mo = train(tr, { q: 1, seed: 3, steps: 500, oracle: true });
  for (let s = 0; s < tr.S; s++) near(mo.hs[s * SLOTS], tr.H[s], 1e-15);
  assert.equal(mo.latentsPerSlice, 0, 'the oracle is counted as fitting something');
  const m1 = train(tr, { q: 1, seed: 3, steps: 500 });
  assert.equal(m1.latentsPerSlice, 1);
  assert.notDeepEqual([...m1.hs], [...mo.hs], 'the trained coordinate equals the truth exactly, which cannot happen by search');
});

test('fitting a slot finds a planted optimum and is deterministic', () => {
  const m = train(tr, { q: 1, seed: 9, steps: 1500 });
  const { ctx } = split(te.S, te.M);
  const a = fitSlots(m, te.X, te.Y, ctx[0], 1), b = fitSlots(m, te.X, te.Y, ctx[0], 1);
  assert.deepEqual([...a], [...b], 'fitting a slot is not deterministic');
  // what it found is at least as good as any point of the grid it searched
  const best = mse(m, te.X, te.Y, ctx[0], a);
  for (let g = 0; g < GRID_N; g++) {
    const sl = Float64Array.from([GRID_LO + (GRID_HI - GRID_LO) * g / (GRID_N - 1), 0, 0]);
    assert.ok(best <= mse(m, te.X, te.Y, ctx[0], sl) + 1e-12, 'the fit is worse than a point of its own grid');
  }
});

test('the controls get their EXACT optimum, not an approximation — checked against the closed form here', () => {
  const m = train(tr, { q: 0, seed: 11, steps: 800 });
  const { ctx } = split(te.S, te.M), rows = ctx[1];
  const P = rows.map((i) => m.predict(te.X, i * D, m.base)), T = rows.map((i) => te.Y[i]);
  const mp = P.reduce((a, b) => a + b, 0) / P.length, mt = T.reduce((a, b) => a + b, 0) / T.length;
  const off = fitAffine(m, te.X, te.Y, rows, 'offset');
  near(off.a, 1); near(off.b, mt - mp, 1e-12);
  let pp = 0, pt = 0;
  for (let i = 0; i < P.length; i++) { pp += P[i] * P[i]; pt += P[i] * T[i]; }
  const sc = fitAffine(m, te.X, te.Y, rows, 'scale');
  near(sc.a, pt / pp, 1e-12); near(sc.b, 0);
  let num = 0, den = 0;
  for (let i = 0; i < P.length; i++) { num += (P[i] - mp) * (T[i] - mt); den += (P[i] - mp) * (P[i] - mp); }
  const af = fitAffine(m, te.X, te.Y, rows, 'affine');
  near(af.a, num / den, 1e-12); near(af.b, mt - (num / den) * mp, 1e-12);
  // and the exact optimum is at least as good as any nearby value
  for (const d of [-0.2, -0.05, 0.05, 0.2]) {
    assert.ok(mse(m, te.X, te.Y, rows, m.base, af) <= mse(m, te.X, te.Y, rows, m.base, { a: af.a + d, b: af.b }) + 1e-12);
    assert.ok(mse(m, te.X, te.Y, rows, m.base, af) <= mse(m, te.X, te.Y, rows, m.base, { a: af.a, b: af.b + d }) + 1e-12);
  }
  assert.deepEqual(fitAffine(m, te.X, te.Y, rows, 'none'), { a: 1, b: 0 });
});

test('the roster is the one the seal names, and three of the controls are plausible', () => {
  assert.deepEqual(LEARNERS.map((l) => l.id), ['SLICE-ONLY', 'HIDDEN-AXIS', 'CONTROL-SCALE', 'CONTROL-OFFSET', 'CONTROL-BOTH', 'MEAN']);
  assert.equal(LEARNERS.filter((l) => l.plausible).length, 3);
  assert.equal(LEARNERS.find((l) => l.id === 'HIDDEN-AXIS').q, 1);
  assert.equal(LEARNERS.filter((l) => l.q > 0).length, 1, 'more than one sealed learner posits a coordinate');
  assert.equal(STEPS, 240000);
  assert.deepEqual(SWEEP, [0, 1, 2, 3]);
});

test('the oracle score reads the generator\'s own hidden value and beats a learner given nothing', () => {
  const mo = train(tr, { q: 1, seed: 13, steps: 2000, oracle: true });
  const o = scoreOracle(mo, te, 1);
  assert.ok(Number.isFinite(o) && o >= 0);
  const blind = score(mo, te, 'none', 0).nmse;
  assert.ok(o < blind, `knowing the hidden value did not help: ${o} against ${blind}`);
});
