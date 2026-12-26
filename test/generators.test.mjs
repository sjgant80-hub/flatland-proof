import { test } from 'node:test';
import assert from 'node:assert/strict';
import { build, GENERATORS, TRUTH, probeGrid, variance, shuffleSlices, phi, psi, phiP, psiP, D, MPTS,
         XLO, XHI, OBS_NOISE, FLAT_NOISE } from '../kernel/generators.mjs';
import { prng, gauss } from '../kernel/rng.mjs';

/**
 * EVERY GENERATOR, WRITTEN AGAIN HERE, apart from the kernel. Same seed, same draw order, each object's own formula
 * written out separately rather than dispatched. If the kernel takes the wrong branch for any object - which is what a
 * mutant that flips one of its `===` comparisons does - this disagrees with it, point for point.
 */
function independently(id, S, seed, M = MPTS) {
  const r = prng(seed), X = [], Y = [], H = [];
  for (let s = 0; s < S; s++) {
    let h1 = 0, h2 = 0;
    if (id === 'SPHERE') h1 = (2 * r() - 1) * 0.95 * TRUTH.R;
    if (id === 'TORUS') h1 = r() * 2 * Math.PI;
    if (id === 'HELIX') h1 = r() * 5;
    if (id === 'PRODUCT') { h1 = r() * 2 * Math.PI; h2 = r() * 2 * Math.PI; }
    if (id === 'OFFSET') h1 = gauss(r) * 0.6;
    H.push([h1, h2]);
    for (let m = 0; m < M; m++) {
      const x1 = XLO + (XHI - XLO) * r(), x2 = XLO + (XHI - XLO) * r();
      X.push([x1, x2]);
      let y = 0;
      if (id === 'SPHERE') y = Math.sqrt(TRUTH.R * TRUTH.R - h1 * h1) * phi(x1, x2);
      if (id === 'TORUS') y = phiP(x1 + TRUTH.w * h1) + 0.6 * psiP(x2 - TRUTH.w * h1);
      if (id === 'HELIX') y = phi(x1, x2) * Math.cos(2 * Math.PI * h1 / TRUTH.p) + psi(x1, x2) * Math.sin(2 * Math.PI * h1 / TRUTH.p);
      if (id === 'PRODUCT') y = Math.cos(h1) * phi(x1, x2) + Math.sin(h2) * psi(x1, x2);
      if (id === 'OFFSET') y = phi(x1, x2) + h1;
      if (id === 'FLAT') y = phi(x1, x2) + gauss(r) * FLAT_NOISE;
      Y.push(id === 'FLAT' ? y : y + gauss(r) * OBS_NOISE);
    }
  }
  return { X, Y, H };
}

test('every generator is byte-identical from the same seed, and different from another', () => {
  for (const g of GENERATORS) {
    const a = build(g.id, 9, 0x5EEDC0DE), b = build(g.id, 9, 0x5EEDC0DE), c = build(g.id, 9, 0x5EEDC0DF);
    assert.deepEqual([...a.X], [...b.X], `${g.id} X is not reproducible`);
    assert.deepEqual([...a.Y], [...b.Y], `${g.id} Y is not reproducible`);
    assert.notDeepEqual([...a.Y], [...c.Y], `${g.id} ignores its seed`);
  }
});

test('every object matches a formula written apart from the kernel, point for point', () => {
  for (const g of GENERATORS) {
    if (g.id === 'SHUFFLED') continue;                 // built from SPHERE, checked in its own test
    const got = build(g.id, 7, 0x5EEDC0DE), want = independently(g.id, 7, 0x5EEDC0DE);
    for (let i = 0; i < got.Y.length; i++) {
      assert.ok(Math.abs(got.Y[i] - want.Y[i]) < 1e-12, `${g.id} row ${i}: ${got.Y[i]} against ${want.Y[i]} - the wrong formula was used`);
      assert.ok(Math.abs(got.X[i * D] - want.X[i][0]) < 1e-12 && Math.abs(got.X[i * D + 1] - want.X[i][1]) < 1e-12, `${g.id} row ${i}: the observable point differs`);
    }
    for (let s = 0; s < got.S; s++) {
      if (g.hidden >= 1) assert.ok(Math.abs(got.H[s * Math.max(1, g.hidden)] - want.H[s][0]) < 1e-12, `${g.id} slice ${s}: the hidden value differs`);
      if (g.hidden >= 2) assert.ok(Math.abs(got.H[s * g.hidden + 1] - want.H[s][1]) < 1e-12, `${g.id} slice ${s}: the SECOND hidden value is not in its own place`);
    }
  }
});

test('a two-factor object keeps both hidden values, each in its own place', () => {
  const d = build('PRODUCT', 6, 0x5EEDC0DE);
  assert.equal(d.hd, 2);
  assert.equal(d.H.length, 6 * 2);
  // every slot is filled: a mutant that writes the second value over a neighbour leaves a zero behind
  for (let i = 0; i < d.H.length; i++) assert.notEqual(d.H[i], 0, `H[${i}] was never written`);
  for (let s = 0; s < 6; s++) {
    assert.ok(d.H[s * 2] >= 0 && d.H[s * 2] <= 2 * Math.PI, 'the first hidden angle left its range');
    assert.ok(d.H[s * 2 + 1] >= 0 && d.H[s * 2 + 1] <= 2 * Math.PI, 'the second hidden angle left its range');
    assert.notEqual(d.H[s * 2], d.H[s * 2 + 1], 'both factors got the same value');
  }
  // and a one-factor object writes only one
  const one = build('SPHERE', 6, 0x5EEDC0DE);
  assert.equal(one.H.length, 6);
});

test('the probe grid is the exact lattice, corner to corner', () => {
  const g = probeGrid(3);
  assert.equal(g.n, 9);
  const want = [[-1.5, -1.5], [-1.5, 0], [-1.5, 1.5], [0, -1.5], [0, 0], [0, 1.5], [1.5, -1.5], [1.5, 0], [1.5, 1.5]];
  for (let i = 0; i < 9; i++) {
    assert.ok(Math.abs(g.X[i * D] - want[i][0]) < 1e-12, `probe point ${i} x1 is ${g.X[i * D]}, not ${want[i][0]}`);
    assert.ok(Math.abs(g.X[i * D + 1] - want[i][1]) < 1e-12, `probe point ${i} x2 is ${g.X[i * D + 1]}, not ${want[i][1]}`);
  }
  const one = probeGrid(1);
  assert.equal(one.n, 1);
  assert.ok(Math.abs(one.X[0] - 0) < 1e-12 && Math.abs(one.X[1] - 0) < 1e-12, 'a one-point grid must sit in the middle of the window');
});

test('shuffling works on a file of any width, not only on two columns', () => {
  const wide = { id: 'W', D: 5, S: 8, M: 6, hd: 0, X: new Float64Array(8 * 6 * 5), Y: new Float64Array(8 * 6), H: new Float64Array(8) };
  for (let i = 0; i < 8 * 6; i++) { for (let k = 0; k < 5; k++) wide.X[i * 5 + k] = i * 10 + k; wide.Y[i] = i; }
  const sh = shuffleSlices(wide, 11);
  assert.equal(sh.D, 5);
  assert.equal(sh.X.length, 8 * 6 * 5);
  // every row must arrive whole: all five of its columns together, never mixed with another row's
  for (let i = 0; i < 8 * 6; i++) {
    const src = Math.round(sh.X[i * 5] / 10);
    for (let k = 0; k < 5; k++) assert.equal(sh.X[i * 5 + k], src * 10 + k, `row ${i} column ${k} came from another row`);
    assert.equal(sh.Y[i], src, `row ${i}'s value does not belong to its own inputs`);
  }
  assert.equal(new Set([...sh.Y]).size, 8 * 6, 'a row was duplicated or dropped');
});

test('the hidden value is never anywhere a learner can see it', () => {
  const d = build('SPHERE', 40, 0x5EEDC0DE);
  const hs = new Set([...d.H].map((v) => v.toFixed(10)));
  for (let i = 0; i < d.X.length; i++) assert.ok(!hs.has(d.X[i].toFixed(10)), 'a hidden value appears among the observable inputs');
  assert.equal(d.X.length, d.S * d.M * D);
  assert.equal(d.Y.length, d.S * d.M);
});

test('a slice shares one hidden value across all its points, and the sphere obeys its own constraint', () => {
  const d = build('SPHERE', 30, 0x5EEDC0DE);
  for (let s = 0; s < d.S; s++) {
    const h = d.H[s], r = Math.sqrt(TRUTH.R * TRUTH.R - h * h);
    assert.ok(Math.abs(r * r + h * h - TRUTH.R * TRUTH.R) < 1e-12, 'r^2 + h^2 is not R^2');
    for (let m = 0; m < d.M; m++) {
      const o = (s * d.M + m) * D, want = r * phi(d.X[o], d.X[o + 1]);
      assert.ok(Math.abs(d.Y[s * d.M + m] - want) < 0.6, 'a point does not sit on its own slice');
    }
  }
});

test('FLAT has no hidden coordinate and SHUFFLED keeps the marginals while destroying the structure', () => {
  const flat = build('FLAT', 40, 0x5EEDC0DE);
  assert.equal(flat.hd, 0);
  assert.deepEqual([...flat.H].filter((v) => v !== 0), [], 'FLAT carries a hidden value');
  const sphere = build('SPHERE', 40, 0x5EEDC0DE), sh = build('SHUFFLED', 40, 0x5EEDC0DE);
  assert.equal(sh.hd, 0);
  const sum = (a) => [...a].reduce((x, y) => x + y, 0);
  assert.ok(Math.abs(sum(sh.Y) - sum(sphere.Y)) < 1e-9, 'SHUFFLED changed the values, not only their slices');
  assert.notDeepEqual([...sh.Y], [...sphere.Y], 'SHUFFLED did not move anything');
  // THE STRUCTURE, stated exactly: in a real slice every point shares ONE amplitude, so fitting y = a*phi(x) within a
  // slice leaves only observation noise. Scrambling the slices mixes amplitudes and that fit falls apart. (Within-slice
  // VARIANCE does not test this: the sphere's slices differ in amplitude, and shuffling only swaps which amplitude a
  // point carries, so the pooled variance is the same either way. The residual of the shared-amplitude fit is the test.)
  const residual = (d) => {
    let t = 0;
    for (let s = 0; s < d.S; s++) {
      let pp = 0, pt = 0, tt = 0;
      for (let m = 0; m < d.M; m++) {
        const o = (s * d.M + m) * D, f = phi(d.X[o], d.X[o + 1]), y = d.Y[s * d.M + m];
        pp += f * f; pt += f * y; tt += y * y;
      }
      t += Math.max(0, tt - (pp > 0 ? (pt * pt) / pp : 0)) / d.M;
    }
    return t / d.S;
  };
  assert.ok(residual(sh) > residual(sphere) * 10, `scrambling did not break the shared-amplitude fit: ${residual(sphere).toFixed(5)} -> ${residual(sh).toFixed(5)}`);
  assert.ok(residual(sphere) < 0.02, 'a real slice does not share one amplitude');
});

test('the shapes and the probe grid are what the seal says', () => {
  assert.ok(Math.abs(phi(0, 0) - (Math.sin(0.4) + 0.7 * Math.cos(-0.9))) < 1e-12);
  assert.ok(Math.abs(psi(0, 0) - (Math.cos(-0.3) - 0.6 * Math.sin(1.1))) < 1e-12);
  assert.ok(Math.abs(phiP(0) - 0.5 * Math.sin(0.7)) < 1e-12);
  assert.ok(Math.abs(psiP(0) - (1 - 0.4 * Math.cos(-0.2))) < 1e-12);
  const g = probeGrid(7);
  assert.equal(g.n, 49);
  assert.ok(Math.abs(g.X[0] - -1.5) < 1e-12 && Math.abs(g.X[(48) * D] - 1.5) < 1e-12, 'the probe grid does not span the window');
  assert.equal(MPTS, 24);
});

test('variance is the plain variance, and empty rows give zero rather than a crash', () => {
  assert.equal(variance(Float64Array.from([1, 2, 3]), []), 0);
  assert.ok(Math.abs(variance(Float64Array.from([1, 3]), [0, 1]) - 1) < 1e-12);
});

test('an unknown generator is refused, not guessed at', () => {
  assert.throws(() => build('NOT-A-GENERATOR', 4, 1));
});
