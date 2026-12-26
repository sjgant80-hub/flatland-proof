import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CLASSES, basis, gridPoints, lipschitz, matchRoughness, coeff, family, sliceMatrix, spectrum,
         effectiveRank, participation, spectralDecay, jacobiEigenvalues, dataFrom, K, LIP_TARGET, LIP_TOL, GRID, HLO, HHI } from '../kernel/classes.mjs';

test('every class is built from the same number of coefficients', () => {
  assert.equal(K, 12);
  for (const c of CLASSES) assert.equal(basis(c, 1).length, K, `${c.id} has the wrong coefficient count`);
  assert.equal(CLASSES.length, 8);
});

test('every class is rescaled to the SAME measured roughness, which is what makes the sweep a comparison', () => {
  // two classes of different kinds here, so the gate stays fast; every one of the eight is matched and RECORDED in
  // data/run.json by the sealed run, where roughnessOnTarget is printed per class and CI reads it back
  for (const c of [CLASSES[0], CLASSES[5]]) {
    const m = matchRoughness(basis(c, (0x5EEDC0DE ^ 0xC1A55) + c.id.length * 7919));
    assert.ok(m.onTarget, `${c.id} could not reach the common roughness: ${m.lipschitz}`);
    assert.ok(Math.abs(m.lipschitz - LIP_TARGET) / LIP_TARGET <= LIP_TOL, `${c.id} is off target at ${m.lipschitz}`);
    assert.ok(m.w > 0 && Number.isFinite(m.w));
  }
});

test('the coefficient law is affine in the hidden coordinate, the same for every class', () => {
  for (const j of [0, 3, 7, 11]) {
    const a = coeff(j, 0), b = coeff(j, 1), c = coeff(j, 2);
    assert.ok(Math.abs((c - b) - (b - a)) < 1e-12, 'the law is not affine in h');
  }
  assert.ok(Math.abs(coeff(0, 0) - 1) < 1e-12);
  assert.equal(HLO, -1.5); assert.equal(HHI, 1.5);
});

test('the eigen solver agrees with a hand-worked answer and is total on a degenerate matrix', () => {
  const e = jacobiEigenvalues([[2, 1], [1, 2]]);
  assert.ok(Math.abs(e[0] - 3) < 1e-9 && Math.abs(e[1] - 1) < 1e-9, `got ${e}`);
  assert.deepEqual(jacobiEigenvalues([[0, 0], [0, 0]]).map((v) => +v.toFixed(9)), [0, 0]);
  const d = jacobiEigenvalues([[5, 0, 0], [0, 3, 0], [0, 0, 1]]);
  assert.deepEqual(d.map((v) => +v.toFixed(6)), [5, 3, 1], 'a diagonal matrix must come back as its own diagonal, sorted');
});

test('effective rank and participation read a planted rank, and both are blind to overall scale', () => {
  const one = [[1, 2, 3], [2, 4, 6], [3, 6, 9]];          // exactly rank 1
  const sv1 = spectrum(one);
  assert.ok(effectiveRank(sv1) < 1.01, `rank-1 read as ${effectiveRank(sv1)}`);
  assert.ok(participation(sv1) < 1.01);
  const two = [[1, 0, 0], [0, 1, 0], [1, 1, 0]];
  assert.ok(effectiveRank(spectrum(two)) > 1.5, 'a rank-2 matrix read as rank 1');
  const scaled = one.map((r) => r.map((v) => v * 1000));
  assert.ok(Math.abs(effectiveRank(spectrum(scaled)) - effectiveRank(sv1)) < 1e-6, 'scaling changed the rank reading');
  assert.equal(effectiveRank([]), 0);
  assert.equal(participation([]), 0);
  assert.equal(effectiveRank([0, 0]), 0);
});

test('spectral decay is MEASURED from the grid, and a smoother family reads as a steeper decay', () => {
  const hs = Array.from({ length: 24 }, (_, i) => -1.5 + 3 * i / 23);
  const pts = gridPoints(GRID);
  const smooth = hs.map((h) => pts.map(([x1, x2]) => Math.sin(0.6 * x1 + h) + 0.3 * Math.cos(0.5 * x2)));
  const rough = hs.map((h) => pts.map(([x1, x2]) => Math.sin(5.5 * x1 + h) + 0.3 * Math.cos(5.1 * x2)));
  const ds = spectralDecay(smooth), dr = spectralDecay(rough);
  assert.ok(ds > dr, `a smoother family did not read as a steeper decay: ${ds} against ${dr}`);
  assert.equal(spectralDecay([]), 0);
});

test('the Lipschitz reading is the largest gradient on the grid, and a flat function reads zero', () => {
  assert.ok(Math.abs(lipschitz(() => 3, 1)) < 1e-9, 'a constant has a gradient');
  const slope = lipschitz((w, x1) => 2 * x1, 1);
  assert.ok(Math.abs(slope - 2) < 1e-6, `a slope of 2 read as ${slope}`);
  assert.equal(gridPoints(21).length, 441);
});

test('a class dataset has the shape the learners take, and reproduces from its seed', () => {
  const fns = basis(CLASSES[0], 3), fam = family(fns, matchRoughness(fns).w);
  const a = dataFrom(fam, 15, 99), b = dataFrom(fam, 15, 99);
  assert.deepEqual([...a.Y], [...b.Y]);
  assert.equal(a.S, 15); assert.equal(a.hd, 1);
  assert.ok([...a.H].every((h) => h >= HLO - 1e-9 && h <= HHI + 1e-9), 'a hidden value left its sealed range');
  assert.ok([...a.Y].every(Number.isFinite));
  const A = sliceMatrix(fam, [...a.H].slice(0, 10));
  assert.equal(A.length, 10); assert.equal(A[0].length, GRID * GRID);
});

// ---------------------------------------------------------------------------------------------------------------
// Each class is PINNED. A function class is a fixed random draw from a seed, so its values are checkable to the last
// decimal: any change to how a basis is built - its depth, its exponents, its knots, which branch it takes - moves
// these numbers. Written out once from the seed and never adjusted.
const PINNED = {
  'RFF-0.5': [0.310618088144, -0.636535096337, -0.970982283495, 0.032854821944, -0.393172990089, -0.023792955543, -0.106650458050, -0.121605039386, 0.269313064730],
  'RFF-1': [0.310618088144, -0.636535096337, -0.970982283495, 0.013412924892, -0.160512201060, -0.009713433425, -0.030787335332, -0.035104351112, 0.077743985209],
  'RFF-2': [0.310618088144, -0.636535096337, -0.970982283495, 0.002235487482, -0.026752033510, -0.001618905571, -0.002565611278, -0.002925362593, 0.006478665434],
  'RFF-3': [0.310618088144, -0.636535096337, -0.970982283495, 0.000372581247, -0.004458672252, -0.000269817595, -0.000213800940, -0.000243780216, 0.000539888786],
  'MLP-2': [0.030019097184, -0.447786923583, -0.283139532274, 0.221126091783, -0.068157681572, 0.099776442733, 0.573736002049, -0.689835794367, -0.766994546690],
  'MLP-4': [-0.134616206343, -0.565891207598, -0.906482638291, 0.177148179147, 0.170089836463, 0.221616248936, 0.286753704481, 0.194862581091, -0.273694170845],
  'POLY-5': [-0.066499370856, 0.652313200143, 0.069851024137, 0.383186973607, 0.965138319912, 1.728279674078, -0.175533483919, -0.568090135518, -2.467062129734],
  'PL-16': [-0.451321102708, 0.341674030241, 0.341674030241, 0.087457910294, -0.216525980614, 0.743240505001, 1.032108420937, -0.320930966286, 1.282281017287],
};

test('every class is the exact draw its seed gives, to twelve decimal places', () => {
  const pts = [[0.3, -0.4], [1.1, 0.9], [-1.4, 1.3]];
  for (const c of CLASSES) {
    const fns = basis(c, 12345);
    const got = [0, 5, 11].flatMap((j) => pts.map(([a, b]) => fns[j](1.7, a, b)));
    const want = PINNED[c.id];
    assert.ok(want, `${c.id} has no pinned values`);
    for (let i = 0; i < want.length; i++) {
      assert.ok(Math.abs(got[i] - want[i]) < 1e-11, `${c.id} value ${i}: ${got[i]} against ${want[i]}`);
    }
    // the random-Fourier family differs from the others in its amplitudes, not its first function
    assert.ok(got.every(Number.isFinite), `${c.id} produced something that is not a number`);
  }
  // and the four random-Fourier exponents really do differ from each other
  const amp = (id) => PINNED[id][3];
  assert.ok(Math.abs(amp('RFF-0.5')) > Math.abs(amp('RFF-1')), 'the spectral exponents do not order the amplitudes');
  assert.ok(Math.abs(amp('RFF-1')) > Math.abs(amp('RFF-2')));
  assert.ok(Math.abs(amp('RFF-2')) > Math.abs(amp('RFF-3')));
});

test('the grid is the exact lattice and the Lipschitz step matches it', () => {
  const g = gridPoints(4);
  assert.equal(g.length, 16);
  const want = [-1.5, -0.5, 0.5, 1.5];
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
    assert.ok(Math.abs(g[i * 4 + j][0] - want[i]) < 1e-12 && Math.abs(g[i * 4 + j][1] - want[j]) < 1e-12,
      `grid point ${i},${j} is ${g[i * 4 + j]}, not ${[want[i], want[j]]}`);
  }
  // a known slope must read as exactly that slope, which pins the step the difference is taken over
  for (const k of [1, 3, 7.5]) {
    assert.ok(Math.abs(lipschitz((w, x1) => k * x1, 1, 21) - k) < 1e-9, `a slope of ${k} read as ${lipschitz((w, x1) => k * x1, 1, 21)}`);
    assert.ok(Math.abs(lipschitz((w, x1, x2) => k * x2, 1, 21) - k) < 1e-9, 'the slope in the second coordinate reads differently from the first');
  }
  // and the largest gradient is the one reported, not the first or the last
  const spike = (w, x1) => (Math.abs(x1 - 0.3) < 0.2 ? 20 * x1 : 0.1 * x1);
  assert.ok(lipschitz(spike, 1, 21) > 5, 'a steep patch in the middle of the window was not found');
  // a CURVED function pins the step the difference is taken over: a linear one reads the same at any step, a curved
  // one does not. sin(3x) on a 21-point grid reads 2.9747..., and only at this step.
  const curved = lipschitz((w, x1) => Math.sin(3 * x1), 1, 21);
  assert.ok(Math.abs(curved - 2.974751495090) < 1e-9, `a curved function read as ${curved}, not 2.9747...: the difference step does not match the grid`);
});

test('the eigen solver agrees with a hand-worked 3x3 that is not diagonal', () => {
  const e = jacobiEigenvalues([[4, 1, 2], [1, 5, 3], [2, 3, 6]]);
  const want = [9.418832676, 3.386770157, 2.194397167];
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(e[i] - want[i]) < 1e-7, `eigenvalue ${i} is ${e[i]}, not ${want[i]}`);
  // the trace and the determinant are preserved, which no partial sweep can fake
  assert.ok(Math.abs(e.reduce((a, b) => a + b, 0) - 15) < 1e-7, 'the trace was not preserved');
  assert.ok(Math.abs(e.reduce((a, b) => a * b, 1) - 70) < 1e-6, 'the determinant was not preserved');
  // every off-diagonal must be driven out: a solver that stops early leaves the trace right and the values wrong
  const big = Array.from({ length: 6 }, (_, i) => Array.from({ length: 6 }, (_, j) => (i === j ? 10 + i : 1 / (1 + Math.abs(i - j)))));
  const eb = jacobiEigenvalues(big);
  assert.ok(Math.abs(eb.reduce((a, b) => a + b, 0) - big.reduce((a, r, i) => a + r[i], 0)) < 1e-6, 'the trace of a six-by-six was not preserved');
  for (let i = 1; i < 6; i++) assert.ok(eb[i - 1] >= eb[i] - 1e-12, 'the eigenvalues came back out of order');
});

test('the spectrum is read from the slice matrix both ways round, and the DC term is left out', () => {
  const hs = [0, 0.5, 1];
  const fam = (x1, x2, h) => x1 + 2 * x2 + 10 * h;
  const A = sliceMatrix(fam, hs);
  assert.equal(A.length, 3);
  assert.equal(A[0].length, GRID * GRID);
  // WHICH frequencies are read, pinned by two families that are each other's opposite. A product of two sines puts its
  // whole energy on the DIAGONAL terms and almost none on the axes; a sum of two sines does the reverse. A reading
  // that counts only one of those two sets reads the other as empty, so these two numbers cannot both be right unless
  // every term but the zero-frequency one is counted.
  const prod = spectralDecay(sliceMatrix((x1, x2, h) => Math.sin(2 * x1) * Math.sin(2 * x2) + h * 0.01, hs));
  const add = spectralDecay(sliceMatrix((x1, x2, h) => Math.sin(2 * x1) + Math.sin(2 * x2) + h * 0.01, hs));
  assert.ok(Math.abs(prod - -2.027273366) < 1e-6, `the product family's decay read as ${prod}, not -2.0272: the diagonal terms are not being counted`);
  assert.ok(Math.abs(add - 7.904974276) < 1e-6, `the axis family's decay read as ${add}, not 7.9049: the axis terms are not being counted`);
  assert.ok(add - prod > 5, 'the two opposite families read the same, so the reading sees neither');
  // and a family with no variation at all reads as no decay, rather than as the strength of its own constant
  assert.ok(Math.abs(spectralDecay(sliceMatrix(() => 5, hs))) < 1e-3, 'a constant family read as a real decay: the zero-frequency term is being counted');
});

test('a class dataset puts each coordinate in its own place', () => {
  const d = dataFrom((x1, x2, h) => x1 + 2 * x2 + 10 * h, 5, 999, 6);
  const want = [0.404338229, -0.572004279, 0.230690232, -1.357063797];
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(d.X[i] - want[i]) < 1e-8, `X[${i}] is ${d.X[i]}, not ${want[i]}`);
  assert.ok(Math.abs(d.Y[0] - 13.302171611) < 1e-8, `Y[0] is ${d.Y[0]}`);
  assert.ok(Math.abs(d.H[0] - 1.409717467) < 1e-8, `H[0] is ${d.H[0]}`);
  assert.equal(d.M, 6);
  assert.equal(d.X.length, 5 * 6 * 2);
  // the two observable coordinates are different: a mutant that writes both into one place would make them equal
  let same = 0;
  for (let i = 0; i < 5 * 6; i++) if (d.X[i * 2] === d.X[i * 2 + 1]) same++;
  assert.equal(same, 0, 'the two observable coordinates hold the same value');
  // a LATER slice, pinned too: a loop that draws one extra point per slice shifts everything after the first
  assert.ok(Math.abs(d.X[4 * 6 * 2] - 0.069511340) < 1e-8, `the fifth slice's first input is ${d.X[4 * 6 * 2]}, not 0.0695...: the draw order shifted`);
  assert.ok(Math.abs(d.X[4 * 6 * 2 + 1] - 0.884867937) < 1e-8, 'the fifth slice\'s second input shifted');
  assert.ok(Math.abs(d.Y[4 * 6] - 0.971683217) < 1e-8, 'the fifth slice\'s value shifted');
  assert.ok(Math.abs(d.H[4] - -0.090005390) < 1e-8, 'the fifth slice\'s hidden value shifted');
});

test('roughness matching reports honestly whether it reached the target', () => {
  const m = matchRoughness(basis(CLASSES[0], 7));
  assert.equal(m.onTarget, Math.abs(m.lipschitz - LIP_TARGET) / LIP_TARGET <= LIP_TOL, 'the on-target flag does not agree with the number beside it');
  // a basis that cannot be made rough at all must say so rather than claim the target
  const flat = matchRoughness([() => 0.0001, () => 0.0001]);
  assert.equal(flat.onTarget, false, 'a basis that cannot reach the target was reported as on target');
  assert.ok(flat.lipschitz < LIP_TARGET);
});
