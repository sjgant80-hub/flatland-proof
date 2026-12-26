// classes.mjs — THE PROPERTY HUNT. fold-confinement round 3's null suite refuted its own mechanism: a random-Fourier
// control with no structure at all resisted extraction MORE than the structured teacher. Its named cause was that the
// property doing the work had never been measured. So this file sweeps a family of fixed random function classes at
// MATCHED coefficient count and MATCHED measured roughness, and measures four properties of each instead of assuming
// one. Which property predicts recoverability is the finding, whichever it turns out to be.
//
// Every class builds the same kind of slice family: f(x, h) = sum_j c_j(h) * b_j(x), with the SAME coefficient law for
// every class, so the only thing that differs between classes is the spatial basis b_j.
import { prng, gauss } from './rng.mjs';
import { D, XLO, XHI, MPTS, OBS_NOISE } from './generators.mjs';

export const K = 12;                 // basis functions, matched across every class
export const LIP_TARGET = 3.0;       // the common measured roughness every class is rescaled to
export const LIP_TOL = 0.02;         // within 2%
export const GRID = 21;              // the fixed grid properties are measured on

export const CLASSES = [
  { id: 'RFF-0.5', kind: 'rff', alpha: 0.5 }, { id: 'RFF-1', kind: 'rff', alpha: 1 },
  { id: 'RFF-2', kind: 'rff', alpha: 2 },     { id: 'RFF-3', kind: 'rff', alpha: 3 },
  { id: 'MLP-2', kind: 'mlp', depth: 2 },     { id: 'MLP-4', kind: 'mlp', depth: 4 },
  { id: 'POLY-5', kind: 'poly', deg: 5 },     { id: 'PL-16', kind: 'pl', knots: 16 },
];

/** basis(spec, seed) → K functions of x, each a draw from that class. Scale `w` multiplies every input frequency. */
export function basis(spec, seed) {
  const r = prng(seed), fns = [];
  for (let j = 0; j < K; j++) {
    if (spec.kind === 'rff') {
      // amplitude ~ (j+1)^-alpha: the class's spectral decay is set here and MEASURED later, not asserted
      const f1 = gauss(r), f2 = gauss(r), ph = r() * 2 * Math.PI, amp = Math.pow(j + 1, -spec.alpha);
      fns.push((w, x1, x2) => amp * Math.sin(w * (f1 * x1 + f2 * x2) + ph));
    } else if (spec.kind === 'mlp') {
      const L = [];
      let inp = D;
      for (let l = 0; l < spec.depth; l++) { const out = l === spec.depth - 1 ? 1 : 6; L.push({ out, inp, W: Float64Array.from({ length: out * inp }, () => gauss(r) / Math.sqrt(inp)), b: Float64Array.from({ length: out }, () => gauss(r) * 0.3) }); inp = out; }
      fns.push((w, x1, x2) => {
        let a = [w * x1, w * x2];
        for (const l of L) { const o = []; for (let i = 0; i < l.out; i++) { let z = l.b[i]; for (let k = 0; k < l.inp; k++) z += l.W[i * l.inp + k] * a[k]; o.push(Math.tanh(z)); } a = o; }
        return a[0];
      });
    } else if (spec.kind === 'poly') {
      const c = [];
      for (let p = 0; p <= spec.deg; p++) for (let q = 0; q + p <= spec.deg; q++) c.push([p, q, gauss(r) / (1 + p + q) ** 2]);
      fns.push((w, x1, x2) => c.reduce((a, [p, q, k]) => a + k * Math.pow(w * x1, p) * Math.pow(w * x2, q), 0) * 0.4);
    } else {
      const kn = Array.from({ length: spec.knots }, () => [XLO + (XHI - XLO) * r(), gauss(r)]).sort((a, b) => a[0] - b[0]);
      const dir = [gauss(r), gauss(r)], n = Math.hypot(dir[0], dir[1]) || 1;
      fns.push((w, x1, x2) => {
        const t = Math.max(XLO, Math.min(XHI, w * (dir[0] * x1 + dir[1] * x2) / n));
        let i = 0;
        while (i < kn.length - 2 && kn[i + 1][0] < t) i++;
        const [t0, v0] = kn[i], [t1, v1] = kn[i + 1] || kn[i];
        return t1 === t0 ? v0 : v0 + (v1 - v0) * (t - t0) / (t1 - t0);
      });
    }
  }
  return fns;
}

/** grid(g) → the fixed g x g lattice over the observable window. */
export function gridPoints(g = GRID) {
  const pts = [];
  for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) pts.push([XLO + (XHI - XLO) * i / (g - 1), XLO + (XHI - XLO) * j / (g - 1)]);
  return pts;
}

/** lipschitz(f, w) → the largest gradient magnitude on the grid: the measured roughness. */
export function lipschitz(f, w, g = GRID) {
  const step = (XHI - XLO) / (g - 1), pts = gridPoints(g);
  let best = 0;
  for (const [x1, x2] of pts) {
    const d1 = (f(w, x1 + step / 2, x2) - f(w, x1 - step / 2, x2)) / step;
    const d2 = (f(w, x1, x2 + step / 2) - f(w, x1, x2 - step / 2)) / step;
    const m = Math.hypot(d1, d2);
    if (Number.isFinite(m) && m > best) best = m;
  }
  return best;
}

/**
 * matchRoughness(fns) → the input-frequency scale at which this class's measured Lipschitz constant equals the common
 * target. Bisection on a monotone-in-practice quantity; the achieved value is returned so the match is checkable and
 * a class that cannot reach the target is reported rather than quietly left off-target.
 */
export function matchRoughness(fns, target = LIP_TARGET) {
  const L = (w) => Math.max(...fns.map((f) => lipschitz(f, w)));
  let lo = 1e-3, hi = 8;
  if (L(hi) < target) hi = 64;
  for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (L(mid) < target) lo = mid; else hi = mid; }
  const w = (lo + hi) / 2, got = L(w);
  return { w, lipschitz: got, onTarget: Math.abs(got - target) / target <= LIP_TOL };
}

// ---------------------------------------------------------------- the slice family and its matrix
/**
 * coeff(j, h) — the one coefficient law every class shares, so the only thing differing between classes is the spatial
 * basis. It makes the slice family affine in the hidden coordinate, f(x, h) = A(x) + h*B(x): the simplest dependence
 * there is, so the hidden value is identifiable IN PRINCIPLE for every class.
 *
 * That criterion is the reason for this law and the only reason. It was checked with the ORACLE - a learner handed the
 * generator's own hidden value - before any property was correlated with anything: the oracle reaches 0.045 to 0.172
 * held-out error on every class, so no class is unrecoverable merely because its family is too wild in h. The law was
 * not chosen by which property then won; the sweep's own classes still span 0.06 to 0.95 recoverability under it, and
 * the difficulty lives entirely in the spatial basis, which is what the sweep is for.
 */
export const HLO = -1.5, HHI = 1.5;
export const coeff = (j, h) => Math.cos(0.6 * j) + h * Math.sin(0.6 * j);

/** family(fns, w) → f(x, h), the slice family built from that basis. */
export const family = (fns, w) => (x1, x2, h) => fns.reduce((a, f, j) => a + coeff(j, h) * f(w, x1, x2), 0) / Math.sqrt(K);

/** sliceMatrix(fam, hs) → A[s][g]: every slice evaluated on the fixed grid. The matrix every property is read from. */
export function sliceMatrix(fam, hs, g = GRID) {
  const pts = gridPoints(g);
  return hs.map((h) => pts.map(([x1, x2]) => fam(x1, x2, h)));
}

/** jacobiEigenvalues(Asym) — a symmetric Jacobi sweep. Deterministic, no library, no randomness. */
export function jacobiEigenvalues(Asym, sweeps = 60) {
  const n = Asym.length, A = Asym.map((r) => [...r]);
  for (let s = 0; s < sweeps; s++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-15) continue;
      const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), sn = t * c;
      for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - sn * akq; A[k][q] = sn * akp + c * akq; }
      for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - sn * aqk; A[q][k] = sn * apk + c * aqk; }
    }
  }
  return A.map((r, i) => r[i]).sort((a, b) => b - a);
}

/** spectrum(A) → the singular values of the slice matrix, via the eigenvalues of A A^T. */
export function spectrum(A) {
  const n = A.length, G = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) for (let j = i; j < n; j++) {
    let s = 0;
    for (let k = 0; k < A[i].length; k++) s += A[i][k] * A[j][k];
    G[i][j] = s; G[j][i] = s;
  }
  return jacobiEigenvalues(G).map((e) => Math.sqrt(Math.max(0, e)));
}

/** effectiveRank(sv) — exp of the entropy of the normalised singular values. How many directions the family really uses. */
export function effectiveRank(sv) {
  const tot = sv.reduce((a, b) => a + b, 0);
  if (tot <= 0) return 0;
  let H = 0;
  for (const s of sv) { const p = s / tot; if (p > 1e-15) H -= p * Math.log(p); }
  return Math.exp(H);
}

/** participation(sv) — (sum s^2)^2 / sum s^4: the intrinsic dimension of the output set. */
export function participation(sv) {
  let a = 0, b = 0;
  for (const s of sv) { a += s * s; b += s * s * s * s; }
  return b > 0 ? (a * a) / b : 0;
}

/**
 * spectralDecay(A, g) — the measured decay exponent: a log-log fit of the 2-D DCT amplitude against radial frequency,
 * averaged over slices. Measured from the data, never taken from the class's own definition.
 */
export function spectralDecay(A, g = GRID) {
  const bins = new Map();
  for (const row of A) {
    for (let u = 0; u < 8; u++) for (let v = 0; v < 8; v++) {
      if (u === 0 && v === 0) continue;
      let c = 0;
      for (let i = 0; i < g; i++) for (let j = 0; j < g; j++) {
        c += row[i * g + j] * Math.cos(Math.PI * (i + 0.5) * u / g) * Math.cos(Math.PI * (j + 0.5) * v / g);
      }
      const k = Math.round(Math.hypot(u, v));
      if (k < 1) continue;
      if (!bins.has(k)) bins.set(k, []);
      bins.get(k).push(Math.abs(c) / (g * g));
    }
  }
  const pts = [...bins.entries()].map(([k, vs]) => [Math.log(k), Math.log(vs.reduce((a, b) => a + b, 0) / vs.length + 1e-12)]).sort((a, b) => a[0] - b[0]);
  if (pts.length < 3) return 0;
  const mx = pts.reduce((a, p) => a + p[0], 0) / pts.length, my = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  let num = 0, den = 0;
  for (const [x, y] of pts) { num += (x - mx) * (y - my); den += (x - mx) * (x - mx); }
  return den > 0 ? -num / den : 0;      // reported as a positive decay exponent
}

/** dataFrom(fam, S, seed) → a dataset in the same shape the sealed generators produce, for this class. */
export function dataFrom(fam, S, seed, M = MPTS) {
  const r = prng(seed);
  const d = { id: 'CLASS', D, S, M, hd: 1, X: new Float64Array(S * M * D), Y: new Float64Array(S * M), H: new Float64Array(S) };
  for (let s = 0; s < S; s++) {
    const h = HLO + (HHI - HLO) * r();
    d.H[s] = h;
    for (let m = 0; m < M; m++) {
      const o = (s * M + m) * D, x1 = XLO + (XHI - XLO) * r(), x2 = XLO + (XHI - XLO) * r();
      d.X[o] = x1; d.X[o + 1] = x2;
      d.Y[s * M + m] = fam(x1, x2, h) + gauss(r) * OBS_NOISE;
    }
  }
  return d;
}
