// rng.mjs — the deterministic core. The same mulberry32 and Box-Muller the predecessor (fold-confinement) used, so a
// generator built from a seed is byte-identical in node and in the page. No clock, no entropy, no network.
export const prng = (s) => () => {
  s |= 0; s = (s + 0x6D2B79F5) | 0;
  let t = Math.imul(s ^ (s >>> 15), 1 | s);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

export const gauss = (r) => {                      // Box-Muller
  const u = Math.max(r(), 1e-12), v = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
};

export const SEED = 0x5EED_C0DE;

/** A fixed permutation of 0..n-1 from a seed: Fisher-Yates, so the training order is the same everywhere. */
export function permutation(n, seed) {
  const r = prng(seed), a = new Int32Array(n);
  for (let i = 0; i < n; i++) a[i] = i;
  for (let i = n - 1; i > 0; i--) { const j = (r() * (i + 1)) | 0, t = a[i]; a[i] = a[j]; a[j] = t; }
  return a;
}

export const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
export const sd = (xs) => {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) * (b - m), 0) / (xs.length - 1));
};

/** Spearman's rank correlation. Ties take their average rank. Returns 0 when either side is constant. */
export function spearman(a, b) {
  const n = Math.min(a.length, b.length);
  if (n < 3) return 0;
  const rank = (xs) => {
    const idx = [...xs.keys()].sort((i, j) => xs[i] - xs[j]), out = new Float64Array(n);
    for (let i = 0; i < n;) {
      let j = i;
      while (j + 1 < n && xs[idx[j + 1]] === xs[idx[i]]) j++;
      const r = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) out[idx[k]] = r;
      i = j + 1;
    }
    return out;
  };
  const ra = rank(a.slice(0, n)), rb = rank(b.slice(0, n));
  const ma = mean([...ra]), mb = mean([...rb]);
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = ra[i] - ma, y = rb[i] - mb; num += x * y; da += x * x; db += y * y; }
  return da === 0 || db === 0 ? 0 : num / Math.sqrt(da * db);
}
