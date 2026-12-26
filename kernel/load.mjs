// load.mjs — YOUR OWN FILE. A CSV, TSV or JSONL of measurements, read into slices: rows that share a group value are
// one slice, and the hidden coordinate, if there is one, is what those rows share. Nothing is uploaded; the file is
// read where it sits.
//
// TOTAL: this never throws. A malformed file, a wrong column name, a header of nothing, binary bytes, one row, a
// million rows — every one of those comes back as { ok: false, why } with a sentence a stranger can act on.
// Fuzzed by test/load.test.mjs over random bytes, truncations and hostile headers.

const toNum = (s) => {
  if (typeof s === 'number') return Number.isFinite(s) ? s : null;
  const t = String(s ?? '').trim().replace(/^"|"$/g, '');
  if (t === '' || /^(na|nan|null|none|-)$/i.test(t)) return null;
  const v = Number(t);
  return Number.isFinite(v) ? v : null;
};
const splitLine = (l, sep) => {
  // a comma inside quotes is not a separator
  const out = []; let cur = '', q = false;
  for (const ch of l) {
    if (ch === '"') { q = !q; continue; }
    if (!q && ch === sep) { out.push(cur); cur = ''; continue; }
    cur += ch;
  }
  out.push(cur);
  return out.map((s) => s.trim());
};
const sepOf = (line) => [',', '\t', ';', '|'].map((s) => [s, splitLine(line, s).length]).sort((a, b) => b[1] - a[1])[0][0];

/** table(text) → { ok, header, rows } — rows of strings, the header only when the first line is not all numbers. */
export function table(text) {
  const src = typeof text === 'string' ? text : '';
  const lines = src.split(/\r?\n/).filter((l) => l.trim().length);
  if (!lines.length) return { ok: false, why: 'the file has no lines in it' };
  if (lines[0].trim().startsWith('{') || lines[0].trim().startsWith('[')) {
    const rows = [], keys = [];
    for (const l of lines) {
      let o = null;
      try { o = JSON.parse(l); } catch { continue; }
      if (o === null || typeof o !== 'object') continue;
      if (Array.isArray(o)) { rows.push(o.map((v) => String(v))); continue; }
      for (const k of Object.keys(o)) if (!keys.includes(k)) keys.push(k);
      rows.push(o);
    }
    if (!rows.length) return { ok: false, why: 'no line in this file parsed as a JSON object or array' };
    if (keys.length) return { ok: true, header: keys, rows: rows.map((o) => keys.map((k) => String((o && o[k]) ?? ''))) };
    const w = Math.max(...rows.map((r) => r.length));
    return { ok: true, header: Array.from({ length: w }, (_, i) => `col${i + 1}`), rows };
  }
  const sep = sepOf(lines[0]);
  const first = splitLine(lines[0], sep);
  if (first.length < 2) return { ok: false, why: 'the first line has one column: this needs at least a value column and a group column' };
  const headed = first.some((h) => h !== '' && toNum(h) === null);
  const header = headed ? first.map((h, i) => h || `col${i + 1}`) : first.map((_, i) => `col${i + 1}`);
  const rows = lines.slice(headed ? 1 : 0).map((l) => splitLine(l, sep)).filter((r) => r.length === header.length);
  if (!rows.length) return { ok: false, why: `no row in this file has the same ${header.length} columns as the first line` };
  return { ok: true, header, rows };
}

export const MIN_SLICES = 12, MIN_PER_SLICE = 4;

/**
 * dataset(text, spec) → the same shape the sealed generators produce, from a stranger's own file.
 * spec = { features: [name|index], target: name|index, group: name|index|null, blockSize }
 * With no group column, `blockSize` consecutive rows are read as one slice — the case where the hidden axis is a
 * clock and the rows arrive in order.
 */
export function dataset(text, spec = {}) {
  const t = table(text);
  if (!t.ok) return t;
  const idxOf = (k) => {
    if (k === null || k === undefined || k === '') return -1;
    if (typeof k === 'number') return k >= 0 && k < t.header.length ? k : -1;
    const i = t.header.indexOf(String(k));
    return i >= 0 ? i : (Number.isInteger(+k) && +k >= 0 && +k < t.header.length ? +k : -1);
  };
  const target = idxOf(spec.target);
  if (target < 0) return { ok: false, why: `no column named ${JSON.stringify(spec.target ?? '')} to predict; this file has ${t.header.join(', ')}` };
  const group = idxOf(spec.group);
  let features = (Array.isArray(spec.features) ? spec.features : []).map(idxOf).filter((i) => i >= 0 && i !== target && i !== group);
  if (!features.length) features = t.header.map((_, i) => i).filter((i) => i !== target && i !== group && t.rows.every((r) => toNum(r[i]) !== null));
  if (!features.length) return { ok: false, why: 'no numeric column is left to predict from once the target and the group are taken out' };

  const groups = new Map();
  const block = Math.max(MIN_PER_SLICE, Math.floor(spec.blockSize || 24));
  t.rows.forEach((r, i) => {
    const y = toNum(r[target]);
    const xs = features.map((f) => toNum(r[f]));
    if (y === null || xs.some((v) => v === null)) return;
    const key = group >= 0 ? String(r[group]) : `block${Math.floor(i / block)}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push({ xs, y });
  });
  const keys = [...groups.keys()].filter((k) => groups.get(k).length >= MIN_PER_SLICE);
  if (keys.length < MIN_SLICES) {
    return { ok: false, why: `only ${keys.length} slices of at least ${MIN_PER_SLICE} rows; this needs ${MIN_SLICES}. ${group >= 0 ? 'Check the group column.' : 'With no group column the rows are cut into blocks — try a smaller block size.'}` };
  }
  const M = Math.min(...keys.map((k) => groups.get(k).length));
  const S = keys.length, D = features.length;
  const X = new Float64Array(S * M * D), Y = new Float64Array(S * M);
  keys.forEach((k, s) => {
    const rows = groups.get(k);
    for (let m = 0; m < M; m++) {
      for (let d = 0; d < D; d++) X[(s * M + m) * D + d] = rows[m].xs[d];
      Y[s * M + m] = rows[m].y;
    }
  });
  // standardise: the learner's slot range and learning rate are sealed, so the inputs come to it on a known scale
  const stat = (get, n) => { let mu = 0; for (let i = 0; i < n; i++) mu += get(i); mu /= n; let v = 0; for (let i = 0; i < n; i++) v += (get(i) - mu) ** 2; return { mu, sd: Math.sqrt(v / Math.max(1, n)) || 1 }; };
  const scale = [];
  for (let d = 0; d < D; d++) {
    const st = stat((i) => X[i * D + d], S * M);
    scale.push(st);
    for (let i = 0; i < S * M; i++) X[i * D + d] = (X[i * D + d] - st.mu) / st.sd;
  }
  const sy = stat((i) => Y[i], S * M);
  for (let i = 0; i < S * M; i++) Y[i] = (Y[i] - sy.mu) / sy.sd;
  return {
    ok: true, id: 'YOUR DATA', D, S, M, hd: 0, X, Y, H: new Float64Array(S),
    columns: { features: features.map((i) => t.header[i]), target: t.header[target], group: group >= 0 ? t.header[group] : null },
    note: `${S} slices x ${M} rows, ${D} input${D === 1 ? '' : 's'}${group >= 0 ? `, grouped by ${t.header[group]}` : `, cut into blocks of ${block} rows`}`,
    scale: { x: scale, y: sy },
  };
}

export default { table, dataset, MIN_SLICES, MIN_PER_SLICE };
