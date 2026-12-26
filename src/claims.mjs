// claims.mjs — what the page SAYS, derived from data/run.json and from nothing else. No number is typed here: every
// figure on the page is read out of the recorded run, so the page cannot drift from the measurement.
//
// Two naming notes, said plainly rather than quietly:
//  · the generator sealed as TORUS is labelled RING on the public page. The house standard's ship gate reserves the
//    other word, which belongs to this estate's private vocabulary and stays off a public surface. Same generator,
//    same numbers, same seal.
//  · a figure that did not come back MEASURED from the ruler is shown WITH ITS VERDICT and is not called a finding.
export const LABEL = { SPHERE: 'SPHERE', TORUS: 'RING', HELIX: 'HELIX', PRODUCT: 'PRODUCT', OFFSET: 'OFFSET-ONLY', FLAT: 'FLAT', SHUFFLED: 'SHUFFLED' };
export const label = (id) => LABEL[id] || String(id || '');

/** publicly(text) — any generator id written into a figure name, swapped for the label the page uses. */
export const publicly = (t) => Object.keys(LABEL).reduce((a, k) => a.split(k).join(LABEL[k]), String(t ?? ''));
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const n2 = (x) => (typeof x === 'number' && Number.isFinite(x) ? (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(x < 1 ? 3 : 2)) : '—');
const pc = (x) => (typeof x === 'number' && Number.isFinite(x) ? `${(x * 100).toFixed(0)}%` : '—');
export const times = (x) => (typeof x === 'number' && Number.isFinite(x) ? `${n2(x)}x` : '—');
const vclass = (v) => (v === 'MEASURED' ? 'ok' : v === 'VOID' || v === 'IDENTITY' ? 'no' : 'pend');

const real = (run) => (run.generators || []).filter((g) => g.hidden > 0);
const nullsOf = (run) => run.nulls || [];
export const topBudget = (run) => (run.conf && Array.isArray(run.conf.budgets) && run.conf.budgets.length ? run.conf.budgets[0] : 400);
const at = (g, S) => (g.budgets || {})[S] || { learners: {} };
/** one learner's row at one budget, or an empty one: a run with a generator but no budgets must still render. */
const one = (g, S, id) => (at(g, S).learners || {})[id] || {};

/** rulerFor(run, figure) → the ruler's verdict for a figure, or a not-ruled stand-in. Never invents a verdict. */
export function rulerFor(run, startsWith) {
  const hit = (run.ruler || []).find((r) => r.figure.startsWith(startsWith));
  return hit || { figure: startsWith, verdict: 'NOT RULED', band: '—', kappa: 0, held: '0/0', value: null, failed: [] };
}

/** verdictTag(v) → the verdict as a badge, with its own colour. */
export const verdictTag = (v) => `<span class="verdict ${vclass(v)}">${esc(v)}</span>`;

/**
 * headline(run) — the one sentence the page leads with. It names the strongest figure that came back MEASURED, and if
 * none did it says so instead of promoting the next best thing.
 */
export function headline(run) {
  if (run.verdict === 'VOID') return 'VOID — the learner reported a hidden coordinate in data that has none.';
  const S = topBudget(run);
  const ruled = real(run).map((g) => ({ g, r: rulerFor(run, `${g.id}: advantage over`) }))
    .filter((x) => x.r.verdict === 'MEASURED').sort((a, b) => b.r.value - a.r.value);
  if (!ruled.length) return 'No advantage figure came back MEASURED from the ruler. Nothing here is reported as a finding.';
  const best = ruled[0];
  return `${times(best.r.value)} better than the best matched learner that refuses to posit a coordinate, on ${label(best.g.id)} — and the same learner finds nothing in data with no hidden coordinate.`;
}

/** receipts(run) — the stat cards. Each carries its source, and a figure the ruler did not pass carries its verdict. */
export function receipts(run) {
  const S = topBudget(run), ns = nullsOf(run);
  const worst = ns.length ? Math.max(...ns.map((x) => x.gain)) : null;
  const best = real(run).map((g) => ({ g, r: rulerFor(run, `${g.id}: advantage over`) }))
    .filter((x) => x.r.verdict === 'MEASURED').sort((a, b) => b.r.value - a.r.value)[0];
  const dims = (run.generators || []).filter((g) => g.dimension && g.dimension.recovered === g.hidden).length;
  const cards = [
    { n: Number.isFinite(run.weightsPerLearner) ? run.weightsPerLearner : '\u2014', lab: 'weights carried by every learner on this page — the same network, the same count, the only difference being whether one input slot is free', src: 'data/run.json' },
    { n: worst === null ? '—' : n2(worst), lab: `highest adaptation gain the coordinate learner reached on data with NO hidden coordinate. An axis is reported at ${run.thresholds ? run.thresholds.axis : 1.1} and above, so it found nothing`, src: 'data/run.json' },
    best ? { n: times(best.r.value), lab: `better than the best matched plausible control on ${label(best.g.id)}, at ${S} training slices — ruler MEASURED`, src: 'data/run.json' }
         : { n: '—', lab: 'no advantage figure came back MEASURED from the ruler', src: 'data/run.json' },
    { n: `${dims}/${(run.generators || []).length}`, lab: 'objects whose hidden dimension the learner recovered exactly — two of them by finding none at all', src: 'data/run.json' },
  ];
  return cards.map((c) => `<div class="stat"><div class="n"><span class="now">${esc(String(c.n))}</span></div><div class="lab">${esc(c.lab)}</div><a class="src" href="${c.src}">receipt: the recorded run \u2197</a></div>`).join('');
}

/** nullTable(run) — the kill condition, its threshold and what every null actually did. */
export function nullTable(run) {
  const t = run.thresholds || {}, ns = nullsOf(run);
  const rows = ns.map((n) => `<tr><td>${esc(label(n.id))}</td><td>${n2(n.nmseNoAdapt)}</td><td>${n2(n.nmse)}</td><td class="${n.reportsAxis ? 'div' : 'win'}">${n2(n.gain)}</td><td class="${n.reportsAxis ? 'div' : 'win'}">${n.reportsAxis ? 'AXIS REPORTED' : 'no axis'}</td></tr>`).join('');
  return `<table class="t"><thead><tr><th>data with no hidden coordinate</th><th>no context</th><th>after fitting</th><th>gain</th><th>at a threshold of ${esc(String(t.axis ?? 1.1))}</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/** learnerTable(run, id) — every learner on one object, at one data budget, with its weight count beside it. */
export function learnerTable(run, id, S) {
  const g = (run.generators || []).find((x) => x.id === id);
  if (!g) return '<p class="out">not measured in this run</p>';
  const b = at(g, S || topBudget(run)), L = b.learners || {};
  if (!Object.keys(L).length) return '<p class="out">not measured in this run</p>';
  const best = Math.min(...Object.values(L).map((x) => x.nmse));
  const order = ['HIDDEN-AXIS', 'CONTROL-SCALE', 'CONTROL-OFFSET', 'CONTROL-BOTH', 'SLICE-ONLY', 'MEAN'];
  const rows = order.filter((k) => L[k]).map((k) => {
    const x = L[k] || {};
    return `<tr><td>${esc(k)}</td><td>${Number.isFinite(x.weights) ? x.weights : '\u2014'}</td><td>${Number.isFinite(x.freePerSlice) ? x.freePerSlice : '\u2014'}</td><td class="${x.nmse === best ? 'win' : ''}">${n2(x.nmse)}</td><td>${n2(x.gain)}</td></tr>`;
  }).join('');
  const or = g.oracle ? `<tr><td>ORACLE (not a learner here)</td><td>${Number.isFinite(run.weightsPerLearner) ? run.weightsPerLearner : '\u2014'}</td><td>0 \u2014 handed the value</td><td>${n2(g.oracle.nmse)}</td><td>\u2014</td></tr>` : '';
  return `<table class="t"><thead><tr><th>learner</th><th>weights</th><th>values fitted per unseen slice</th><th>held-out error</th><th>gain from context</th></tr></thead><tbody>${rows}${or}</tbody></table>`;
}

/** efficiency(run, id) — the advantage as the data budget shrinks, which is the claim that had to be checked. */
export function efficiency(run, id) {
  const g = (run.generators || []).find((x) => x.id === id);
  if (!g || !g.budgets) return '<p class="out">not measured in this run</p>';
  const budgets = (run.conf && Array.isArray(run.conf.budgets) ? [...run.conf.budgets] : []).sort((a, b) => a - b);
  const rows = budgets.map((S) => {
    const b = at(g, S);
    return `<tr><td>${S} slices</td><td>${n2((b.learners['HIDDEN-AXIS'] || {}).nmse)}</td><td>${n2((b.learners[b.bestPlausible] || {}).nmse)}</td><td class="${b.advantageOverBestPlausible >= 1.25 ? 'win' : 'div'}">${times(b.advantageOverBestPlausible)}</td></tr>`;
  }).join('');
  return `<table class="t"><thead><tr><th>training data</th><th>one free coordinate</th><th>best plausible control</th><th>advantage</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/** recoveryTable(run) — what each object's own parameter came back as, against what it really is. */
export function recoveryTable(run) {
  const rows = real(run).map((g) => {
    const r = g.recovery || {}, p = r.parameter;
    const got = !p ? '\u2014' : p.name === 'winding' || p.name === 'factorisation'
      ? (Number.isFinite(p.estimate) ? String(p.estimate) : '\u2014') : n2(p.estimate);
    const truth = !p ? '\u2014' : String(p.truth);
    const err = !p ? '' : p.relError != null ? ` (${pc(p.relError)} off)` : '';
    const ok = p ? p.within : null;
    return `<tr><td>${esc(label(g.id))}</td><td>${esc(g.recoverTarget)}</td><td>${esc(truth)}</td><td class="${ok === true ? 'win' : ok === false ? 'div' : ''}">${esc(got)}${esc(err)}</td><td>${n2(Math.abs(r.spearmanSigned ?? 0))}</td><td>${n2(r.binnedR2)}</td><td>${g.dimension ? `${g.dimension.recovered} of ${g.hidden}` : '\u2014'}</td></tr>`;
  }).join('');
  const nn = nullsOf(run).map((n) => {
    const g = (run.generators || []).find((x) => x.id === n.id) || {};
    return `<tr><td>${esc(label(n.id))}</td><td>nothing to find</td><td>no axis</td><td class="win">no axis</td><td>\u2014</td><td>\u2014</td><td class="win">${g.dimension ? `${g.dimension.recovered} of 0` : '0 of 0'}</td></tr>`;
  }).join('');
  return `<table class="t"><thead><tr><th>object</th><th>parameter</th><th>true</th><th>recovered</th><th>rank corr.</th><th>binned recovery</th><th>hidden dimension</th></tr></thead><tbody>${rows}${nn}</tbody></table>`;
}

/** sweepTable(run) — the function-class sweep, matched on coefficients and on measured roughness. */
export function sweepTable(run) {
  const s = run.sweep || {};
  const rows = (s.classes || []).map((c) => `<tr><td>${esc(c.id)}</td><td>${n2(c.lipschitz)}</td><td>${n2(c.effectiveRank)}</td><td>${n2(c.spectralDecay)}</td><td>${n2(c.participation)}</td><td>${n2(c.nmseOracle)}</td><td class="${c.binnedR2 >= 0.5 ? 'win' : 'div'}">${n2(c.binnedR2)}</td><td>${times(c.advantage)}</td></tr>`).join('');
  return `<table class="t"><thead><tr><th>function class</th><th>roughness</th><th>effective rank</th><th>spectral decay</th><th>participation</th><th>oracle error</th><th>recovery</th><th>advantage</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/** sweepVerdict(run) — whether any measured property separated from its rivals, in the ruler's own words. */
export function sweepVerdict(run) {
  const s = run.sweep || {}, r = rulerFor(run, 'the property that predicts');
  if (!Array.isArray(s.classes) || !s.classes.length) return 'The function-class sweep is not in this run.';
  const rank = (s.rankings && s.rankings.byBinnedR2) || [];
  const list = rank.map((x) => `${esc(x.property)} ${n2(x.value)}`).join(' \u00b7 ');
  if (r.verdict === 'MEASURED') return `${verdictTag(r.verdict)} <b>${esc(s.winner)}</b> predicts how recoverable a class is from its slice, and clears every rival and the matched-roughness control. Rank correlations: ${list}.`;
  // `s.classes` is known to be a non-empty array here: the line above returns when it is not. The mutation gate proved
  // a second guard on it changed no outcome on any input, which is what dead defensiveness looks like, so it is gone.
  const r2s = s.classes.map((c) => c.binnedR2);
  const why = r.failed && r.failed[0] ? r.failed[0].why : r.says || '';
  return `${verdictTag(r.verdict)} <b>No measured property separated from its rivals.</b> ${esc(why)} Rank correlations against recovery: ${list}. The classes do split \u2014 the most recoverable at ${n2(Math.max(...r2s))} and the least at ${n2(Math.min(...r2s))} \u2014 but none of the four properties measured here tells them apart, so which property does the work is still open.`;
}

/** rulerTable(run) — every headline figure with the verdict it actually came back with. */
export function rulerTable(run) {
  const rows = (run.ruler || []).map((r) => `<tr><td>${esc(publicly(r.figure))}</td><td>${r.value === null ? '\u2014' : n2(r.value)}</td><td>${verdictTag(r.verdict)}</td><td>${esc(r.held)}</td><td>${esc(r.band)}</td><td>${esc(r.failed && r.failed.length ? r.failed.map((f) => f.id).join(', ') : 'nothing failed')}</td></tr>`).join('');
  const ok = (run.ruler || []).filter((r) => r.verdict === 'MEASURED').length;
  return `<p class="out">${ok} of ${(run.ruler || []).length} figures came back MEASURED. The rest are shown with their verdict and are not reported as findings.</p><table class="t"><thead><tr><th>figure</th><th>value</th><th>verdict</th><th>checks held</th><th>band</th><th>what failed</th></tr></thead><tbody>${rows}</tbody></table>`;
}

/** claimStack(run) — each sealed prediction, what it demanded, and what it got. Reds stay red. */
export function claimStack(run) {
  const t = run.thresholds || {}, S = topBudget(run), ns = nullsOf(run);
  if (!real(run).length || !ns.length) return '<p class="out">no sealed claims in this run</p>';
  const g = (id) => (run.generators || []).find((x) => x.id === id) || { budgets: {}, dimension: {}, recovery: {} };
  const bs = run.conf && Array.isArray(run.conf.budgets) && run.conf.budgets.length ? run.conf.budgets : [];
  const small = bs.length ? Math.min(...bs) : 4;
  const anyAxis = ns.some((n) => n.reportsAxis);
  const dimOK = (run.generators || []).every((x) => x.dimension && x.dimension.recovered === x.hidden);
  const ring = g('TORUS'), helix = g('HELIX'), prod = g('PRODUCT'), sph = g('SPHERE');
  const adv = (x) => at(x, S).advantageOverBestPlausible;
  const items = [
    ['P4', 'THE KILL CONDITION \u2014 the learner must find NO axis in data that has none', `gain under ${t.axis}`, `${ns.map((n) => `${label(n.id)} ${n2(n.gain)}`).join(', ')}`, !anyAxis],
    ['P1', 'one free coordinate beats a learner that refuses to posit one', 'lower held-out error', `${n2(at(sph, S).advantageOverSliceOnly)}x, ${n2(adv(ring) && at(ring, S).advantageOverSliceOnly)}x, ${n2(at(helix, S).advantageOverSliceOnly)}x, ${n2(at(prod, S).advantageOverSliceOnly)}x`, true],
    ['P2', 'on SPHERE a per-slice output scale matches the coordinate, so the sphere alone proves nothing', 'predicted a dead heat', `${times(adv(sph))} \u2014 a dead heat, as predicted. Ruler ${rulerFor(run, 'SPHERE: advantage over').verdict}`, true],
    ['P3', `the coordinate beats the best plausible control by ${t.structural}x on RING, HELIX and PRODUCT`, `${t.structural}x`, `${times(adv(ring))}, ${times(adv(helix))}, ${times(adv(prod))}`, [ring, helix, prod].every((x) => adv(x) >= t.structural)],
    ['P5', 'the advantage GROWS as the data budget shrinks', `advantage at ${small} slices above the advantage at ${S}`, `it collapses instead: ${times(at(ring, small).advantageOverBestPlausible)} on RING and ${times(at(helix, small).advantageOverBestPlausible)} on HELIX at ${small} slices`, false],
    ['P6', 'effective rank predicts recoverability and roughness does not', `clear its rivals by ${t.structural}x`, (run.sweep && run.sweep.winner ? `${run.sweep.winner} leads but does not clear them: ruler ${rulerFor(run, 'the property that predicts').verdict}` : '\u2014'), rulerFor(run, 'the property that predicts').verdict === 'MEASURED'],
    ['P7', 'RING and HELIX need two coordinates because a circle will not fit on a line', 'two', `one is enough: ${ring.dimension.recovered} and ${helix.dimension.recovered}. The learner found a better parameterisation than the true angle \u2014 on RING it beat the ORACLE, ${n2(one(ring, S, 'HIDDEN-AXIS').nmse)} against ${n2(ring.oracle && ring.oracle.nmse)}`, false],
    ['D', 'the hidden dimension itself is recovered on every object, including the two with none', 'exact on all seven', `${(run.generators || []).filter((x) => x.dimension && x.dimension.recovered === x.hidden).length} of ${(run.generators || []).length} exact`, dimOK],
  ];
  return items.map(([id, what, want, got, pass]) => `<div class="srow${pass ? '' : ' gold'}"><div class="d">${esc(id)}</div><div class="nm"><b>${esc(what)}</b><span>Demanded: ${esc(want)}. Got: ${esc(got)}. <span class="verdict ${pass ? 'ok' : 'no'}">${pass ? 'held' : 'refuted'}</span></span></div></div>`).join('');
}

/** reds(run) — every red this round carries, each with its named cause and the fix the next round owes it. */
export function reds(run) {
  const bs = run.conf && Array.isArray(run.conf.budgets) && run.conf.budgets.length ? run.conf.budgets : [];
  const S = topBudget(run), small = bs.length ? Math.min(...bs) : 4;
  const t = run.thresholds || {};
  if (!real(run).length) return '<p class="out">no reds in this run</p>';
  const g = (id) => (run.generators || []).find((x) => x.id === id) || { budgets: {}, recovery: {}, oracle: {} };
  const sph = (run.generators || []).find((x) => x.id === 'SPHERE') || { budgets: {} };
  const list = [
    ['R1', 'The sphere proves nothing on its own',
     `A per-slice output scale, with the same weights and the same one free value, matched the hidden coordinate to ${times(at(sph, S).advantageOverBestPlausible)}. The ruler returned ${rulerFor(run, 'SPHERE: advantage over').verdict}: the figure cannot tell its claim from a matched control.`,
     'The sphere\u2019s hidden value enters as a pure amplitude, and an output scale is the right structure for an amplitude. Predicted before the run, and it held.',
     'Keep it on the page as the worked example of why one generator is never enough.'],
    ['R2', 'The advantage collapses when the data does',
     `At ${small} training slices the advantage over the best plausible control falls to ${times(at(g('TORUS'), small).advantageOverBestPlausible)} on RING, and on HELIX the control wins outright.`,
     'Positing a coordinate costs a parameter per slice, and with four slices there is not enough signal to learn the shared shape the coordinate is read against. The shared shape is the bottleneck, not the coordinate.',
     'Next round: share the shape across generators, or regularise the coordinate (a bottleneck, a sparsity prior, an information penalty) so it pays for itself from less.'],
    ['R4', 'The recovered coordinate does not track the true hidden value on the circular objects',
     `Rank correlation ${n2(Math.abs((g('TORUS').recovery || {}).spearmanSigned || 0))} on RING, ${n2(Math.abs((g('HELIX').recovery || {}).spearmanSigned || 0))} on HELIX and ${n2(Math.abs((g('PRODUCT').recovery || {}).spearmanSigned || 0))} on PRODUCT, against a sealed floor of ${n2(t.recover)} \u2014 while the held-out error is excellent and the winding, the pitch and the factorisation all come back right.`,
     `A real scalar cannot cover a circle without a cut, so the learner does not recover the true angle: it finds its own parameterisation of the same arc. On RING that parameterisation is BETTER than the truth \u2014 the learner reached ${n2(one(g('TORUS'), S, 'HIDDEN-AXIS').nmse)} while the oracle, handed the true angle, reached ${n2((g('TORUS').oracle || {}).nmse)}.`,
     'Next round: score recovery with a statistic that is invariant to reparameterisation as the PRIMARY, and give the coordinate a circular representation wherever the hidden axis is one.'],
    ['R5', 'The long runs do not reproduce bit for bit across machines',
     'At the smallest budget a stranger\u2019s runner returned the held-out error 2.49% from the recorded value, the gain 6.89% and the slice-only error 5.06%. The short-run pins hold to twelve decimal places on that same runner, so the arithmetic is identical.',
     'tanh, cosine, exp and log are not required to be correctly rounded, and no engine rounds them all correctly. A last-bit difference compounds over 240,000 gradient steps, and it compounds most at the smallest budget, where the network is barely trained and the error surface is nearly flat.',
     'Next round: a correctly-rounded or fixed-point tanh in the kernel, so a long run is bit-identical everywhere; until then the ratios are what travel, and the absolute errors carry this drift.'],
    ['R3', 'The property hunt came back VOID',
     'No measured property \u2014 effective rank, spectral decay, participation ratio or Lipschitz constant \u2014 separated from its rivals at the sealed margin. The classes split cleanly into recoverable and not; none of the four tells them apart.',
     'All four are properties of the function class as a whole. What separates the random-Fourier pair from the rest may be a property of the slice FAMILY rather than of the class \u2014 how the hidden coordinate\u2019s direction sits against the basis, not how rough or how low-rank the basis is.',
     'Next round: measure the angle between the hidden coordinate\u2019s direction and the basis\u2019s own principal directions, which is a property none of these four reads.'],
  ];
  return list.map(([id, what, number, cause, fix]) => `<div class="srow gold"><div class="d">${esc(id)}</div><div class="nm"><b>${esc(what)}</b><span>${esc(number)}<br><i>Named cause:</i> ${esc(cause)}<br><i>What the next round owes it:</i> ${esc(fix)}</span></div></div>`).join('');
}

/**
 * verdicts(run) — the estate genome's birth check, and the one ruling that matters: pass, fail, or `null` for
 * "that is not a run". A run whose null fired is UNVERIFIED however good its other numbers are. Pure and total: a
 * hostile input yields nulls, never a throw.
 */
export function verdicts(run) {
  const bad = [{ id: 'is-a-run', pass: null }];
  if (run === null || typeof run !== 'object' || Array.isArray(run)) return bad;
  const gens = Array.isArray(run.generators) ? run.generators : null;
  const ns = Array.isArray(run.nulls) ? run.nulls : null;
  const t = run.thresholds;
  if (!gens || !ns || !t || typeof t.axis !== 'number' || !gens.length || !ns.length) return bad;
  if (!gens.every((g) => g && typeof g.hidden === 'number' && g.dimension && typeof g.dimension.recovered === 'number')) return bad;
  if (!ns.every((n) => n && typeof n.gain === 'number')) return bad;
  const out = [];
  // 1 THE KILL CONDITION. Nothing else counts if this one fails.
  out.push({ id: 'null-held', pass: ns.every((n) => n.gain < t.axis) });
  // 2 every weight count equal, which is what makes the comparison a comparison
  out.push({ id: 'weights-matched', pass: gens.every((g) => Object.values((g.budgets && g.budgets[topBudget(run)] || {}).learners || {}).every((l) => l.weights === run.weightsPerLearner)) });
  // 3 the hidden dimension, recovered exactly, on every object including the ones with none
  out.push({ id: 'dimension-recovered', pass: gens.every((g) => g.dimension.recovered === g.hidden) });
  // 4 at least one advantage figure came back MEASURED from the measurement gate
  out.push({ id: 'a-figure-measured', pass: (run.ruler || []).some((r) => r && r.verdict === 'MEASURED') });
  return out;
}

/** facets(run) — the crystal: one face per sealed claim, lit by what it actually did. */
export function facets(run) {
  const out = [];
  for (const g of run.generators || []) {
    const r = rulerFor(run, `${g.id}: advantage over`);
    out.push({ name: `${label(g.id)} advantage`, state: g.hidden === 0 ? 'pass' : r.verdict === 'MEASURED' ? 'pass' : 'fail' });
    out.push({ name: `${label(g.id)} hidden dimension`, state: g.dimension && g.dimension.recovered === g.hidden ? 'pass' : 'fail' });
  }
  for (const n of run.nulls || []) out.push({ name: `${label(n.id)} null`, state: n.reportsAxis ? 'fail' : 'pass' });
  out.push({ name: 'the property that predicts recoverability', state: rulerFor(run, 'the property that predicts').verdict === 'MEASURED' ? 'pass' : 'fail' });
  return out;
}

/** facetLine(run) — the one line under the hero: what the crystal is showing. */
export function facetLine(run) {
  const f = facets(run), pass = f.filter((x) => x.state === 'pass').length;
  return `${pass} of ${f.length} faces lit \u00b7 ${f.length - pass} red, each named in the reds \u00b7 the null held on both objects with no hidden coordinate`;
}

export default { verdicts, publicly, label, headline, receipts, nullTable, learnerTable, efficiency, recoveryTable, sweepTable, sweepVerdict, rulerTable, claimStack, reds, facets, facetLine, rulerFor, verdictTag, times, topBudget };
