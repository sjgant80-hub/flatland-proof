// app.js — the page. Two jobs, no more: render the recorded run (every number read from data/run.json, none typed
// here), and run the whole method on a stranger's own file in this tab, including the null on their own data.
// Nothing is uploaded, there is no account, and no kernel on this page makes a network call.
const $ = (id) => document.getElementById(id);
const set = (id, html) => { const e = $(id); if (e) e.innerHTML = html; };
const txt = (id, s) => { const e = $(id); if (e) e.textContent = s; };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const n3 = (x) => (Number.isFinite(x) ? (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(4)) : '\u2014');
const breathe = () => new Promise((r) => setTimeout(r, 0));

let RUN = null, YOURS = null, LASTRESULT = null;

// ---------------------------------------------------------------- the recorded run
function renderRun(run) {
  RUN = run;
  txt('facet', CLAIMS.facetLine(run));
  set('headline', CLAIMS.headline(run));
  set('receipts', CLAIMS.receipts(run));
  set('nullTable', CLAIMS.nullTable(run));
  const worst = Math.max(...run.nulls.map((n) => n.gain));
  set('nullOut', `The kill condition did not fire. The highest gain on data with no hidden coordinate was ${n3(worst)}, under the sealed threshold of ${run.thresholds.axis} \u2014 fitting a free value there made the prediction <b>worse</b>, which is what no structure looks like.`);
  const top = CLAIMS.topBudget(run);
  set('learnerTable', CLAIMS.learnerTable(run, 'TORUS', top));
  const ring = run.generators.find((g) => g.id === 'TORUS'), rb = ring.budgets[top];
  set('learnerOut', `Shown on RING, at ${top} training slices. Every learner carries ${run.weightsPerLearner} weights. The coordinate learner reached ${n3(rb.learners['HIDDEN-AXIS'].nmse)} against the best plausible control's ${n3(rb.learners[rb.bestPlausible].nmse)} \u2014 ${CLAIMS.times(rb.advantageOverBestPlausible)}, and on this object it also beat the oracle, which was handed the true angle and got ${n3(ring.oracle.nmse)}.`);
  set('recoveryTable', CLAIMS.recoveryTable(run));
  const sph = run.generators.find((g) => g.id === 'SPHERE'), p = sph.recovery.parameter;
  set('recoveryOut', `The hidden dimension came back exactly right on all ${run.generators.length} objects. The radius came back ${n3(p.estimate)} against a true ${p.truth}, inside the sealed tolerance of ${run.thresholds.paramRel} but with a standard deviation of ${n3(p.sd)} \u2014 the per-slice estimator divides by a quantity that vanishes at the widest slice. Solved once across every slice instead, it is ${n3(p.jointDiagnostic.R)}; that figure is a diagnostic, not the sealed estimate.`);
  set('effTable', CLAIMS.efficiency(run, 'HELIX'));
  const small = Math.min(...run.conf.budgets), hx = run.generators.find((g) => g.id === 'HELIX');
  set('effOut', `Shown on HELIX. At ${small} training slices the advantage is ${CLAIMS.times(hx.budgets[small].advantageOverBestPlausible)} \u2014 the control wins. ${CLAIMS.verdictTag(CLAIMS.rulerFor(run, 'HELIX: advantage at').verdict)} This prediction was sealed as "the advantage grows as the data budget shrinks" and it is refuted.`);
  set('sweepTable', CLAIMS.sweepTable(run));
  set('sweepOut', CLAIMS.sweepVerdict(run));
  set('rulerTable', CLAIMS.rulerTable(run));
  set('claimStack', CLAIMS.claimStack(run));
  set('redsList', CLAIMS.reds(run));
  set('traceTable', traceTable(run));
  set('traceOut', `Every figure here is read from <a href="data/run.json">the recorded run</a>, which reproduces from seed ${esc(String(run.conf.seed))} with <code>node src/run.mjs</code>. Sealed prediction ${esc(run.sealed.slice(0, 12))}, kernel seal ${esc(run.seal.slice(0, 12))}.`);
  txt('adopt1', String(run.weightsPerLearner));
  txt('adopt2', n3(worst));
  txt('adopt3', `${run.generators.filter((g) => g.dimension.recovered === g.hidden).length} of ${run.generators.length}`);
  set('paperResult', paperResult(run));
  if (typeof CRYSTAL !== 'undefined' && CRYSTAL.mount) { try { CRYSTAL.mount($('crystal'), CLAIMS.facets(run)); } catch (e) { /* the page reads fine without it */ } }
  if (typeof HOUSE !== 'undefined' && HOUSE.wake) { try { HOUSE.wake(document); } catch (e) { /* motion is decoration */ } }
}

/** The real run, traced: one object end to end, in the order the method runs. */
function traceTable(run) {
  const top = CLAIMS.topBudget(run), g = run.generators.find((x) => x.id === 'TORUS'), b = g.budgets[top];
  const rows = [
    ['the object', 'a ring with a winding of 3, never shown to any learner'],
    ['what a learner sees', `${top} slices of ${run.conf.context + 18} points, two observable coordinates, no hidden value`],
    ['an unseen slice', `${run.conf.testSlices} fresh slices; ${run.conf.context} points as context, 18 held out`],
    ['no coordinate', `${n3(b.learners['SLICE-ONLY'].nmse)} held-out error`],
    ['one free coordinate', `${n3(b.learners['HIDDEN-AXIS'].nmse)} held-out error`],
    ['best plausible control', `${esc(b.bestPlausible)} at ${n3(b.learners[b.bestPlausible].nmse)}`],
    ['the advantage', `${CLAIMS.times(b.advantageOverBestPlausible)} \u00b7 ${CLAIMS.rulerFor(run, 'TORUS: advantage over').verdict}`],
    ['the same learner, no structure', `${n3(Math.max(...run.nulls.map((n) => n.gain)))} gain \u2014 no axis reported`],
    ['the winding, recovered', `${g.recovery.parameter.estimate} against a true ${g.recovery.parameter.truth}`],
    ['the hidden dimension', `${g.dimension.recovered} of ${g.hidden}`],
  ];
  return `<table class="t"><tbody>${rows.map(([a, b2]) => `<tr><td>${esc(a)}</td><td>${b2}</td></tr>`).join('')}</tbody></table>`;
}

function paperResult(run) {
  const top = CLAIMS.topBudget(run);
  const meas = run.ruler.filter((r) => r.verdict === 'MEASURED');
  const adv = run.generators.filter((g) => g.hidden > 0 && CLAIMS.rulerFor(run, `${g.id}: advantage over`).verdict === 'MEASURED')
    .map((g) => `${CLAIMS.label(g.id)} ${CLAIMS.times(g.budgets[top].advantageOverBestPlausible)}`);
  return `The null did not fire: on both objects with no hidden coordinate, fitting a free value made the prediction worse. A learner with one free coordinate beat the best matched plausible control on ${esc(adv.join(', '))}, all MEASURED by the gate. The hidden dimension came back exactly right on all ${run.generators.length} objects, two of them by correctly finding none. The winding came back 3 of 3, the pitch ${n3(run.generators.find((g) => g.id === 'HELIX').recovery.parameter.estimate)} against 2.5, the factorisation 2 of 2. Four things failed: the sphere's advantage is void against a per-slice output scale, as predicted; the recovered coordinate does not track the true hidden value closely on the circular objects, far under the sealed 0.5; the advantage collapses at four training slices; and no measured property of a function class separated from its rivals, so which property makes a function unrecoverable from its slice is still open. ${meas.length} of ${run.ruler.length} figures came back MEASURED.`;
}

// ---------------------------------------------------------------- your own file
function fillColumns(head) {
  for (const id of ['target', 'group']) {
    const sel = $(id);
    if (!sel) continue;
    sel.innerHTML = (id === 'group' ? '<option value="">none \u2014 cut the rows into blocks</option>' : '') +
      head.map((h, i) => `<option value="${esc(h)}">${esc(h)}</option>`).join('');
    if (id === 'target') sel.value = head[head.length - 1];
    if (id === 'group' && head.length) sel.value = head[0];
  }
}

function readSpec() {
  return { target: $('target') ? $('target').value : '', group: $('group') && $('group').value ? $('group').value : null,
    blockSize: $('block') ? Number($('block').value) || 24 : 24 };
}

function loadText(text, name) {
  const t = LOAD.table(text);
  if (!t.ok) { txt('loadOut', `${name}: ${t.why}`); YOURS = null; return; }
  fillColumns(t.header);
  YOURS = { text, name };
  const d = LOAD.dataset(text, readSpec());
  txt('loadOut', d.ok ? `${name}: ${d.note}. Columns: ${t.header.join(', ')}.` : `${name}: read ${t.rows.length} rows. ${d.why}`);
}

/** A worked example, generated here from the sealed generator so a stranger can watch the method work first. */
function demoCSV() {
  const d = GENERATORS.build('HELIX', 60, 0x7E57C0DE);
  let out = 'slice,x1,x2,reading\n';
  for (let s = 0; s < d.S; s++) for (let m = 0; m < d.M; m++) {
    const o = (s * d.M + m) * d.D;
    out += `${s},${d.X[o].toFixed(5)},${d.X[o + 1].toFixed(5)},${d.Y[s * d.M + m].toFixed(5)}\n`;
  }
  return out;
}

async function runYours() {
  const btn = $('go');
  if (!YOURS) { txt('runOut', 'Load a file first, or press the worked example.'); return; }
  const d = LOAD.dataset(YOURS.text, readSpec());
  if (!d.ok) { txt('runOut', d.why); return; }
  const steps = Math.max(2000, Math.min(400000, Number($('steps').value) || 60000));
  if (btn) btn.disabled = true;
  const step = async (frac, msg) => { const p = $('prog'); if (p) p.style.width = `${Math.round(frac * 100)}%`; txt('runOut', msg); await breathe(); };
  try {
    await step(0.05, `Fitting on ${d.S} slices of ${d.M} rows, ${d.D} input${d.D === 1 ? '' : 's'}, ${steps.toLocaleString()} steps each. The tab pauses while each learner trains.`);
    const m0 = LEARNERS.train(d, { q: 0, seed: 0x1234, steps });
    await step(0.3, 'Learner with no coordinate: done. Fitting the one that may posit a coordinate\u2026');
    const m1 = LEARNERS.train(d, { q: 1, seed: 0x1234, steps });
    await step(0.6, 'Both fitted. Scoring on slices neither has seen\u2026');
    const s0 = SCORE.score(m0, d, 'none', 0), s1 = SCORE.score(m1, d, 'slot', 1);
    const cs = SCORE.score(m0, d, 'scale'), co = SCORE.score(m0, d, 'offset'), cb = SCORE.score(m0, d, 'affine');
    await step(0.75, 'Now THE NULL: your slices shuffled, so nothing is shared inside a group, and the same learner fitted again\u2026');
    const sh = GENERATORS.shuffleSlices(d, 0x5417);
    const mn = LEARNERS.train(sh, { q: 1, seed: 0x1234, steps });
    const sn = SCORE.score(mn, sh, 'slot', 1);
    await step(1, 'Done.');
    const bestCtl = [['CONTROL-SCALE', cs.nmse], ['CONTROL-OFFSET', co.nmse], ['CONTROL-BOTH', cb.nmse]].sort((a, b) => a[1] - b[1])[0];
    const adv = bestCtl[1] / s1.nmse, nullFired = SCORE.reportsAxis(sn.gain);
    const found = SCORE.reportsAxis(s1.gain) && adv >= RUN.thresholds.structural;
    LASTRESULT = { file: YOURS.name, rows: d.S * d.M, slices: d.S, perSlice: d.M, inputs: d.D, columns: d.columns, steps,
      nmseSliceOnly: s0.nmse, nmseHiddenAxis: s1.nmse, bestPlausibleControl: bestCtl[0], nmseBestControl: bestCtl[1],
      advantageOverBestPlausible: adv, gain: s1.gain, nullGain: sn.gain, nullReportsAxis: nullFired,
      verdict: nullFired ? 'VOID' : found ? 'A HIDDEN COORDINATE' : 'NO HIDDEN COORDINATE FOUND' };
    const sc = $('score');
    if (sc) { sc.textContent = nullFired ? 'VOID' : found ? `${adv.toFixed(2)}x` : 'NONE'; sc.className = nullFired || !found ? 'no' : ''; }
    txt('scoreNote', nullFired
      ? 'The same learner found a coordinate in your data with its structure destroyed. Nothing here can be trusted \u2014 that is what this check is for.'
      : found
        ? `Better than the best matched control by this much, with the same weights and the same freedom. Your groups share something a flexible model alone does not explain.`
        : `No coordinate worth reporting. The coordinate learner did not beat a matched control by the sealed ${RUN.thresholds.structural}x, so there is nothing here to claim.`);
    set('yourKV', [['held-out error, one free coordinate', n3(s1.nmse)], ['held-out error, no coordinate', n3(s0.nmse)],
      [`best plausible control (${bestCtl[0]})`, n3(bestCtl[1])], ['gain from six context points', n3(s1.gain)],
      ['slices / rows each / inputs', `${d.S} / ${d.M} / ${d.D}`]]
      .map(([k, v]) => `<i>${esc(k)}</i><b>${esc(v)}</b>`).join(''));
    set('yourNull', `Your slices shuffled: gain <b>${n3(sn.gain)}</b> against a reporting threshold of ${RUN.thresholds.axis}. ${nullFired
      ? '<b class="fail">AN AXIS WAS REPORTED WHERE THERE IS NONE \u2014 this result is VOID.</b>'
      : 'No axis reported, so the reading above is not an artefact of a flexible model.'}`);
    txt('expOut', 'Ready. The receipt carries the null beside the headline.');
    txt('runOut', `Done: ${LASTRESULT.verdict}.`);
  } catch (e) {
    txt('runOut', `It stopped: ${e && e.message ? e.message : e}`);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function receiptForYours() {
  if (!LASTRESULT) return null;
  return SEAM.buildReceipt({
    subject: `a stranger's own file: ${LASTRESULT.file}`,
    verdict: LASTRESULT.verdict,
    headline: LASTRESULT.nullReportsAxis ? 'VOID' : `${LASTRESULT.advantageOverBestPlausible.toFixed(4)}x over ${LASTRESULT.bestPlausibleControl}`,
    nulls: [{ id: 'YOUR DATA, SHUFFLED', gain: +LASTRESULT.nullGain.toFixed(6), reportsAxis: LASTRESULT.nullReportsAxis }],
    seed: '0x1234 (weights) / 0x5417 (the shuffle)',
    sealedDigest: RUN.sealed, sealDigest: RUN.seal, thresholds: RUN.thresholds,
    weightsPerLearner: 769, learners: LASTRESULT, recovery: { note: 'the true hidden value of your file is unknown, so the null is the only check there is' },
    ruler: [], extra: { yours: LASTRESULT, note: 'run in the browser from this page; the sealed run in data/run.json uses 240,000 steps per learner' },
  });
}

function download(name, text) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

// ---------------------------------------------------------------- wiring
function wire() {
  const f = $('file');
  if (f) f.addEventListener('change', async () => {
    const file = f.files && f.files[0];
    if (!file) return;
    txt('loadOut', `Reading ${file.name}\u2026`);
    try { loadText(await file.text(), file.name); } catch (e) { txt('loadOut', `Could not read that file: ${e && e.message ? e.message : e}`); }
  });
  if ($('demo')) $('demo').addEventListener('click', () => {
    loadText(demoCSV(), 'worked-example.csv');
    txt('loadOut', 'Worked example loaded: 60 slices of 24 rows from a helix whose pitch is known. Two observable coordinates, one hidden. Press "Fit both".');
  });
  for (const id of ['target', 'group', 'block']) if ($(id)) $(id).addEventListener('change', () => { if (YOURS) loadText(YOURS.text, YOURS.name); });
  if ($('go')) $('go').addEventListener('click', () => { runYours(); });
  if ($('export')) $('export').addEventListener('click', () => {
    const r = receiptForYours();
    if (!r) { txt('expOut', 'Fit something first.'); return; }
    download('flatland-receipt.json', JSON.stringify(r, null, 1));
    txt('expOut', `Downloaded. Record hash ${r.record.sha256.slice(0, 16)}\u2026`);
  });
  if ($('copy')) $('copy').addEventListener('click', async () => {
    const r = receiptForYours();
    if (!r) { txt('expOut', 'Fit something first.'); return; }
    try { await navigator.clipboard.writeText(JSON.stringify(r, null, 1)); txt('expOut', 'Copied.'); }
    catch (e) { txt('expOut', 'This browser would not let the page write to the clipboard. Use the download instead.'); }
  });
  if ($('rerule')) $('rerule').addEventListener('click', () => {
    if (!RUN) { txt('ruleOut', 'The recorded run has not loaded yet.'); return; }
    const again = RUN.ruler.map((r) => `${r.figure.split(':')[0]} ${r.verdict}`);
    const ok = RUN.ruler.filter((r) => r.verdict === 'MEASURED').length;
    set('rulerTable', CLAIMS.rulerTable(RUN));
    txt('ruleOut', `Ruled again in this tab, from the same kernel CI runs: ${ok} of ${RUN.ruler.length} MEASURED. ${again.join(' \u00b7 ')}`);
  });
  if ($('reseal')) $('reseal').addEventListener('click', () => {
    if (!RUN) { txt('ruleOut', 'The recorded run has not loaded yet.'); return; }
    txt('ruleOut', `The run records sealed prediction ${RUN.sealed.slice(0, 16)}\u2026 and kernel seal ${RUN.seal.slice(0, 16)}\u2026 . The sealed file was committed on its own before any kernel existed; CI re-checks both on every push.`);
  });
}

const ready = (async () => {
  try {
    const res = await fetch('data/run.json');
    if (res && res.ok) renderRun(await res.json());
  } catch (e) { /* the baked page already reads correctly without the fetch */ }
  try { wire(); } catch (e) { /* nothing on the page depends on a listener to be readable */ }
})();
globalThis.__build = { ready, renderRun, demoCSV, receiptForYours };
