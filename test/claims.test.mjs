import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import CLAIMS, { verdicts, label, headline, receipts, nullTable, learnerTable, efficiency, recoveryTable,
         sweepTable, sweepVerdict, rulerTable, claimStack, reds, facets, facetLine, rulerFor, verdictTag, times, topBudget } from '../src/claims.mjs';
import { rule, VERDICTS } from '../vendor/ruler/kernel.mjs';

const run = JSON.parse(readFileSync(new URL('../data/run.json', import.meta.url), 'utf8'));

test('THE BIRTH CHECK: a run whose null fired is unverified, whatever else it did', () => {
  const good = verdicts(run);
  assert.ok(good.length >= 4);
  assert.equal(good.find((v) => v.id === 'null-held').pass, true, 'this round\'s null did fire after all');
  const fired = JSON.parse(JSON.stringify(run));
  fired.nulls[0].gain = run.thresholds.axis + 0.01;
  assert.equal(verdicts(fired).find((v) => v.id === 'null-held').pass, false, 'a fired null passed the check');
  const atThreshold = JSON.parse(JSON.stringify(run));
  atThreshold.nulls[0].gain = run.thresholds.axis;
  assert.equal(verdicts(atThreshold).find((v) => v.id === 'null-held').pass, false, 'the threshold itself must count as fired');
});

test('anything that is not a run is refused rather than scored', () => {
  for (const bad of [null, undefined, 'x', 42, [], [1, 2], {}, { generators: [] }, { generators: [{}], nulls: [{}] },
                     { generators: [{ hidden: 1, dimension: { recovered: 1 } }], nulls: [{ gain: 'x' }], thresholds: { axis: 1.1 } }]) {
    const v = verdicts(bad);
    assert.ok(v.some((x) => x.pass === null), `${JSON.stringify(bad)} was scored instead of refused`);
  }
});

test('every weight count in the recorded run is the same number', () => {
  assert.equal(verdicts(run).find((v) => v.id === 'weights-matched').pass, true);
  const S = topBudget(run);
  for (const g of run.generators) for (const [id, l] of Object.entries(g.budgets[S].learners)) {
    assert.equal(l.weights, run.weightsPerLearner, `${g.id}/${id} carries ${l.weights} weights`);
  }
});

test('the page never types a number: every figure it shows is in the record', () => {
  const html = [headline(run), receipts(run), nullTable(run), learnerTable(run, 'TORUS'), efficiency(run, 'HELIX'),
    recoveryTable(run), sweepTable(run), sweepVerdict(run), rulerTable(run), claimStack(run), reds(run), facetLine(run)].join(' ');
  assert.ok(html.length > 2000);
  assert.ok(html.includes(String(run.weightsPerLearner)), 'the weight count is not on the page');
  assert.ok(!/undefined|NaN|\[object/.test(html), 'the page renders undefined, NaN or an object');
  // the nulls' own gains must appear, to the figures the record holds
  for (const n of run.nulls) assert.ok(html.includes(n.gain.toFixed(2)) || html.includes(n.gain.toFixed(3)), `the gain on ${n.id} is not shown`);
});

test('the private word never reaches a public surface, and the label says which generator it is', () => {
  assert.equal(label('TORUS'), 'RING');
  const html = [headline(run), receipts(run), nullTable(run), learnerTable(run, 'TORUS'), recoveryTable(run),
    claimStack(run), reds(run), sweepVerdict(run), rulerTable(run), facetLine(run)].join(' ');
  assert.ok(!/\btorus\b/i.test(html), 'the reserved word reached the page');
  assert.ok(html.includes('RING'), 'the generator is not labelled at all');
});

test('a figure the gate did not pass is shown WITH its verdict and is never called a finding', () => {
  const sphere = rulerFor(run, 'SPHERE: advantage over');
  assert.notEqual(sphere.verdict, 'NOT RULED', 'the sphere figure was never ruled');
  assert.ok(VERDICTS.includes(sphere.verdict));
  const table = rulerTable(run);
  for (const r of run.ruler) assert.ok(table.includes(r.verdict), `${r.figure} is shown without its verdict`);
  // the headline may only name a figure that came back MEASURED
  const h = headline(run);
  const named = run.generators.filter((g) => h.includes(label(g.id)));
  for (const g of named) assert.equal(rulerFor(run, `${g.id}: advantage over`).verdict, 'MEASURED', `${g.id} is in the headline without a MEASURED verdict`);
});

test('a refuted prediction stays refuted on the page, in gold', () => {
  const stack = claimStack(run);
  assert.ok(stack.includes('refuted'), 'nothing on the claim stack is marked refuted');
  assert.ok((stack.match(/srow gold/g) || []).length >= 3, 'fewer than three predictions are shown as refuted');
  assert.ok(reds(run).includes('Named cause'), 'a red is carried without a named cause');
  assert.ok(reds(run).includes('next round owes'), 'a red is carried without the fix it is owed');
});

test('the crystal lights a face per claim, and a failed claim is not lit as a pass', () => {
  const f = facets(run);
  assert.ok(f.length >= 16);
  assert.ok(f.every((x) => x.name && (x.state === 'pass' || x.state === 'fail')));
  assert.ok(f.some((x) => x.state === 'fail'), 'every face is lit as a pass, which this round is not');
  for (const n of run.nulls) assert.equal(f.find((x) => x.name.startsWith(label(n.id))).state, n.reportsAxis ? 'fail' : 'pass');
});

test('every helper is total: a hostile or empty run yields text, never a throw', () => {
  for (const bad of [null, {}, { generators: [], nulls: [], ruler: [], thresholds: {}, conf: {} }, { generators: [{ id: 'X' }] }]) {
    for (const fn of [headline, receipts, nullTable, recoveryTable, sweepTable, sweepVerdict, rulerTable, claimStack, reds, facetLine]) {
      const out = fn(bad === null ? {} : bad);
      assert.equal(typeof out, 'string', `${fn.name} returned something that is not text`);
    }
    assert.equal(typeof learnerTable(bad === null ? {} : bad, 'NOPE'), 'string');
    assert.equal(typeof efficiency(bad === null ? {} : bad, 'NOPE'), 'string');
  }
  assert.equal(times(undefined), '\u2014');
  assert.equal(label(undefined), '');
});

test('the measurement gate is the pinned copy, and it still rules the way this build reads it', () => {
  const pin = JSON.parse(readFileSync(new URL('../vendor/ruler/SOURCE.json', import.meta.url), 'utf8'));
  const got = createHash('sha256').update(readFileSync(new URL('../vendor/ruler/kernel.mjs', import.meta.url))).digest('hex');
  assert.equal(got, pin.sha256, 'the vendored measurement gate is not the pinned copy');
  // a figure with nothing fed to it must NOT come back MEASURED
  assert.equal(rule({}).verdict, 'INSUFFICIENT-EVIDENCE');
  // and one that cannot beat a plausible control must come back VOID
  assert.equal(rule({ measured: 1, controls: [{ name: 'c', score: 1, plausible: true }], minRatio: 1.25 }).verdict, 'VOID');
});

test('the default export carries every helper the page uses', () => {
  for (const k of ['verdicts', 'label', 'headline', 'receipts', 'nullTable', 'learnerTable', 'efficiency', 'recoveryTable',
                   'sweepTable', 'sweepVerdict', 'rulerTable', 'claimStack', 'reds', 'facets', 'facetLine', 'rulerFor', 'verdictTag', 'times', 'topBudget']) {
    assert.equal(typeof CLAIMS[k], 'function', `${k} is missing from the default export`);
  }
});

/**
 * THE SNAPSHOT. claims.mjs is a pure rendering of one fixed record, so what it renders is checkable to the byte. Any
 * change to a number, a threshold, a label, a class name or a guard moves one of these hashes. Regenerate only when the
 * record itself changes, and say so: a snapshot quietly re-taken is a test that has stopped testing.
 */
test('every renderer produces exactly what it produced for this record', () => {
  const snap = JSON.parse(readFileSync(new URL('./fixtures/claims.snapshot.json', import.meta.url), 'utf8'));
  const sha = (s) => createHash('sha256').update(String(s)).digest('hex');
  const calls = {
    headline: [run], receipts: [run], nullTable: [run], recoveryTable: [run], sweepTable: [run], sweepVerdict: [run],
    rulerTable: [run], claimStack: [run], reds: [run], facetLine: [run],
    'learnerTable:TORUS': [run, 'TORUS'], 'learnerTable:SPHERE': [run, 'SPHERE'], 'learnerTable:PRODUCT': [run, 'PRODUCT'],
    'efficiency:HELIX': [run, 'HELIX'], 'efficiency:TORUS': [run, 'TORUS'],
  };
  const fns = { headline, receipts, nullTable, recoveryTable, sweepTable, sweepVerdict, rulerTable, claimStack, reds, facetLine, learnerTable, efficiency };
  for (const [key, args] of Object.entries(calls)) {
    const got = fns[key.split(':')[0]](...args);
    assert.ok(snap[key], `${key} is not in the snapshot`);
    assert.equal(String(got).length, snap[key].length, `${key} changed length: ${String(got).length} against ${snap[key].length}`);
    assert.equal(sha(got), snap[key].sha256, `${key} renders differently from the recorded snapshot`);
  }
  assert.equal(sha(JSON.stringify(facets(run))), snap.facets.sha256, 'the crystal faces changed');
  assert.equal(facets(run).length, snap.facets.length);
  assert.equal(sha(JSON.stringify(verdicts(run))), snap.verdicts.sha256, 'the birth check changed');
  assert.equal(verdicts(run).length, snap.verdicts.length);
});

test('the number format is the one the page reads: three bands, and a dash for what is not a number', () => {
  assert.equal(times(1234.5), '1235x');          // at a hundred and over, no decimals
  assert.equal(times(100), '100x');
  assert.equal(times(99.994), '100.0x');         // under a hundred, one decimal
  assert.equal(times(10), '10.0x');
  assert.equal(times(9.994), '9.99x');           // under ten and at least one, two decimals
  assert.equal(times(1), '1.00x');
  assert.equal(times(0.9994), '0.999x');         // under one, three decimals
  assert.equal(times(0), '0.000x');
  for (const bad of [NaN, Infinity, -Infinity, null, undefined, 'x', {}, []]) assert.equal(times(bad), '\u2014', `${JSON.stringify(bad)} rendered as a number`);
});

test('a verdict is coloured by what it is, and an unknown one is not coloured as a pass', () => {
  assert.ok(verdictTag('MEASURED').includes('verdict ok'));
  for (const v of ['VOID', 'IDENTITY']) assert.ok(verdictTag(v).includes('verdict no'), `${v} is not shown as a failure`);
  for (const v of ['RULER-FAULT', 'INSUFFICIENT-EVIDENCE', 'NOT RULED', 'anything else']) {
    assert.ok(verdictTag(v).includes('verdict pend'), `${v} is coloured as something it is not`);
    assert.ok(!verdictTag(v).includes('verdict ok'), `${v} is coloured as a pass`);
  }
});

/**
 * THE GUARDS, PINNED. Every renderer is also run on a run with one piece missing, and what it produces is pinned. A
 * guard that stops guarding changes one of these, and a guard that never changes any of them is dead defensiveness and
 * belongs out of the file rather than in a baseline.
 */
test('a run with one piece missing renders exactly what it rendered before, for every piece', () => {
  const snap = JSON.parse(readFileSync(new URL('./fixtures/claims.snapshot.json', import.meta.url), 'utf8'));
  const sha = (s) => createHash('sha256').update(String(s)).digest('hex');
  const broken = {
    empty: {},
    noGens: { nulls: run.nulls, thresholds: run.thresholds, conf: run.conf, ruler: run.ruler },
    noNulls: { generators: run.generators, thresholds: run.thresholds, conf: run.conf, ruler: run.ruler },
    noConf: { generators: run.generators, nulls: run.nulls, thresholds: run.thresholds, ruler: run.ruler },
    noRuler: { generators: run.generators, nulls: run.nulls, thresholds: run.thresholds, conf: run.conf },
    noSweep: { ...run, sweep: {} },
    noBudgets: { ...run, conf: { ...run.conf, budgets: [] } },
    gensOnly: { generators: [{ id: 'SPHERE', hidden: 1 }] },
    nullsOnly: { nulls: [{ id: 'FLAT', gain: 0.8, reportsAxis: false }] },
    // a number that is not a number must render as a dash, never as the letters N-a-N
    notNumbers: { ...run, generators: run.generators.map((g) => ({ ...g, recovery: { ...g.recovery, spearmanSigned: NaN, binnedR2: Infinity,
      parameter: g.recovery.parameter ? { ...g.recovery.parameter, estimate: NaN, relError: NaN } : null } })) },
    // a generator with no dimension reading at all, alongside real nulls, so the dimension check is reached
    noDimension: { ...run, generators: run.generators.map((g, i) => (i === 0 ? { id: g.id, hidden: g.hidden, budgets: g.budgets, recovery: g.recovery, recoverTarget: g.recoverTarget } : g)) },
    // every figure MEASURED, and none of them: the two ends the birth check's last clause separates
    allMeasured: { ...run, ruler: run.ruler.map((r) => ({ ...r, verdict: 'MEASURED' })) },
    noneMeasured: { ...run, ruler: run.ruler.map((r) => ({ ...r, verdict: 'VOID' })) },
    // thresholds met EXACTLY, where a boundary comparison decides which colour a cell takes
    exactly: { ...run, sweep: { ...run.sweep, classes: (run.sweep.classes || []).map((c) => ({ ...c, binnedR2: 0.5 })) },
      generators: run.generators.map((g) => ({ ...g, budgets: Object.fromEntries(Object.entries(g.budgets || {}).map(([k, b]) => [k, { ...b, advantageOverBestPlausible: run.thresholds.structural }])) })) },
    // a sweep whose classes are there but carry no readings
    // a ruling that failed nothing, so the reason has to come from what the gate SAYS rather than from a failure
    rulingSaysOnly: { ...run, ruler: run.ruler.map((r) => (r.figure.startsWith('the property') ? { ...r, failed: [], says: 'it could not tell its claim from a rival' } : r)) },
    // and one that carries neither: the page still has to render a sentence
    rulingBare: { ...run, ruler: run.ruler.map((r) => (r.figure.startsWith('the property') ? { figure: r.figure, verdict: r.verdict, value: r.value, band: r.band, kappa: r.kappa, held: r.held } : r)) },
    sweepNoReadings: { ...run, sweep: { ...run.sweep, classes: [{ id: 'X' }, { id: 'Y' }] } },
  };
  const fns = { headline, receipts, nullTable, recoveryTable, sweepTable, sweepVerdict, rulerTable, claimStack, reds, facetLine };
  for (const [key, r] of Object.entries(broken)) {
    const want = snap.broken[key];
    assert.ok(want, `${key} is not in the snapshot`);
    for (const [name, fn] of Object.entries(fns)) {
      const got = fn(r);
      assert.equal(typeof got, 'string', `${key}/${name} returned something that is not text`);
      assert.equal(sha(got), want[name], `${key}/${name} renders differently from the recorded snapshot`);
    }
    // and nothing a visitor can read ever says NaN, Infinity or undefined, whatever is missing from the record
    for (const [name, fn] of Object.entries({ ...fns, learnerTable: (x) => learnerTable(x, 'TORUS'), efficiency: (x) => efficiency(x, 'HELIX') })) {
      assert.ok(!/\bNaN\b|Infinity|undefined/.test(fn(r)), `${key}/${name} shows a number that is not a number`);
    }
    assert.equal(sha(learnerTable(r, 'TORUS')), want.learnerTable, `${key}/learnerTable changed`);
    assert.equal(sha(efficiency(r, 'HELIX')), want.efficiency, `${key}/efficiency changed`);
    assert.equal(sha(JSON.stringify(facets(r))), want.facets, `${key}/facets changed`);
    assert.equal(sha(JSON.stringify(verdicts(r))), want.verdicts, `${key}/verdicts changed`);
  }
});

test('each guard in the birth check is reached on its own, not only together with the others', () => {
  // one input per clause, so a clause that stops working shows up by itself
  const ok = { generators: [{ hidden: 1, dimension: { recovered: 1 }, budgets: {} }], nulls: [{ gain: 0.8 }], thresholds: { axis: 1.1 }, ruler: [] };
  assert.ok(verdicts(ok).every((v) => v.pass !== null), 'a well formed minimal run was refused');
  const cases = [
    ['no generators at all', { ...ok, generators: null }],
    ['generators that are not a list', { ...ok, generators: { a: 1 } }],
    ['no nulls at all', { ...ok, nulls: null }],
    ['nulls that are not a list', { ...ok, nulls: 'FLAT' }],
    ['no thresholds', { ...ok, thresholds: null }],
    ['a threshold that is not a number', { ...ok, thresholds: { axis: 'high' } }],
    ['an empty generator list', { ...ok, generators: [] }],
    ['an empty null list', { ...ok, nulls: [] }],
    ['a generator with no hidden count', { ...ok, generators: [{ dimension: { recovered: 1 } }] }],
    ['a generator with no dimension reading', { ...ok, generators: [{ hidden: 1 }] }],
    ['a generator whose dimension is not a number', { ...ok, generators: [{ hidden: 1, dimension: { recovered: 'one' } }] }],
    ['a null whose gain is not a number', { ...ok, nulls: [{ gain: null }] }],
  ];
  for (const [what, input] of cases) {
    const v = verdicts(input);
    assert.ok(v.some((x) => x.pass === null), `${what} was scored instead of refused`);
    assert.equal(v.length, 1, `${what} produced more than the single refusal`);
    assert.equal(v[0].id, 'is-a-run');
  }
});
