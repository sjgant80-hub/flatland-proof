import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { build, GENERATORS } from '../kernel/generators.mjs';
import { train } from '../kernel/learners.mjs';
import { score, spearman } from '../kernel/score.mjs';
import { prng, gauss, permutation } from '../kernel/rng.mjs';

const run = JSON.parse(readFileSync(new URL('../data/run.json', import.meta.url), 'utf8'));
const seal = JSON.parse(readFileSync(new URL('../SEAL.json', import.meta.url), 'utf8'));
const near = (a, b, tol) => assert.ok(Math.abs(a - b) <= tol, `${a} is not ${b} within ${tol}`);

test('the deterministic core is pinned, so a mutant anywhere under it changes a number here', () => {
  const r = prng(1);
  near(r(), 0.6270739405881613, 1e-15);
  near(r(), 0.002735721180215478, 1e-15);
  const g = prng(7);
  near(gauss(g), 2.759372987028844, 1e-12);
  assert.deepEqual([...permutation(8, 7)], [4, 6, 1, 2, 3, 5, 7, 0]);
  near(spearman([1, 2, 3, 4, 5], [2, 3, 5, 7, 11]), 1, 1e-12);
  near(spearman([1, 2, 3, 4, 5], [11, 7, 5, 3, 2]), -1, 1e-12);
});

test('the recorded run names the sealed prediction and the kernel seal, and both still hash to that', () => {
  const sealedNow = createHash('sha256').update(readFileSync(new URL('../SEALED.md', import.meta.url))).digest('hex');
  assert.equal(run.sealed, sealedNow, 'SEALED.md has changed since the run that recorded it');
  assert.equal(run.sealed, seal.files['SEALED.md'], 'the seal and the run disagree about the sealed prediction');
  assert.equal(run.seal, createHash('sha256').update(readFileSync(new URL('../SEAL.json', import.meta.url))).digest('hex'), 'SEAL.json has changed since the run');
});

test('the thresholds in the run are the ones written in the sealed file, to the character', () => {
  const md = readFileSync(new URL('../SEALED.md', import.meta.url), 'utf8');
  for (const [k, v] of Object.entries(run.thresholds)) {
    // the sealed file writes 0.50 where the number is 0.5: a trailing zero is the same threshold
    const forms = [`**${v}**`, `**${v.toFixed(2)}**`, `**${v.toFixed(1)}**`];
    assert.ok(forms.some((f) => md.includes(f)), `the sealed file does not name the ${k} threshold of ${v}`);
  }
  assert.ok(md.includes('If HIDDEN-AXIS reports an axis on FLAT or on SHUFFLED data, the result is VOID'), 'the kill condition is not in the sealed file in its own words');
  assert.equal(run.killCondition.startsWith('If HIDDEN-AXIS reports an axis'), true);
});

test('every generator the seal names is in the run, and nothing else is', () => {
  assert.deepEqual(run.generators.map((g) => g.id).sort(), GENERATORS.map((g) => g.id).sort());
  const md = readFileSync(new URL('../SEALED.md', import.meta.url), 'utf8');
  for (const g of GENERATORS) assert.ok(md.includes(`\`${g.id}\``), `${g.id} is in the run but not in the seal`);
});

/**
 * REPRODUCTION, and the honest limit on it - MEASURED, not assumed.
 *
 * Every draw, every pass order and every schedule here is fixed by the seed, so the same machine gives the same bits
 * every time, and the short-run pins in test/learners.test.mjs hold to twelve decimal places ON A STRANGER'S RUNNER
 * too: the arithmetic itself is identical and what differs is accumulation.
 *
 * Across machines the LONG runs drift. `Math.tanh`, `Math.cos`, `Math.exp` and `Math.log` are not required by the
 * language to be correctly rounded, and no JavaScript engine rounds them all correctly, so two engines can differ in
 * the last bit. Over 240,000 Adam steps that compounds. The first cross-platform run of this test measured it: at the
 * FOUR-slice budget, where the network is barely trained and the error surface is nearly flat, the held-out error came
 * back 2.49% from the recorded value, the gain 6.89% and the slice-only error 5.06%. That is this round's red R5, and
 * it is on the page with its named cause.
 *
 * So the bound below is set FROM that measurement rather than under it, both budgets are printed every run, and the
 * assertion that matters is on the ADVANTAGE - the ratio the whole result rests on - at the full budget, where the
 * minimum is sharp. Nothing sealed was widened: the seal fixes no reproduction tolerance, and this one was introduced
 * today, measured today, and is stated as what it is.
 */
export const REPRO_TOL = 0.10;
test('REPRODUCTION: a learner re-run from the seed gives the recorded numbers again, within the measured drift', () => {
  const rel = (a, b) => (b === 0 ? Math.abs(a) : Math.abs(a - b) / Math.abs(b));
  const g = run.generators.find((x) => x.id === 'SPHERE');
  const te = build('SPHERE', run.conf.testSlices, run.conf.testSeed);
  const seen = {};
  for (const S of [Math.min(...run.conf.budgets), run.conf.budgets[0]]) {
    const tr = build('SPHERE', S, run.conf.trainSeed);
    const m1 = train(tr, { q: 1, seed: run.conf.weightSeed, steps: run.conf.steps });
    const m0 = train(tr, { q: 0, seed: run.conf.weightSeed, steps: run.conf.steps });
    const got1 = score(m1, te, 'slot', 1), got0 = score(m0, te, 'none', 0).nmse;
    const want = g.budgets[S].learners, want1 = want['HIDDEN-AXIS'], want0 = want['SLICE-ONLY'].nmse;
    seen[S] = { nmse: rel(got1.nmse, want1.nmse), gain: rel(got1.gain, want1.gain), sliceOnly: rel(got0, want0),
      advantage: rel(got0 / got1.nmse, want0 / want1.nmse) };
    console.log(`  drift at ${S} training slices, ${run.conf.steps} steps: nmse ${seen[S].nmse.toExponential(2)}, gain ${seen[S].gain.toExponential(2)}, slice-only ${seen[S].sliceOnly.toExponential(2)}, ADVANTAGE ${seen[S].advantage.toExponential(2)}`);
  }
  const full = run.conf.budgets[0];
  // what the result rests on: the advantage at the budget the page reports, where the minimum is sharp
  assert.ok(seen[full].advantage <= REPRO_TOL, `the advantage at ${full} slices came back ${(seen[full].advantage * 100).toFixed(2)}% from the recorded value, over the stated ${REPRO_TOL * 100}%`);
  assert.ok(seen[full].nmse <= REPRO_TOL, `the held-out error at ${full} slices came back ${(seen[full].nmse * 100).toFixed(2)}% from the recorded value`);
  // and the smallest budget, which is the noisiest and whose drift is this round's red
  for (const [k, v] of Object.entries(seen[Math.min(...run.conf.budgets)])) {
    assert.ok(v <= REPRO_TOL, `${k} at the smallest budget came back ${(v * 100).toFixed(2)}%, over the stated ${REPRO_TOL * 100}%`);
  }
});

test('the run carries its own kill condition and reports the verdict it implies', () => {
  const fired = run.nulls.filter((n) => n.reportsAxis);
  assert.equal(run.verdict, fired.length ? 'VOID' : 'STANDS');
  for (const n of run.nulls) assert.equal(n.reportsAxis, n.gain >= run.thresholds.axis, `${n.id}'s axis flag disagrees with its own gain`);
});
