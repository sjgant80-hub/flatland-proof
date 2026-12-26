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
 * REPRODUCTION, and the honest limit on it. Every draw, every pass order and every schedule here is fixed by the seed,
 * so the same machine gives the same bits every time - the short-run pins in test/learners.test.mjs hold to twelve
 * decimal places, and they hold on a stranger's runner too, which says the arithmetic itself is identical.
 *
 * Across platforms the LONG runs drift. `Math.tanh`, `Math.cos`, `Math.exp` and `Math.log` are not required by the
 * language to be correctly rounded, and no JavaScript engine rounds them all correctly; two engines may differ in the
 * last bit. Over 240,000 Adam steps that difference compounds. So this test asserts the recorded numbers come back
 * within a stated relative tolerance and PRINTS the difference it actually saw, so the size of the drift is on the
 * record rather than hidden behind a pass. The sealed advantages are ratios of order ten to thirty; a drift of this
 * size does not reach them, and the page says so in its own limits.
 */
export const REPRO_TOL = 0.05;
test('REPRODUCTION: a learner re-run from the seed gives the recorded number again', () => {
  // the smallest budget, so the test is quick; it is the same code path at every budget
  const S = Math.min(...run.conf.budgets);
  const g = run.generators.find((x) => x.id === 'SPHERE');
  const tr = build('SPHERE', S, run.conf.trainSeed), te = build('SPHERE', run.conf.testSlices, run.conf.testSeed);
  const m1 = train(tr, { q: 1, seed: run.conf.weightSeed, steps: run.conf.steps });
  const got = score(m1, te, 'slot', 1);
  const want = g.budgets[S].learners['HIDDEN-AXIS'];
  const rel = (a, b) => (b === 0 ? Math.abs(a) : Math.abs(a - b) / Math.abs(b));
  const m0 = train(tr, { q: 0, seed: run.conf.weightSeed, steps: run.conf.steps });
  const got0 = score(m0, te, 'none', 0).nmse, want0 = g.budgets[S].learners['SLICE-ONLY'].nmse;
  const seen = { nmse: rel(got.nmse, want.nmse), gain: rel(got.gain, want.gain), sliceOnly: rel(got0, want0) };
  console.log(`  reproduction drift at ${run.conf.steps} steps: nmse ${seen.nmse.toExponential(2)}, gain ${seen.gain.toExponential(2)}, slice-only ${seen.sliceOnly.toExponential(2)} (tolerance ${REPRO_TOL})`);
  for (const [k, v] of Object.entries(seen)) {
    assert.ok(v <= REPRO_TOL, `${k} came back ${(v * 100).toFixed(2)}% from the recorded value, over the stated ${(REPRO_TOL * 100)}%`);
  }
  // and the ADVANTAGE, which is what the result rests on, is unmoved by a drift of that size
  assert.ok(rel(got0 / got.nmse, want0 / want.nmse) <= REPRO_TOL * 2, 'the advantage itself did not reproduce');
});

test('the run carries its own kill condition and reports the verdict it implies', () => {
  const fired = run.nulls.filter((n) => n.reportsAxis);
  assert.equal(run.verdict, fired.length ? 'VOID' : 'STANDS');
  for (const n of run.nulls) assert.equal(n.reportsAxis, n.gain >= run.thresholds.axis, `${n.id}'s axis flag disagrees with its own gain`);
});
