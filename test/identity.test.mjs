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

test('REPRODUCTION: a learner re-run from the seed gives the recorded number again', () => {
  // the smallest budget, so the test is quick; it is the same code path at every budget
  const S = Math.min(...run.conf.budgets);
  const g = run.generators.find((x) => x.id === 'SPHERE');
  const tr = build('SPHERE', S, run.conf.trainSeed), te = build('SPHERE', run.conf.testSlices, run.conf.testSeed);
  const m1 = train(tr, { q: 1, seed: run.conf.weightSeed, steps: run.conf.steps });
  const got = score(m1, te, 'slot', 1);
  const want = g.budgets[S].learners['HIDDEN-AXIS'];
  near(got.nmse, want.nmse, 1e-6);
  near(got.gain, want.gain, 1e-5);
  const m0 = train(tr, { q: 0, seed: run.conf.weightSeed, steps: run.conf.steps });
  near(score(m0, te, 'none', 0).nmse, g.budgets[S].learners['SLICE-ONLY'].nmse, 1e-6);
});

test('the run carries its own kill condition and reports the verdict it implies', () => {
  const fired = run.nulls.filter((n) => n.reportsAxis);
  assert.equal(run.verdict, fired.length ? 'VOID' : 'STANDS');
  for (const n of run.nulls) assert.equal(n.reportsAxis, n.gain >= run.thresholds.axis, `${n.id}'s axis flag disagrees with its own gain`);
});
