import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { identityJSON, sha256Hex, canonical, buildRecord, envelope, buildReceipt } from '../kernel/seam.mjs';
import { receive } from '../vendor/seam/farend.mjs';

const sample = {
  subject: 'flatland-proof round 1', verdict: 'STANDS', headline: '31.3x over the best matched plausible control on RING',
  nulls: [{ id: 'FLAT', gain: 0.86, reportsAxis: false }, { id: 'SHUFFLED', gain: 0.8, reportsAxis: false }],
  seed: '0x5EEDC0DE', sealedDigest: 'a'.repeat(64), sealDigest: 'b'.repeat(64),
  thresholds: { axis: 1.1 }, weightsPerLearner: 769, learners: {}, recovery: {}, ruler: [],
};

test('the hash covers what is claimed and where from, never its status', () => {
  const a = buildRecord({ s: 'x', p: 'y', o: 'z', provenance: 'p', check_method: 'c' });
  const b = { ...a, status: 'retained', confidence: 0.9 };
  assert.equal(a.sha256, sha256Hex(identityJSON({ s: 'x', p: 'y', o: 'z' }, 'p', 'c')));
  assert.equal(a.sha256, b.sha256, 'changing a status changed which claim it is');
  assert.equal(a.status, 'provisional', 'a record must go out provisional: the sender is a proposer');
});

test('the identity is case-folded and space-folded exactly as the contract says', () => {
  assert.equal(identityJSON({ s: '  A   B ', p: 'P', o: 'O' }, ' pr ', ' cm '), identityJSON({ s: 'a b', p: 'p', o: 'o' }, 'pr', 'cm'));
  assert.notEqual(identityJSON({ s: 'a', p: 'p', o: 'o' }, 'x', 'c'), identityJSON({ s: 'a', p: 'p', o: 'o' }, 'y', 'c'));
});

test('our SHA-256 agrees with the platform\'s on hostile input', () => {
  const lengths = [0, 1, 2, 3, 53, 54, 55, 56, 57, 63, 64, 65, 118, 119, 120, 127, 128, 129, 1000];
  for (const n of lengths) {
    const s = 'x'.repeat(n);
    assert.equal(sha256Hex(s), createHash('sha256').update(s).digest('hex'), `differs at length ${n}`);
  }
  for (const s of ['', 'a', 'abc', 'q'.repeat(1000), '\u00e9\u20ac\ud83d\ude00']) {
    assert.equal(sha256Hex(s), createHash('sha256').update(s).digest('hex'), `differs on ${JSON.stringify(s.slice(0, 12))}`);
  }
});

test('canonical JSON sorts every key at every depth and drops nothing else', () => {
  assert.equal(canonical({ b: 1, a: { d: 2, c: [3, { f: 4, e: 5 }] } }), '{"a":{"c":[3,{"e":5,"f":4}],"d":2},"b":1}');
  assert.equal(canonical({ a: undefined, b: null }), '{"b":null}');
  assert.equal(canonical([]), '[]');
});

test('the receipt carries the NULL and the kill condition, not only the headline', () => {
  const r = buildReceipt(sample);
  assert.ok(r.record.claim.o.includes('null:'), 'the claim does not state its null');
  assert.ok(r.record.claim.o.includes('FLAT gain 0.86'), 'the claim does not carry the flat-data reading');
  assert.ok(r.kill_condition.startsWith('If HIDDEN-AXIS reports an axis'), 'the kill condition is not in the receipt');
  assert.equal(r.credits.length, 2);
  assert.ok(r.credits[0].includes('Thomas Frumkin') && r.credits[1].includes('Gary W. Floyd'));
  assert.ok(r.record.provenance.includes('sealed prediction sha256'));
  assert.ok(/^[0-9a-f]{64}$/.test(r.receipt_sha256));
  // the receipt hash covers the body: changing a number changes it
  const other = buildReceipt({ ...sample, headline: 'something else' });
  assert.notEqual(r.receipt_sha256, other.receipt_sha256);
});

test('THE FAR END, which did not write this receipt, recomputes the same hash from the same bytes', async () => {
  const r = buildReceipt(sample);
  const got = await receive(envelope(r.record), { at: '2026-12-26' });
  // PENDING is the right answer: the far end has no checker for a claim of this kind, so it HOLDS the record rather
  // than retaining it. What matters is that it recomputed the identity hash for itself and got ours.
  assert.equal(got.verdict, 'PENDING', `the far end refused our own record: ${got.why}`);
  assert.equal(got.record_sha256, r.record.sha256, 'the far end computed a different identity for the same claim');
  assert.equal(got.match, true);
  assert.equal(got.sender_status, 'provisional');
  // and it refuses a record whose hash has been tampered with
  const tampered = JSON.parse(envelope(r.record));
  tampered.record.claim.o = 'a better number';
  const bad = await receive(JSON.stringify(tampered), { at: '2026-12-26' });
  assert.equal(bad.verdict, 'REFUSED');
  assert.equal(bad.match, false);
});

test('the far end is the pinned copy, byte for byte', () => {
  const pin = JSON.parse(readFileSync(new URL('../vendor/seam/SOURCE.json', import.meta.url), 'utf8'));
  for (const [file, want] of Object.entries(pin.files)) {
    const got = createHash('sha256').update(readFileSync(new URL(`../${file}`, import.meta.url))).digest('hex');
    assert.equal(got, want, `${file} is not the pinned copy`);
  }
});
