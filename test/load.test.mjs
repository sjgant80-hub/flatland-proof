import { test } from 'node:test';
import assert from 'node:assert/strict';
import { table, dataset, MIN_SLICES, MIN_PER_SLICE } from '../kernel/load.mjs';
import { prng } from '../kernel/rng.mjs';

const good = (() => {
  let s = 'slice,x1,x2,y\n';
  for (let g = 0; g < 20; g++) for (let m = 0; m < 10; m++) s += `${g},${(m * 0.11).toFixed(3)},${(g * 0.07).toFixed(3)},${(Math.sin(m) + g * 0.05).toFixed(4)}\n`;
  return s;
})();

test('a well formed file comes back as slices, standardised, with its columns named', () => {
  const d = dataset(good, { group: 'slice', target: 'y' });
  assert.equal(d.ok, true, d.why);
  assert.equal(d.S, 20); assert.equal(d.M, 10); assert.equal(d.D, 2);
  assert.deepEqual(d.columns, { features: ['x1', 'x2'], target: 'y', group: 'slice' });
  const mean = [...d.Y].reduce((a, b) => a + b, 0) / d.Y.length;
  assert.ok(Math.abs(mean) < 1e-9, 'the target was not centred');
  assert.ok(d.note.includes('20 slices'));
});

test('tabs, semicolons, pipes, quotes and a missing header all read', () => {
  assert.equal(dataset(good.replace(/,/g, '\t'), { group: 'slice', target: 'y' }).ok, true);
  assert.equal(dataset(good.replace(/,/g, ';'), { group: 'slice', target: 'y' }).ok, true);
  assert.equal(dataset(good.split('\n').slice(1).join('\n'), { group: 0, target: 3 }).ok, true, 'a headerless file must read by index');
  const quoted = good.split('\n').map((l) => l.split(',').map((c) => `"${c}"`).join(',')).join('\n');
  assert.equal(dataset(quoted, { group: 'slice', target: 'y' }).ok, true, 'quoted fields must read');
});

test('with no group column the rows are cut into blocks, and the block size is honoured', () => {
  const nogroup = good.split('\n').map((l) => l.split(',').slice(1).join(',')).join('\n');
  const d = dataset(nogroup, { target: 'y', blockSize: 10 });
  assert.equal(d.ok, true, d.why);
  assert.equal(d.S, 20);
  assert.ok(d.note.includes('blocks of 10 rows'));
});

test('JSONL reads, both as objects and as arrays', () => {
  let j = '';
  for (let g = 0; g < 20; g++) for (let m = 0; m < 10; m++) j += JSON.stringify({ slice: g, x1: m * 0.1, y: Math.sin(m) + g }) + '\n';
  const d = dataset(j, { group: 'slice', target: 'y' });
  assert.equal(d.ok, true, d.why);
  assert.equal(d.S, 20);
  const arrs = Array.from({ length: 200 }, (_, i) => JSON.stringify([Math.floor(i / 10), (i % 10) * 0.1, Math.sin(i)])).join('\n');
  assert.equal(dataset(arrs, { group: 0, target: 2 }).ok, true);
});

test('a file that cannot do the job is REFUSED with a sentence, never guessed at', () => {
  const cases = [
    ['', 'no lines'], ['x', 'one column'], ['a,b\n1,2', 'no column named'],
    ['slice,y\n1,2\n1,3', 'no numeric column is left'], [good.split('\n').slice(0, 5).join('\n'), 'slices of at least'],
  ];
  for (const [text, hint] of cases) {
    const r = dataset(text, { group: 'slice', target: 'y' });
    assert.equal(r.ok, false, `${JSON.stringify(text.slice(0, 20))} should be refused`);
    assert.ok(typeof r.why === 'string' && r.why.length > 10, 'a refusal must say why');
    assert.ok(r.why.includes(hint), `the refusal does not say ${hint}: ${r.why}`);
  }
});

test('FUZZ: random bytes, truncations and hostile headers never throw — 3,000 cases', () => {
  const r = prng(0xF0FF);
  const chars = ',;\t|"\n{}[]0123456789.-eE naN,InfinityNULL\u0000\uFFFD\u202E';
  let refused = 0, ok = 0;
  for (let k = 0; k < 2000; k++) {
    let s = '';
    const n = 1 + Math.floor(r() * 400);
    for (let i = 0; i < n; i++) s += chars[Math.floor(r() * chars.length)];
    const res = dataset(s, { target: r() < 0.5 ? 'y' : 0, group: r() < 0.5 ? 'slice' : null, blockSize: Math.floor(r() * 50) });
    assert.ok(res && typeof res.ok === 'boolean', 'the reader returned something that is not a verdict');
    if (res.ok) { ok++; assert.ok(res.X.every(Number.isFinite) && res.Y.every(Number.isFinite), 'a value that is not a number got through'); } else refused++;
  }
  // truncations of a real file, at every byte
  for (let k = 0; k < 1000; k++) {
    const cut = good.slice(0, Math.floor(r() * good.length));
    const res = dataset(cut, { group: 'slice', target: 'y' });
    assert.ok(res && typeof res.ok === 'boolean');
    if (res.ok) assert.ok(res.X.every(Number.isFinite) && res.Y.every(Number.isFinite));
  }
  assert.ok(refused > 0 && refused + ok === 2000);
});

test('the table reader is total too, and keeps its own shape', () => {
  for (const bad of ['', '\n\n\n', '{', '{]', 'a', '\u0000', '[1,2', '{"a":']) {
    const t = table(bad);
    assert.ok(t && typeof t.ok === 'boolean');
    if (t.ok) { assert.ok(Array.isArray(t.header) && Array.isArray(t.rows)); for (const row of t.rows) assert.equal(row.length, t.header.length); }
  }
  assert.equal(MIN_SLICES, 12); assert.equal(MIN_PER_SLICE, 4);
});

test('a column that is not a number is left out rather than read as zero', () => {
  let s = 'slice,label,x,y\n';
  for (let g = 0; g < 20; g++) for (let m = 0; m < 8; m++) s += `${g},thing${m},${m * 0.2},${Math.cos(m) + g}\n`;
  const d = dataset(s, { group: 'slice', target: 'y' });
  assert.equal(d.ok, true, d.why);
  assert.deepEqual(d.columns.features, ['x'], 'a text column was read as a number');
});

// ---------------------------------------------------------------------------------------------------------------
// The reader is what a stranger's file meets first, so every edge of it is pinned here: which column is which, where
// a header is and is not, what counts as a number, and the floor below which there is nothing to measure.

test('a column is found by name and by index, and index ZERO is a column like any other', () => {
  let t = 'g,x,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m * 0.3},${Math.sin(m) + s}\n`;
  const byName = dataset(t, { group: 'g', target: 'y' });
  const byIndex = dataset(t, { group: 0, target: 2 });
  assert.equal(byName.ok, true, byName.why);
  assert.equal(byIndex.ok, true, byIndex.why);
  assert.equal(byIndex.S, 14, 'the group column at index 0 was ignored and the rows were cut into blocks instead');
  assert.deepEqual(byIndex.columns, { features: ['x'], target: 'y', group: 'g' });
  assert.deepEqual([...byName.Y], [...byIndex.Y], 'naming a column and indexing it gave different data');
  // the last index is in range; one past it is not
  assert.equal(dataset(t, { group: 'g', target: 2 }).ok, true);
  assert.equal(dataset(t, { group: 'g', target: 3 }).ok, false, 'an index past the last column was accepted');
  assert.equal(dataset(t, { group: 'g', target: -1 }).ok, false, 'a negative index was accepted');
});

test('the target column is never also used as an input, and nor is the group', () => {
  let t = 'g,a,b,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m},${m * 2},${m + s}\n`;
  const d = dataset(t, { group: 'g', target: 'y' });
  assert.deepEqual(d.columns.features, ['a', 'b'], 'the inputs are not the columns left over');
  assert.equal(d.D, 2);
  // and when the inputs are named explicitly, the target and the group are still kept out
  const named = dataset(t, { group: 'g', target: 'y', features: ['a', 'y', 'g'] });
  assert.deepEqual(named.columns.features, ['a'], 'a named input list let the target or the group back in');
});

test('a first line of nothing but numbers is DATA, not a header', () => {
  let t = '';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m * 0.3},${m + s}\n`;
  const tab = table(t);
  assert.deepEqual(tab.header, ['col1', 'col2', 'col3'], 'the generated column names are wrong');
  assert.equal(tab.rows.length, 14 * 6, 'the first line of data was eaten as a header');
  // a line with a word in it IS a header
  const headed = table('g,x,y\n1,2,3\n4,5,6');
  assert.deepEqual(headed.header, ['g', 'x', 'y']);
  assert.equal(headed.rows.length, 2);
  // a blank cell in an otherwise named header keeps its place
  assert.deepEqual(table('g,,y\n1,2,3').header, ['g', 'col2', 'y']);
});

test('what counts as a number, and what is a hole', () => {
  const hole = ['', 'na', 'NA', 'nan', 'NaN', 'null', 'none', '-'];
  let t = 'g,x,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m},${m + s}\n`;
  for (const h of hole) {
    const withHole = t.replace('0,0,0\n', `0,${h},0\n`);
    // the input column is named, so a hole in it drops that ROW rather than the whole column
    const d = dataset(withHole, { group: 'g', target: 'y', features: ['x'] });
    assert.equal(d.ok, true, `${JSON.stringify(h)}: ${d.why}`);
    assert.ok(d.M < 6, `a row with ${JSON.stringify(h)} in it was read as a number`);
    // and a column that holds a hole anywhere is not picked as an input on its own
    const auto = dataset(withHole, { group: 'g', target: 'y' });
    assert.equal(auto.ok, false, `a column holding ${JSON.stringify(h)} was picked as an input anyway`);
  }
  // and a zero is a number, not a hole
  assert.equal(dataset(t, { group: 'g', target: 'y' }).M, 6, 'a legitimate zero was dropped');
  assert.equal(dataset(t, { group: 'g', target: 'y' }).S, 14);
});

test('the floor below which there is nothing to measure is exactly where it says', () => {
  const file = (slices, per) => {
    let t = 'g,x,y\n';
    for (let s = 0; s < slices; s++) for (let m = 0; m < per; m++) t += `${s},${m},${m + s}\n`;
    return t;
  };
  assert.equal(dataset(file(MIN_SLICES, MIN_PER_SLICE), { group: 'g', target: 'y' }).ok, true, 'the smallest usable file was refused');
  assert.equal(dataset(file(MIN_SLICES - 1, MIN_PER_SLICE), { group: 'g', target: 'y' }).ok, false, 'one slice too few was accepted');
  // a slice with fewer rows than the floor is not counted as a slice at all
  const short = file(MIN_SLICES, MIN_PER_SLICE) + `${MIN_SLICES},1,1\n${MIN_SLICES},2,2\n`;
  const d = dataset(short, { group: 'g', target: 'y' });
  assert.equal(d.ok, true, d.why);
  assert.equal(d.S, MIN_SLICES, 'a slice of two rows was counted');
  assert.equal(d.M, MIN_PER_SLICE, 'the slices were not cut to the shortest usable one');
});

test('every column is standardised, and every row of it', () => {
  let t = 'g,a,b,y\n';
  for (let s = 0; s < 20; s++) for (let m = 0; m < 8; m++) t += `${s},${100 + m * 50},${0.001 * m},${7 + m + s}\n`;
  const d = dataset(t, { group: 'g', target: 'y' });
  assert.equal(d.ok, true, d.why);
  const col = (k) => Array.from({ length: d.S * d.M }, (_, i) => d.X[i * d.D + k]);
  for (let k = 0; k < d.D; k++) {
    const c = col(k), mu = c.reduce((a, b) => a + b, 0) / c.length;
    const sd = Math.sqrt(c.reduce((a, b) => a + (b - mu) * (b - mu), 0) / c.length);
    assert.ok(Math.abs(mu) < 1e-9, `column ${k} has a mean of ${mu}`);
    assert.ok(Math.abs(sd - 1) < 1e-9, `column ${k} has a spread of ${sd}`);
    assert.ok(c.every(Number.isFinite), `column ${k} holds something that is not a number`);
    // the very last row must be standardised too
    assert.ok(Math.abs(c[c.length - 1]) < 20, `the last row of column ${k} was left unscaled`);
  }
  const y = [...d.Y], my = y.reduce((a, b) => a + b, 0) / y.length;
  assert.ok(Math.abs(my) < 1e-9, 'the target was not centred');
  assert.ok(Math.abs(Math.sqrt(y.reduce((a, b) => a + (b - my) * (b - my), 0) / y.length) - 1) < 1e-9, 'the target was not scaled');
  assert.ok(d.scale.x.length === d.D && Number.isFinite(d.scale.y.mu), 'the scaling it used is not reported back');
});

test('a JSONL line that is not an object is skipped, not read as one', () => {
  let j = '';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) j += JSON.stringify({ g: s, x: m, y: m + s }) + '\n';
  const clean = dataset(j, { group: 'g', target: 'y' });
  assert.equal(clean.ok, true, clean.why);
  // the junk goes AFTER the first line, which is what decides the file is JSONL at all
  const first = j.slice(0, j.indexOf('\n') + 1), rest = j.slice(j.indexOf('\n') + 1);
  for (const junk of ['null\n', '42\n', '"a string"\n', 'true\n', 'not json at all\n']) {
    const d = dataset(first + junk + rest, { group: 'g', target: 'y' });
    assert.equal(d.ok, true, `${junk.trim()}: ${d.why}`);
    assert.equal(d.S, clean.S, `${junk.trim()} changed how many slices were read`);
    assert.deepEqual([...d.Y], [...clean.Y], `${junk.trim()} changed the data`);
  }
});

test('the note says what was actually done, grouped or cut into blocks', () => {
  let t = 'g,x,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m},${m + s}\n`;
  assert.ok(dataset(t, { group: 'g', target: 'y' }).note.includes('grouped by g'), 'a grouped read does not say so');
  assert.ok(dataset(t, { target: 'y', blockSize: 6 }).note.includes('blocks of 6 rows'), 'a blocked read does not say so');
  const one = dataset('g,x\n' + Array.from({ length: 100 }, (_, i) => `${i % 14},${i}`).join('\n'), { group: 'g', target: 'x' });
  assert.equal(one.ok, false, 'a file whose only other column is the target was read anyway');
  // one input reads as "1 input", not "1 inputs"
  let two = 'g,x,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) two += `${s},${m},${m + s}\n`;
  assert.ok(dataset(two, { group: 'g', target: 'y' }).note.includes('1 input,'), 'the note does not count its inputs properly');
});

test('a column named by a numeric STRING is an index, and index zero is still a column', () => {
  // a headerless file: its columns are col1, col2, col3, so "0" and "2" can only mean indices
  let t = '';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m * 0.3},${m + s}\n`;
  const byString = dataset(t, { group: '0', target: '2' });
  const byNumber = dataset(t, { group: 0, target: 2 });
  assert.equal(byString.ok, true, byString.why);
  assert.equal(byString.S, 14, 'the group named "0" was not read as index zero');
  assert.deepEqual([...byString.Y], [...byNumber.Y], 'a numeric string and a number named different columns');
  assert.deepEqual(byString.columns, { features: ['col2'], target: 'col3', group: 'col1' });
  // one past the end, as a string, is refused
  assert.equal(dataset(t, { group: '0', target: '3' }).ok, false, 'an index past the end was accepted as a string');
  assert.equal(dataset(t, { group: '0', target: '-1' }).ok, false, 'a negative index was accepted as a string');
});

test('an index past the last column is refused BECAUSE there is no such column, and says so', () => {
  let t = 'g,x,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${s},${m},${m + s}\n`;
  const past = dataset(t, { group: 'g', target: 3 });
  assert.equal(past.ok, false);
  assert.ok(past.why.includes('no column named'), `the refusal says "${past.why}" instead of naming the missing column`);
  // and index 0 as the TARGET is a real target, not a missing one
  let flipped = 'y,g,x\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) flipped += `${m + s},${s},${m}\n`;
  const zero = dataset(flipped, { group: 'g', target: 0 });
  assert.equal(zero.ok, true, `index zero was refused as a target: ${zero.why}`);
  assert.equal(zero.columns.target, 'y');
  assert.deepEqual(zero.columns.features, ['x']);
});

test('an input at index zero is used, not skipped', () => {
  let t = 'x,g,y\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${m * 0.4},${s},${m + s}\n`;
  const d = dataset(t, { group: 'g', target: 'y' });
  assert.equal(d.ok, true, d.why);
  assert.deepEqual(d.columns.features, ['x'], 'the input at index zero was dropped');
  const named = dataset(t, { group: 'g', target: 'y', features: ['x'] });
  assert.deepEqual(named.columns.features, ['x'], 'the input at index zero was dropped when named');
});

test('no group column means blocks, never column zero by accident', () => {
  let t = 'g,x,y\n';
  for (let s = 0; s < 20; s++) for (let m = 0; m < 6; m++) t += `${s},${m},${m + s}\n`;
  for (const spec of [{ target: 'y', blockSize: 6 }, { target: 'y', group: null, blockSize: 6 },
                      { target: 'y', group: undefined, blockSize: 6 }, { target: 'y', group: '', blockSize: 6 }]) {
    const d = dataset(t, spec);
    assert.equal(d.ok, true, d.why);
    assert.equal(d.columns.group, null, `${JSON.stringify(spec)} picked a group column that was never asked for`);
    assert.ok(d.note.includes('blocks of 6 rows'), `${JSON.stringify(spec)} grouped instead of blocking: ${d.note}`);
    assert.equal(d.D, 2, 'the would-be group column was not used as an input');
  }
});

test('the refusal tells you where to look, and which thing to change', () => {
  let few = 'g,x,y\n';
  for (let s = 0; s < 5; s++) for (let m = 0; m < 6; m++) few += `${s},${m},${m + s}\n`;
  const grouped = dataset(few, { group: 'g', target: 'y' });
  assert.equal(grouped.ok, false);
  assert.ok(grouped.why.includes('Check the group column'), `a grouped file's refusal says "${grouped.why}"`);
  const blocked = dataset(few, { target: 'y', blockSize: 30 });
  assert.equal(blocked.ok, false);
  assert.ok(blocked.why.includes('block size'), `a blocked file's refusal says "${blocked.why}"`);
});

test('JSONL arrays get columns numbered from one, and naming them agrees with indexing them', () => {
  const rows = Array.from({ length: 14 * 6 }, (_, i) => JSON.stringify([Math.floor(i / 6), (i % 6) * 0.3, (i % 6) + Math.floor(i / 6)])).join('\n');
  const t = table(rows);
  assert.deepEqual(t.header, ['col1', 'col2', 'col3'], 'the generated names do not start at one');
  const byIndex = dataset(rows, { group: 0, target: 2 });
  const byName = dataset(rows, { group: 'col1', target: 'col3' });
  assert.equal(byIndex.ok, true, byIndex.why);
  assert.equal(byName.ok, true, byName.why);
  assert.deepEqual([...byIndex.Y], [...byName.Y], 'naming a generated column and indexing it gave different data');
  assert.equal(byName.columns.group, 'col1');
});

test('a named input list is USED, and a name that is not an index is refused as a name', () => {
  // auto-detection would take both x and z; naming only x must give one input, not two
  let t = 'x,g,y,z\n';
  for (let s = 0; s < 14; s++) for (let m = 0; m < 6; m++) t += `${m * 0.4},${s},${m + s},${m * 2}\n`;
  const auto = dataset(t, { group: 'g', target: 'y' });
  assert.deepEqual(auto.columns.features, ['x', 'z']);
  const named = dataset(t, { group: 'g', target: 'y', features: ['x'] });
  assert.equal(named.ok, true, named.why);
  assert.deepEqual(named.columns.features, ['x'], 'the named input list was dropped and every column used instead');
  assert.equal(named.D, 1);
  // a string that is a number but not a whole one is not an index
  for (const bad of ['1.5', '0.5', '1e99', 'nope', 'y '])  {   // a padded whole number IS an index; these are not
    const r = dataset(t, { group: 'g', target: bad });
    assert.equal(r.ok, false, `${JSON.stringify(bad)} was accepted as a column`);
    assert.ok(r.why.includes('no column named'), `${JSON.stringify(bad)} was refused for the wrong reason: ${r.why}`);
  }
  // and a whole-number string one past the end is refused as a missing column, not read as a short row
  const past = dataset(t, { group: 'g', target: '4' });
  assert.equal(past.ok, false);
  assert.ok(past.why.includes('no column named'), `an index past the end was refused for the wrong reason: ${past.why}`);
});
