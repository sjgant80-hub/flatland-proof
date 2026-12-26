import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { page, KERNELS, body } from '../scripts/make-page.mjs';
import STANDARD from '../vendor/house/standard.mjs';
import { judge, inLane, health } from '../genome/cell.mjs';

const root = new URL('..', import.meta.url), ROOT = fileURLToPath(root).replace(/[\\/]$/, '');
const read = (p) => readFileSync(new URL(p, root), 'utf8').split('\r\n').join('\n');
const html = read('index.html'), seed = JSON.parse(read('seed.json'));

test('index.html is exactly the build of page/ and the kernels, baked from the recorded run', async () => {
  assert.equal(html, await page(ROOT), 'run node scripts/make-page.mjs');
});

test('every kernel on the page is the gated file, byte for byte', () => {
  for (const [ns, file] of KERNELS) {
    assert.ok(html.includes(`const ${ns} = (() => {\n${body(read(file), file).code}\n`), `${file} is not inlined as built`);
  }
  assert.ok(KERNELS.some(([, f]) => f === 'kernel/learners.mjs'), 'the learners are not on the page at all');
  assert.ok(KERNELS.some(([, f]) => f === 'vendor/ruler/kernel.mjs'), 'the measurement gate is not on the page at all');
});

test('the page meets the house standard: the ship gate', () => {
  const r = STANDARD.check(html);
  assert.equal(r.pass, true, r.rules.filter((x) => !x.pass).map((x) => `${x.id} ${x.name}: ${x.why}`).join(' | '));
});

test('BOTH credits are on the page, verbatim, and nothing makes them conditional', () => {
  const konomi = 'Powered by the Konomi architecture, created by Thomas Frumkin.';
  const dsi = 'DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division \u2014 ThunderStruck Service LLC.';
  for (const c of [konomi, dsi]) {
    const n = html.split(c).length - 1;
    assert.ok(n >= 2, `"${c.slice(0, 40)}\u2026" appears ${n} times; it belongs in the footer AND in the about section`);
  }
  const footer = html.slice(html.lastIndexOf('<footer'));
  assert.ok(footer.includes(konomi) && footer.includes(dsi), 'a credit is missing from the footer');
});

test('nothing on the page is dead: every button is wired, every link has somewhere to go', () => {
  const template = read('page/template.html'), app = read('page/app.js'), ids = [...template.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1]);
  for (const m of template.matchAll(/<button[^>]*\sid="([^"]+)"/g)) {
    assert.ok(app.includes(`$('${m[1]}').addEventListener('click'`), `the button #${m[1]} does nothing`);
  }
  for (const m of template.matchAll(/href="#([^"]+)"/g)) assert.ok(ids.includes(m[1]), `a link goes to #${m[1]}, which is not on the page`);
  const visible = html.slice(html.indexOf('<body>'), html.indexOf('<script type="module">'));
  for (const m of visible.matchAll(/href="([^"#][^"]*)"/g)) {
    if (!/^https?:/.test(m[1])) assert.ok(existsSync(new URL(m[1], root)), `a link goes to ${m[1]}, which is not in the repository`);
  }
  // every select and number field the app reads must exist on the page
  for (const id of ['file', 'target', 'group', 'block', 'steps']) assert.ok(ids.includes(id), `the app reads #${id}, which is not on the page`);
});

test('no price, and no private shorthand anywhere a visitor can read', () => {
  const visible = html.slice(html.indexOf('<body>'), html.indexOf('<script type="module">')).replace(/<[^>]+>/g, ' ');
  assert.ok(!/[\u03ba\u03c6\u25ca]/.test(visible), 'private shorthand is on the page');
  assert.ok(!/\bto{1}rus\b/i.test(visible.replace(/\s+/g, ' ')), 'the reserved word is on the page');
  assert.ok(!/[\u00a3$\u20ac]\s?\d/.test(visible), 'a price is on the page');
});

test('the glass is the first screen, and it takes a file and gives a receipt', () => {
  const run = html.indexOf('id="run"'), result = html.indexOf('id="result"');
  assert.ok(run > 0 && run < result, 'the sealed result comes before the product');
  assert.ok(html.includes('type="file"'), 'there is nowhere to load a file');
  assert.ok(/id="export"/.test(html) && /id="copy"/.test(html), 'there is no way to take the receipt away');
  assert.ok(html.includes('The null, on your own data'), 'the null is not on the product surface');
});

test('the genome cell tells the seed\'s good run from its bad one', async () => {
  assert.equal(await judge(seed.judge.cases.good), 'verified');
  assert.equal(await judge(seed.judge.cases.bad), 'unverified');
  assert.equal(await judge(null), 'refused');
  assert.equal(await inLane(seed.boundary.inLane), true);
  assert.equal(await inLane(seed.boundary.outOfLane), false);
  assert.deepEqual(await health(), { used: null, dependedOn: null, lastEarned: null });
  assert.ok(seed.purpose.length >= 20 && seed.purpose.length <= 400);
});

test('the page states the kill condition and shows the null beside the headline', () => {
  const visible = html.slice(html.indexOf('<body>'), html.indexOf('<script type="module">'));
  assert.ok(/if the coordinate learner reports an axis on FLAT or on SHUFFLED/i.test(visible.replace(/<[^>]+>/g, ' ')), 'the kill condition is not stated on the page');
  assert.ok(visible.includes('no axis'), 'the null result is not shown');
});
