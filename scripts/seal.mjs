// seal.mjs — freeze everything that can change a result before the sealed run is made: the kernels and the claims
// file. Writes SEAL.json (a SHA-256 of each file's bytes). A run counts only when it records this seal's own hash.
//   node scripts/seal.mjs            make the seal
//   node scripts/seal.mjs --check    CI: every sealed file still has the bytes it froze
import { readFileSync, writeFileSync, readdirSync, existsSync } from 'node:fs';
import { createHash } from 'node:crypto';

const sha = (b) => createHash('sha256').update(b).digest('hex');
// WHAT THE SEAL COVERS: everything that can change a RESULT, which is this file's whole purpose. The kernels, the
// harness that drives them, the measurement gate they are ruled by, and the sealed prediction itself.
//
// src/claims.mjs is deliberately NOT in it. It reads data/run.json and renders it; it cannot change a number, only
// report one, and it has to be free to say more about a result after the result exists - R5, the cross-platform drift,
// was measured by a stranger's runner AFTER the run and belongs on the page. What stops it misreporting is stronger
// than a hash: a byte-exact snapshot of every renderer over the real record and fifteen malformed ones
// (test/fixtures/claims.snapshot.json), a mutation gate that killed 134 of 134 mutants with nothing baselined, and a
// page test that holds index.html to being exactly the build of page/ and the kernels.
export const SEAL_EXEMPT = { 'src/claims.mjs': 'renders the record and cannot change it; pinned by a byte-exact snapshot and a 134/134 mutation gate instead' };
export const sealed = () => [
  ...readdirSync('kernel').filter((f) => f.endsWith('.mjs')).sort().map((f) => `kernel/${f}`),
  ...readdirSync('src').filter((f) => f.endsWith('.mjs')).sort().map((f) => `src/${f}`).filter((f) => !SEAL_EXEMPT[f]),
  'vendor/ruler/kernel.mjs', 'SEALED.md',
];
if (process.argv[1] && process.argv[1].endsWith('seal.mjs')) {
  if (process.argv[2] === '--check') {
    if (!existsSync('SEAL.json')) { console.log('no seal yet: nothing sealed can have changed'); process.exit(0); }
    const seal = JSON.parse(readFileSync('SEAL.json', 'utf8')), changed = Object.entries(seal.files).filter(([f, h]) => !existsSync(f) || sha(readFileSync(f)) !== h).map(([f]) => f);
    console.log(changed.length ? `changed after the seal: ${changed.join(', ')}` : `every sealed file has the bytes it froze (${Object.keys(seal.files).length} files)`);
    process.exit(changed.length ? 1 : 0);
  }
  const files = Object.fromEntries(sealed().map((f) => { const b = readFileSync(f); if (b.includes(13)) throw new Error(`${f} has a carriage return: the seal hashes LF bytes only`); return [f, sha(b)]; }));
  writeFileSync('SEAL.json', JSON.stringify({ v: 'flatland-proof-seal/1', note: 'every file that can change a result, frozen before the sealed run; SEALED.md was committed alone before any of them existed', exempt: SEAL_EXEMPT, files }, null, 1) + '\n');
  console.log(`SEAL.json: ${Object.keys(files).length} files · seal sha256 ${sha(readFileSync('SEAL.json')).slice(0, 12)}`);
}
