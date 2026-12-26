**Live: https://sjgant80-hub.github.io/flatland-proof/**

# Flatland Proof

**Is something you cannot measure driving your data?** Load your own grouped measurements. Two learners with the
identical network — 769 weights each, by construction — fit them on your machine. One is allowed to posit a
coordinate that was never observed; one is not. You get the verdict, the recovered value, **and the same test run on
your own data with its structure destroyed**.

| | |
| --- | --- |
| **769 / 769** | weights in every learner compared here. The only difference between them is whether one input slot carries a free value or a constant ([the record](data/run.json)) |
| **0.815** | highest adaptation gain on data with **no** hidden coordinate, against a reporting threshold of 1.1. Fitting a free value there made the prediction *worse* ([the record](data/run.json)) |
| **31.3x** | better than the best matched plausible control on RING — ruler **MEASURED** ([the record](data/run.json)) |
| **7 / 7** | objects whose hidden dimension came back exactly right, two of them by correctly finding none ([the record](data/run.json)) |
| **10 / 16** | headline figures that passed all seven checks of [the measurement gate](https://sjgant80-hub.github.io/konomi-ruler/). The other 6 are printed with their verdict and are **not** reported as findings |

## The question

A flat observer cannot perceive a third dimension, but the circular sections of a sphere crossing their plane obey a
constraint that only an unseen axis explains. **They cannot see it. Can they compute it?**

Scored: *can a learner infer the existence and the parameters of a hidden coordinate purely from constraints on its
observable slice, and beat every matched learner that refuses to posit one?*

## What held

- **The null did not fire.** On FLAT (no hidden coordinate at all) the gain was 0.815; on SHUFFLED (the sphere's
  own points with slice membership permuted) it was 0.663. Both under 1.1. Fitting a free value where nothing is
  shared made the prediction worse, which is what no structure looks like.
- **The advantage over matched plausible controls:** RING 31.30x, HELIX 24.64x, PRODUCT 9.32x — every one MEASURED.
- **The hidden dimension came back exactly right on all 7 objects**, including 0 of 0 on both nulls.
- **The objects' own parameters:** winding 3 of 3 exact; pitch 2.367 against 2.5; factorisation 2 of 2;
  radius 1.475 against 1.3 — 13.5% off, inside the sealed 15%.

## What failed — four reds, kept

1. **The sphere proves nothing on its own.** A per-slice output scale, same weights and the same single free value,
   matched the coordinate learner to 1.006x. Ruler: **VOID**. Predicted before the run, and it held.
2. **The recovered coordinate does not track the true hidden value** on the circular objects: rank correlation 0.23
   to 0.31, far under the sealed 0.50, while the held-out error and the structural parameters are excellent.
3. **The advantage collapses when the data does.** At 4 training slices it falls to 1.76x on RING, and on HELIX
   the control wins outright. The sealed prediction said it would *grow*. Refuted.
4. **The property hunt came back VOID.** No measured property — effective rank, spectral decay, participation ratio or
   Lipschitz constant — separated from its rivals at the sealed margin. Which property makes a function unrecoverable
   from its slice is still open.

Three of the seven sealed predictions were refuted. They stay on the page, in gold, each with its named cause and the
fix the next round owes it.

## Discipline

- [SEALED.md](SEALED.md) — the generators, the learners, the matched weight count, all three scores, the kill
  condition in its own words, the plausible controls, every tolerance, and seven falsifiable predictions. Committed
  **alone, before a single kernel existed**: sha256 `ce36a533802d87002b1ae524dd34c4d39da731ad5d9178435ec5c8c792e5a2d8`, and the order is in this repository's history.
- [SEAL.json](SEAL.json) — a hash over every file that can change a result, checked in CI on every push.
- Mutation gate CLEAN on every kernel, the training loop pinned to twelve decimal places from the seed, the page held
  to the house standard, the data reader fuzzed over 3,000 hostile inputs, and the receipt re-checked by the far end
  of the seam, which was written apart from the sender.
- Every headline figure through [the ruler](https://sjgant80-hub.github.io/konomi-ruler/), vendored and pinned by
  hash. **A figure that does not come back MEASURED is not reported as a finding anywhere.**

## Reproduce it

    node src/run.mjs                  # the whole sealed run from the seed, no dependencies
    node scripts/seal.mjs --check     # nothing sealed has moved
    node --test test/*.test.mjs       # the page build and the house standard among them

Built on the [house standard](https://sjgant80-hub.github.io/house-standard/). Direct predecessor:
[fold-confinement](https://sjgant80-hub.github.io/fold-confinement/), whose own null suite refuted its own mechanism
and left the question this round went at.

---

> Powered by the Konomi architecture, created by Thomas Frumkin.

> DSI (Distributed Synthetic Intelligence) and GEP by Gary W. Floyd, Lumiea Systems Research Division — ThunderStruck Service LLC.

MIT licence (holder Simon Gant). Built by Kar. Supplied by [AI Native Solutions](https://www.ai-nativesolutions.com).
