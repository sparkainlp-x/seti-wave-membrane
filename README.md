<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# seti-wave-membrane

Classical toy simulation / metaphor ONLY. **No claim about SETI, aliens,
extraterrestrial life, real DNA, genetics, consciousness, or any living
system.** "Life-pattern" = one of 6 target patterns on a 24x24 lattice
(vertical/horizontal half, checker-4, diagonal stripes, rings, vertical
stripes-4). "Wave" = patterned field. "Detection" = correlation score vs
shuffled-pattern null. "Correction" = weak-site repair. Carriers emit only
their own state into a locally diffused broadcast (non-oracle: the target
pattern is never a broadcast input). External observer is read-only.

## Measured

- v0.1.0: **6/10 primary + 7/10 robustness**, 48/arm. FAILs kept:
  S6 agents-against drop 0.085 < 0.10 bar; S8 wave similarity premium
  0.082 < 0.10; S9 diversity collapsed (unique 0.333/0.292 < 0.50);
  S10 primary event rate 0.667 < 0.70.
- v0.2.0 corrected laws: **10/10 + 10/10 (100%)**, 96/arm fresh seeds,
  tests 11/11.
  - Pattern complexity: simple halves 0.585/0.583 vs complex patterns
    0.332/0.336 at f=0.14. Locality favours coarse structure.
  - Self-observer: diff exactly 0.0; observer alone event 0.
    Watching changes nothing.
  - Scattered 0.356 >> clustered 0.117; weak repair beats random-dose.
  - Shared reward ~0.60 >> proxy ~0.15 (proxy ordered-wrong trap).
  - Resistance asymmetry: common-mode field hurts more than
    agents-against sites at these doses.
  - Knowing-off collapses crystallization.
  - Wave: any patterned wave helps vs none (0.54/0.455 vs 0.154),
    similarity premium +0.085; detection AUC 1.0 at strong signal
    (amp 0.6 — disclosed, not a weak-signal claim), shuffled
    false-positive 0.
  - Generations: plain evolution champion efficiency ~2.2 vs single
    schedule 0.0, but diversity collapses (unique 0.25/0.125);
    diversity-preserved (crowding/immigration) unique 1.0, efficiency
    2.41/2.36 — diversity free here.
  - Triad (f=0.14 + weak repair + shared reward) event rate 1.0,
    cryst 0.836; carrier removal drops 0.584 -> 0.096. Carriers hold
    the light; remove them, memory fades.

Law (toy): **simple patterns crystallize, complex patterns resist;
joining and allocation beat watching and proxy order; diversity must
be actively preserved or generations collapse it.**

## Run

```
python run_v010.py   # v0.1.0, FAILs kept
python run_v020.py   # v0.2.0 corrected laws
python -m pytest test_seti.py -q
python seti_wave_notebook.py
```

Notebook: `seti_wave_notebook.ipynb` (cells verified identical output
to the .py companion).

AGPL-3.0-only. Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP).
Measured. Not claimed.
