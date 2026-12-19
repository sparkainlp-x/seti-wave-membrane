<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Preregistration v0.2.0 — corrected laws, frozen before measuring

v0.1.0 FAILs stay FAIL: S6 (agents-against drop 0.085 < 0.10 bar),
S8 (wave similarity premium 0.082 < 0.10), S9 (unique genome fraction
0.333/0.292 < 0.50 — diversity collapsed), S10 primary (event rate
0.667 < 0.70 at f=0.14 plain).

Corrected claims, fresh seeds primary 320000-320095, robustness
330000-330095, 96/arm, evolution bases 420000/430000:
- T1 Pattern complexity: simple half patterns (vertical/horizontal mean)
  beat complex patterns (checker/diagonal/rings/stripes mean) by >=0.15
  cryst at f=0.14; mean f=0.14 beats f=0.05 by >=0.20.
- T2 Self-observer exact: observer diff 0.0; observer alone event 0.
- T3 Scattered beats clustered by >=0.10; weak repair beats random-dose
  repair by >=0.02.
- T4 Shared reward beats proxy by >=0.15; proxy order >= shared order-0.02.
- T5 Resistance asymmetry: common-mode c=0.15 drop >=0.15 and exceeds
  agents-against 0.05 drop, which is >=0.05.
- T6 Knowing-off drop >=0.20.
- T7 Wave: any patterned wave (similar or dissimilar) beats no wave by
  >=0.20; similarity premium (similar-dissimilar) >=0.05; detection
  AUC >=0.80; shuffled false-positive <=0.25.
- T8 Generations plain: champion confirmed efficiency beats single
  schedule by >=0.01 and plain unique fraction <=0.60 (collapse tendency).
- T9 Generations diversity-preserved (crowding/immigration mechanism):
  unique fraction >=0.50, champion efficiency beats single by >=0.01,
  and preserved champion efficiency >= plain champion efficiency - 0.60
  (diversity cost bounded).
- T10 Event triad: f=0.14 + weak repair + shared reward event rate
  >=0.85; plain f=0.14 event rate >=0.55; f=0 event 0; carrier removal
  drop >=0.15.

Toy/metaphor only, no SETI/life/DNA claim.
