<!-- SPDX-License-Identifier: AGPL-3.0-only -->
<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->
# Preregistration v0.1.0 — frozen before measuring

Classical toy / metaphor ONLY. No claim about SETI, aliens, extraterrestrial
life, real DNA, genetics, consciousness, or any living system. "Life-pattern"
= a target pattern (species label) on a lattice; "wave" = a patterned field;
"detection" = correlation score vs shuffled-pattern null.

Design: 24x24 lattice, 25 steps, 6 target patterns (vertical-half,
horizontal-half, checker-4, diagonal-stripes, rings, vertical-stripes-4),
initial state opposite the target, weak sites 20% (beta 0.6 vs 1.8),
carriers pinned to target emitting only their own state into a locally
diffused broadcast (non-oracle: target pattern is never a broadcast input),
common-mode resistance c=0.05, crystallize event cryst>=0.55 sustained
2 steps. Primary seeds 300000-300047, robustness 310000-310047, 48/arm,
paired substreams. No pilot tuning of bars; bars from prior packages
(joint-membrane-observer, dna-euclid, awakening-membrane-2027).

Claims (both seed sets unless stated):
- S1 Multiple patterns: mean cryst over 6 patterns at f=0.14 exceeds f=0.05
  by >=0.20, and every pattern at f=0.14 has cryst >=0.30.
- S2 Self-observer: external observer on/off gives exactly identical cryst
  (diff 0.0); observer alone (f=0) event rate 0.
- S3 Scattered carriers beat clustered (pattern 0, f=0.11) by >=0.10.
- S4 Correction: weak-site repair beats dose-matched random repair by >=0.02
  (pattern 0, f=0.11).
- S5 Reward: shared reward beats proxy reward by >=0.15 cryst, and proxy
  order >= shared order - 0.02 (ordered-wrong trap).
- S6 Resistance: agents-against 0.05 drops cryst >=0.10 vs none;
  common-mode c=0.15 drops cryst >=0.10 vs c=0.05.
- S7 Knowing: knowing-off (no broadcast) drops cryst >=0.20 vs knowing-on.
- S8 Wave communication + detection: similar-donor wave beats dissimilar-donor
  wave by >=0.10 cryst; signal-vs-noise detection AUC >=0.80 and
  shuffled-pattern false-positive rate (score>0.30) <=0.25.
- S9 Generations: evolved champion (8 generations, population 24, genes
  f/dwell/repair/reward/knowing, fitness confirmed-efficiency) beats a fixed
  single schedule (f=0.11, dwell 8, no repair, no reward) by >=0.01
  confirmed efficiency on fresh evaluation seeds; final population unique
  genome fraction >=0.50 (diversity not collapsed).
- S10 Event + removal: event rate at f=0.14 >=0.70, f=0 event rate 0,
  carrier removal after crystallization drops cryst >=0.15 (post-final vs
  final, pattern 0).

FAILs stay FAIL forever. Corrected laws get new prereg + fresh seeds.
