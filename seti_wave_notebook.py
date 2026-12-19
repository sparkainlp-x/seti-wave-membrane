# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Runnable notebook companion. Toy/metaphor only, no SETI/life/DNA claim."""
# %% [markdown]
# # SETI-wave membrane (toy)
# Multiple life-patterns, generations, self-observer, correction,
# wave detection. Classical toy only.
# %%
import numpy as np
from seti import PATTERN_NAMES, arm, auc, evolve, run

seeds = list(range(20261218, 20261218 + 48))
# %% Patterns at f=0.14 vs f=0.05
for p, name in enumerate(PATTERN_NAMES):
    print(name, round(arm(seeds, pat=p, f=0.14)["crystallized"], 3),
          round(arm(seeds, pat=p, f=0.05)["crystallized"], 3))
# %% Self-observer exact + knowing + reward
print("observer diff", abs(arm(seeds, observer=True)["crystallized"]
                           - arm(seeds)["crystallized"]))
print("knowing on/off", round(arm(seeds, f=0.14)["crystallized"], 3),
      round(arm(seeds, f=0.14, knowing=False)["crystallized"], 3))
print("shared/proxy", round(arm(seeds, reward="shared")["crystallized"], 3),
      round(arm(seeds, reward="proxy")["crystallized"], 3))
# %% Wave detection signal vs noise
sig = [run(s, f=0.0, init="random", wave_amp=0.6, wave_pat=0, c=0.0)
       for s in seeds]
noi = [run(s, f=0.0, init="random", c=0.0) for s in seeds]
print("detection AUC", round(auc([r["score"] for r in sig],
                                 [r["score"] for r in noi]), 3))
# %% Generations, diversity preserved
evo = evolve(777000, preserve_diversity=True)
print("champion", evo["champion"], "unique",
      round(evo["unique_fraction"], 3))
