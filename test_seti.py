# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
import pytest
from seti import (auc, confirmed_efficiency, crystallize_event, evolve,
                  pattern, run)


def test_patterns_binary():
    for p in range(6):
        h = pattern(p)
        assert h.shape == (24, 24)
        assert set(np.unique(h)) == {-1.0, 1.0}


def test_observer_exact_zero_coupling():
    a = run(1, observer=True)
    b = run(1, observer=False)
    assert a["crystallized"] == b["crystallized"]
    assert np.array_equal(a["x"], b["x"])
    assert a["observed_steps"] == 25 and b["observed_steps"] == 0


def test_observer_alone_no_event():
    assert run(2, f=0.0, observer=True)["event"] is False


def test_event_sustained_two_steps():
    assert crystallize_event([0.6, 0.4, 0.6, 0.6]) == (True, 3)
    assert crystallize_event([0.6, 0.4, 0.6]) == (False, None)


def test_confirmed_efficiency_gate():
    assert confirmed_efficiency(0.9, False, 0.1, 0) == 0.0
    assert confirmed_efficiency(0.4, True, 0.1, 0) == 0.0
    assert confirmed_efficiency(0.9, True, 0.1, 0) == pytest.approx(4.0)


def test_auc_perfect_and_null():
    assert auc([2, 3], [0, 1]) == 1.0
    assert auc([0, 1], [0, 1]) == 0.5


def test_knowing_broadcast_matters():
    on = np.mean([run(s, f=0.14)["crystallized"] for s in range(10)])
    off = np.mean([run(s, f=0.14, knowing=False)["crystallized"]
                   for s in range(10)])
    assert on > off + 0.1


def test_shared_beats_proxy():
    sh = np.mean([run(s, reward="shared")["crystallized"] for s in range(10)])
    px = np.mean([run(s, reward="proxy")["crystallized"] for s in range(10)])
    assert sh > px + 0.1


def test_wave_signal_score():
    sig = run(3, f=0.0, init="random", wave_amp=0.6, wave_pat=0, c=0.0)
    noi = run(3, f=0.0, init="random", c=0.0)
    assert sig["score"] > noi["score"] + 0.3


def test_evolve_diversity_preserved():
    evo = evolve(999000, generations=3, pop_size=12, eval_seeds=3,
                 preserve_diversity=True)
    assert evo["unique_fraction"] >= 0.5
    assert len(evo["champion"]) == 5


def test_invalid_inputs():
    with pytest.raises(ValueError):
        pattern(99)
    with pytest.raises(ValueError):
        run(1, repair="bogus")
    with pytest.raises(ValueError):
        run(1, reward="bogus")
