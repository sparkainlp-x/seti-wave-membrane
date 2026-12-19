# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""SETI-wave membrane: classical toy / metaphor ONLY.

No claim about SETI, aliens, extraterrestrial life, real DNA, genetics,
consciousness, or any living system. "Life-pattern" = target pattern on a
lattice; carriers emit only their own state into a locally diffused
broadcast (target pattern is never a broadcast input: non-oracle);
external observer is read-only with zero coupling.
"""
import numpy as np

N = 24
STEPS = 25
WEAK_FRAC = 0.20
EVENT_THETA = 0.55
PATTERN_NAMES = ["vertical_half", "horizontal_half", "checker4",
                 "diagonal_stripes", "rings", "vertical_stripes4"]


def pattern(idx):
    i, j = np.mgrid[0:N, 0:N]
    if idx == 0:
        h = np.ones((N, N)); h[:, N // 2:] = -1.0
    elif idx == 1:
        h = np.ones((N, N)); h[N // 2:, :] = -1.0
    elif idx == 2:
        h = np.where(((i // 4) + (j // 4)) % 2 == 0, 1.0, -1.0)
    elif idx == 3:
        h = np.where(((i + j) // 4) % 2 == 0, 1.0, -1.0)
    elif idx == 4:
        r = np.sqrt((i - N / 2 + .5) ** 2 + (j - N / 2 + .5) ** 2)
        h = np.where((r // 3) % 2 == 0, 1.0, -1.0)
    elif idx == 5:
        h = np.where((j // 4) % 2 == 0, 1.0, -1.0)
    else:
        raise ValueError(idx)
    return h


def neighbour_mean(x):
    return 0.25 * (np.roll(x, 1, 0) + np.roll(x, -1, 0)
                   + np.roll(x, 1, 1) + np.roll(x, -1, 1))


def crystallize_event(traj, theta=EVENT_THETA, dur=2):
    run = 0
    for i, v in enumerate(traj):
        run = run + 1 if v >= theta else 0
        if run >= dur:
            return True, i - dur + 2
    return False, None


def run(seed, pat=0, f=0.11, f_against=0.0, c=0.05, layout="scattered",
        repair="none", knowing=True, reward="none", reward_gain=1.0,
        dwell=0, observer=False, remove_after=False, extra_steps=10,
        init="opposite", wave_amp=0.0, wave_pat=None, sigma=0.03,
        rho=0.5, k_pin=3.0, G=3.0):
    ss = np.random.SeedSequence(seed).spawn(8)
    (r_init, r_weak, r_repair, r_for, r_against, r_noise, r_layout,
     r_misc) = (np.random.default_rng(s) for s in ss)
    h = pattern(pat)
    if init == "opposite":
        x = -0.85 * h + 0.10 * r_init.standard_normal((N, N))
    elif init == "random":
        x = 0.30 * r_init.standard_normal((N, N))
    else:
        raise ValueError(init)
    weak = r_weak.random((N, N)) < WEAK_FRAC
    beta = np.where(weak, 0.6, 1.8).astype(float)
    if repair == "weak":
        beta[weak] = 1.8
    elif repair == "random_dose":
        idx = r_repair.choice(N * N, size=int(weak.sum()), replace=False)
        beta.flat[idx] += 1.2
    elif repair != "none":
        raise ValueError(repair)
    pin = np.zeros((N, N), dtype=bool)
    n_pin = int(round(f * N * N))
    if n_pin:
        if layout == "scattered":
            pin.flat[r_for.choice(N * N, size=n_pin, replace=False)] = True
        elif layout == "clustered":
            # one block, balanced across pattern sign as far as possible
            side = int(np.ceil(np.sqrt(n_pin)))
            blk = np.zeros((N, N), dtype=bool)
            blk[:side, :side] = True
            extra = int(blk.sum()) - n_pin
            if extra > 0:
                blk.flat[np.flatnonzero(blk)[-extra:]] = False
            pin = blk
        else:
            raise ValueError(layout)
    pin_against = np.zeros((N, N), dtype=bool)
    n_ag = int(round(f_against * N * N))
    if n_ag:
        free = np.flatnonzero(~pin)
        pin_against.flat[r_against.choice(free, size=n_ag,
                                           replace=False)] = True
    wave = wave_amp * pattern(wave_pat) if wave_pat is not None else 0.0

    def cryst_of(xx):
        return float(np.mean(np.abs(xx - h) < 0.20))

    u = np.zeros((N, N))
    traj, observed = [], 0
    for t in range(STEPS):
        if observer:
            observed += 1  # read-only, zero coupling
        eta = sigma * (np.sqrt(rho) * r_noise.standard_normal()
                       + np.sqrt(1 - rho) * r_noise.standard_normal((N, N)))
        u = neighbour_mean(u)
        u[pin] = x[pin]  # carriers emit only their own state
        bcast = G * float(np.mean(pin)) * u if (knowing and t >= dwell) else 0.0
        k_eff = k_pin * (1 + reward_gain) if reward == "individual" else k_pin
        field = (beta * neighbour_mean(x)
                 + np.where(pin, k_eff * h, 0.0)
                 + np.where(pin_against, k_pin * (-h), 0.0)
                 + bcast - 4.0 * c * h + wave)
        if reward == "proxy":
            field = field + reward_gain * np.sign(neighbour_mean(x))
        elif reward == "shared":
            field = field + reward_gain * bcast
        elif reward not in ("none", "individual"):
            raise ValueError(reward)
        x = np.tanh(field) + eta
        traj.append(cryst_of(x))
    event, latency = crystallize_event(traj)
    out = {"crystallized": traj[-1], "order": float(np.mean(np.abs(x))),
           "mean_err": float(np.mean(np.abs(x - h))), "traj": traj,
           "event": bool(event), "latency": latency,
           "censored_latency": float(latency if event else STEPS + 5),
           "observed_steps": observed, "x": x,
           "score": float(np.corrcoef(x.ravel(), h.ravel())[0, 1])}
    if remove_after:
        post = []
        for _ in range(extra_steps):
            eta = sigma * (np.sqrt(rho) * r_noise.standard_normal()
                           + np.sqrt(1 - rho)
                           * r_noise.standard_normal((N, N)))
            x = np.tanh(beta * neighbour_mean(x) - 4.0 * c * h) + eta
            post.append(cryst_of(x))
        out.update(post=post, post_final=post[-1],
                   dip=bool(any(v < EVENT_THETA for v in post)),
                   recovered=bool(post[-1] >= EVENT_THETA))
    return out


def arm(seeds, **kw):
    rs = [run(s, **kw) for s in seeds]
    keys = ["crystallized", "order", "mean_err", "event",
            "censored_latency", "score"]
    out = {k: float(np.mean([r[k] for r in rs])) for k in keys}
    out["cryst_per_seed"] = [r["crystallized"] for r in rs]
    out["score_per_seed"] = [r["score"] for r in rs]
    if "post_final" in rs[0]:
        out["post_final"] = float(np.mean([r["post_final"] for r in rs]))
        out["post_per_seed"] = [r["post_final"] for r in rs]
        out["dip_rate"] = float(np.mean([r["dip"] for r in rs]))
        out["recovered_rate"] = float(np.mean([r["recovered"] for r in rs]))
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    wins = sum(float(np.mean(p > neg) + 0.5 * np.mean(p == neg))
               for p in pos)
    return float(wins / len(pos))


def confirmed_efficiency(cryst, event, f, dwell):
    dose = max(f, 1e-9) * (1.0 + dwell / 10.0)
    return float(event * max(0.0, cryst - 0.50) / dose)


# --- generations: competing schedule/correction/reward genomes ---
def genome_fitness(genome, seeds):
    f, dwell, repair, reward, knowing = genome
    rs = [run(s, pat=0, f=f, dwell=dwell, repair=repair, reward=reward,
              knowing=knowing) for s in seeds]
    return float(np.mean([confirmed_efficiency(r["crystallized"],
                                                r["event"], f, dwell)
                           for r in rs]))


def evolve(seed_base, generations=8, pop_size=24, eval_seeds=6,
           preserve_diversity=False):
    rng = np.random.default_rng(seed_base)
    rewards = ["none", "shared", "proxy", "individual"]

    def random_genome():
        return (float(rng.uniform(0.05, 0.20)), int(rng.integers(0, 13)),
                str(rng.choice(["none", "weak", "random_dose"])),
                str(rng.choice(rewards)), bool(rng.random() < 0.8))

    pop = [random_genome() for _ in range(pop_size)]
    history = []
    for g in range(generations):
        seeds = [seed_base + g * 1000 + i for i in range(eval_seeds)]
        fits = [genome_fitness(gen, seeds) for gen in pop]
        history.append({"generation": g, "best": float(max(fits)),
                        "mean": float(np.mean(fits)),
                        "unique_fraction": len(set(pop)) / pop_size})
        order = np.argsort(fits)[::-1]
        elites = [pop[i] for i in order[:4]]
        children = list(elites)
        while len(children) < pop_size:
            a = pop[order[rng.integers(0, 8)]]
            b = pop[order[rng.integers(0, 8)]]
            child = tuple(a[i] if rng.random() < 0.5 else b[i]
                          for i in range(5))
            if rng.random() < 0.35:  # mutation
                child = list(child)
                k = int(rng.integers(0, 5))
                child[k] = random_genome()[k]
                child = tuple(child)
            if preserve_diversity:
                # crowding/immigration: duplicate genomes are replaced by
                # a mutated immigrant, disclosed diversity mechanism
                tries = 0
                while child in children and tries < 20:
                    child = list(child)
                    k = int(rng.integers(0, 5))
                    child[k] = random_genome()[k]
                    child = tuple(child)
                    tries += 1
            children.append(child)
        pop = children
    seeds = [seed_base + generations * 1000 + i for i in range(eval_seeds)]
    fits = [genome_fitness(gen, seeds) for gen in pop]
    best = pop[int(np.argmax(fits))]
    return {"champion": best, "champion_fitness": float(max(fits)),
            "history": history,
            "unique_fraction": len(set(pop)) / pop_size}
