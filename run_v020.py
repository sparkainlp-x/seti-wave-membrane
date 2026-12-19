# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json
import numpy as np
from seti import (PATTERN_NAMES, arm, auc, confirmed_efficiency, evolve,
                  pattern, run)

SETS = {"primary": list(range(320000, 320096)),
        "robustness": list(range(330000, 330096))}


def champ_eff(champ, seeds):
    rs = [run(s, pat=0, f=champ[0], dwell=champ[1], repair=champ[2],
              reward=champ[3], knowing=champ[4]) for s in seeds]
    return (float(np.mean([confirmed_efficiency(
        r["crystallized"], r["event"], champ[0], champ[1]) for r in rs])),
        float(np.mean([r["crystallized"] for r in rs])))


def evaluate(seeds, evo_base):
    out = {}
    pats14 = [arm(seeds, pat=p, f=0.14) for p in range(6)]
    pats05 = [arm(seeds, pat=p, f=0.05) for p in range(6)]
    out["patterns_f014"] = {PATTERN_NAMES[p]: pats14[p]["crystallized"]
                            for p in range(6)}
    out["simple_mean"] = float(np.mean([pats14[0]["crystallized"],
                                        pats14[1]["crystallized"]]))
    out["complex_mean"] = float(np.mean([a["crystallized"]
                                         for a in pats14[2:]]))
    out["mean_f014"] = float(np.mean([a["crystallized"] for a in pats14]))
    out["mean_f005"] = float(np.mean([a["crystallized"] for a in pats05]))
    obs = arm(seeds, pat=0, f=0.11, observer=True)
    noobs = arm(seeds, pat=0, f=0.11)
    out["observer_diff"] = abs(obs["crystallized"] - noobs["crystallized"])
    out["observer_alone_event"] = arm(seeds, pat=0, f=0.0,
                                      observer=True)["event"]
    out["scattered"] = noobs["crystallized"]
    out["clustered"] = arm(seeds, pat=0, f=0.11,
                           layout="clustered")["crystallized"]
    out["repair_weak"] = arm(seeds, pat=0, f=0.11,
                             repair="weak")["crystallized"]
    out["repair_random"] = arm(seeds, pat=0, f=0.11,
                               repair="random_dose")["crystallized"]
    shared = arm(seeds, pat=0, f=0.11, reward="shared")
    proxy = arm(seeds, pat=0, f=0.11, reward="proxy")
    out["shared"], out["proxy"] = shared["crystallized"], proxy["crystallized"]
    out["shared_order"], out["proxy_order"] = shared["order"], proxy["order"]
    out["against005"] = arm(seeds, pat=0, f=0.11,
                            f_against=0.05)["crystallized"]
    out["c015"] = arm(seeds, pat=0, f=0.11, c=0.15)["crystallized"]
    out["knowing_off"] = arm(seeds, pat=0, f=0.11,
                             knowing=False)["crystallized"]
    out["wave_similar"] = arm(seeds, pat=0, f=0.08, wave_amp=0.6,
                              wave_pat=5)["crystallized"]
    out["wave_dissimilar"] = arm(seeds, pat=0, f=0.08, wave_amp=0.6,
                                 wave_pat=1)["crystallized"]
    out["wave_none"] = arm(seeds, pat=0, f=0.08)["crystallized"]
    sig = [run(s, pat=0, f=0.0, init="random", wave_amp=0.6, wave_pat=0,
               c=0.0) for s in seeds]
    noi = [run(s, pat=0, f=0.0, init="random", c=0.0) for s in seeds]
    out["detection_auc"] = auc([r["score"] for r in sig],
                               [r["score"] for r in noi])
    rng = np.random.default_rng(seeds[0])
    fp = [np.corrcoef(r["x"].ravel(),
                      rng.permutation(pattern(0).ravel()))[0, 1] > 0.30
          for r in noi]
    out["shuffled_fp_rate"] = float(np.mean(fp))
    rs1 = [run(s, pat=0, f=0.11, dwell=8) for s in seeds]
    out["single_eff"] = float(np.mean([confirmed_efficiency(
        r["crystallized"], r["event"], 0.11, 8) for r in rs1]))
    evo = evolve(evo_base)
    out["champion"] = list(evo["champion"])
    out["champion_eff"], out["champion_cryst"] = champ_eff(evo["champion"],
                                                            seeds)
    out["evo_unique_fraction"] = evo["unique_fraction"]
    out["evo_history"] = evo["history"]
    evo_p = evolve(evo_base + 5000, preserve_diversity=True)
    out["preserved_champion"] = list(evo_p["champion"])
    out["preserved_eff"], out["preserved_cryst"] = champ_eff(
        evo_p["champion"], seeds)
    out["preserved_unique_fraction"] = evo_p["unique_fraction"]
    triad = arm(seeds, pat=0, f=0.14, repair="weak", reward="shared",
                remove_after=True)
    plain = arm(seeds, pat=0, f=0.14, remove_after=True)
    out["triad_event"] = triad["event"]
    out["triad_cryst"] = triad["crystallized"]
    out["triad_latency"] = triad["censored_latency"]
    out["plain_event"] = plain["event"]
    out["event_f0"] = arm(seeds, pat=0, f=0.0)["event"]
    out["removal_final"] = plain["crystallized"]
    out["removal_post"] = plain["post_final"]
    out["removal_dip_rate"] = plain["dip_rate"]
    out["removal_recovered_rate"] = plain["recovered_rate"]
    claims = {
        "T1": out["simple_mean"] - out["complex_mean"] >= 0.15
        and out["mean_f014"] - out["mean_f005"] >= 0.20,
        "T2": out["observer_diff"] == 0.0
        and out["observer_alone_event"] == 0,
        "T3": out["scattered"] - out["clustered"] >= 0.10
        and out["repair_weak"] - out["repair_random"] >= 0.02,
        "T4": out["shared"] - out["proxy"] >= 0.15
        and out["proxy_order"] >= out["shared_order"] - 0.02,
        "T5": out["scattered"] - out["c015"] >= 0.15
        and out["scattered"] - out["c015"] > out["scattered"] - out["against005"]
        and out["scattered"] - out["against005"] >= 0.05,
        "T6": out["scattered"] - out["knowing_off"] >= 0.20,
        "T7": min(out["wave_similar"], out["wave_dissimilar"]) - out["wave_none"] >= 0.20
        and out["wave_similar"] - out["wave_dissimilar"] >= 0.05
        and out["detection_auc"] >= 0.80 and out["shuffled_fp_rate"] <= 0.25,
        "T8": out["champion_eff"] - out["single_eff"] >= 0.01
        and out["evo_unique_fraction"] <= 0.60,
        "T9": out["preserved_unique_fraction"] >= 0.50
        and out["preserved_eff"] - out["single_eff"] >= 0.01
        and out["preserved_eff"] >= out["champion_eff"] - 0.60,
        "T10": out["triad_event"] >= 0.85 and out["plain_event"] >= 0.55
        and out["event_f0"] == 0
        and out["removal_final"] - out["removal_post"] >= 0.15,
    }
    out["claims"] = {k: bool(v) for k, v in claims.items()}
    out["pass"] = int(sum(claims.values()))
    return out


def main():
    results = {"primary": evaluate(SETS["primary"], 420000),
               "robustness": evaluate(SETS["robustness"], 430000)}
    with open("results_v0.2.0.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    lines = ["<!-- SPDX-License-Identifier: AGPL-3.0-only -->",
             "<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->",
             "# Results v0.2.0 corrected laws", "",
             "Classical toy / metaphor only. No SETI/life/DNA claim.", ""]
    for name, r in results.items():
        lines += [f"## {name}: {r['pass']}/10", ""]
        for k, v in r.items():
            if k not in ("claims", "evo_history"):
                lines.append(f"- {k}: {v}")
        lines += ["", "Claims: " + ", ".join(
            f"{k}={'PASS' if v else 'FAIL'}"
            for k, v in r["claims"].items()), ""]
    with open("results_v0.2.0.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for name, r in results.items():
        print(name, r["pass"], "/10", r["claims"])
        print(" simple/complex", round(r["simple_mean"], 3),
              round(r["complex_mean"], 3), "patterns",
              {k: round(v, 3) for k, v in r["patterns_f014"].items()})
        print(" wave", round(r["wave_similar"], 3),
              round(r["wave_dissimilar"], 3), round(r["wave_none"], 3),
              "auc", round(r["detection_auc"], 3))
        print(" champ eff", round(r["champion_eff"], 3), "unique",
              round(r["evo_unique_fraction"], 3), "preserved eff",
              round(r["preserved_eff"], 3), "unique",
              round(r["preserved_unique_fraction"], 3),
              "single", round(r["single_eff"], 3))
        print(" triad event/cryst", round(r["triad_event"], 3),
              round(r["triad_cryst"], 3), "plain event",
              round(r["plain_event"], 3), "removal",
              round(r["removal_final"], 3), round(r["removal_post"], 3))


if __name__ == "__main__":
    main()
