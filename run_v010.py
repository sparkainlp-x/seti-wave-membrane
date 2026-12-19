# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json
import numpy as np
from seti import (PATTERN_NAMES, arm, auc, confirmed_efficiency, evolve,
                  pattern, run)

SETS = {"primary": list(range(300000, 300048)),
        "robustness": list(range(310000, 310048))}


def evaluate(seeds, evo_base):
    out = {}
    pats14 = [arm(seeds, pat=p, f=0.14) for p in range(6)]
    pats05 = [arm(seeds, pat=p, f=0.05) for p in range(6)]
    out["patterns_f014"] = {PATTERN_NAMES[p]: pats14[p]["crystallized"]
                            for p in range(6)}
    out["patterns_f005"] = {PATTERN_NAMES[p]: pats05[p]["crystallized"]
                            for p in range(6)}
    out["mean_f014"] = float(np.mean([a["crystallized"] for a in pats14]))
    out["mean_f005"] = float(np.mean([a["crystallized"] for a in pats05]))
    obs = arm(seeds, pat=0, f=0.11, observer=True)
    noobs = arm(seeds, pat=0, f=0.11, observer=False)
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
    # wave communication: similar donor = vertical stripes (corr with
    # vertical-half >0), dissimilar = horizontal half (corr ~0)
    out["wave_similar"] = arm(seeds, pat=0, f=0.08, wave_amp=0.6,
                              wave_pat=5)["crystallized"]
    out["wave_dissimilar"] = arm(seeds, pat=0, f=0.08, wave_amp=0.6,
                                 wave_pat=1)["crystallized"]
    out["wave_none"] = arm(seeds, pat=0, f=0.08)["crystallized"]
    # detection: random init + wave signal vs random init noise only
    sig = [run(s, pat=0, f=0.0, init="random", wave_amp=0.6, wave_pat=0,
               c=0.0) for s in seeds]
    noi = [run(s, pat=0, f=0.0, init="random", c=0.0) for s in seeds]
    out["detection_auc"] = auc([r["score"] for r in sig],
                               [r["score"] for r in noi])
    rng = np.random.default_rng(seeds[0])
    fp = []
    for r in noi:
        h = pattern(0).ravel()
        shuffled = rng.permutation(h)
        fp.append(np.corrcoef(r["x"].ravel(), shuffled)[0, 1] > 0.30)
    out["shuffled_fp_rate"] = float(np.mean(fp))
    out["signal_score"] = float(np.mean([r["score"] for r in sig]))
    out["noise_score"] = float(np.mean([r["score"] for r in noi]))
    # generations
    evo = evolve(evo_base)
    champ = evo["champion"]
    eval_seeds = seeds  # fresh vs evolution seeds (evo_base far away)
    rs = [run(s, pat=0, f=champ[0], dwell=champ[1], repair=champ[2],
              reward=champ[3], knowing=champ[4]) for s in eval_seeds]
    champ_eff = float(np.mean([confirmed_efficiency(
        r["crystallized"], r["event"], champ[0], champ[1]) for r in rs]))
    rs1 = [run(s, pat=0, f=0.11, dwell=8) for s in eval_seeds]
    single_eff = float(np.mean([confirmed_efficiency(
        r["crystallized"], r["event"], 0.11, 8) for r in rs1]))
    out["champion"] = [champ[0], champ[1], champ[2], champ[3], champ[4]]
    out["champion_cryst"] = float(np.mean([r["crystallized"] for r in rs]))
    out["champion_eff"] = champ_eff
    out["single_eff"] = single_eff
    out["evo_unique_fraction"] = evo["unique_fraction"]
    out["evo_history"] = evo["history"]
    # event + removal
    ev = arm(seeds, pat=0, f=0.14, remove_after=True)
    out["event_f014"] = ev["event"]
    out["event_latency_f014"] = ev["censored_latency"]
    out["event_f0"] = arm(seeds, pat=0, f=0.0)["event"]
    out["removal_final"] = ev["crystallized"]
    out["removal_post"] = ev["post_final"]
    out["removal_dip_rate"] = ev["dip_rate"]
    out["removal_recovered_rate"] = ev["recovered_rate"]
    claims = {
        "S1": out["mean_f014"] - out["mean_f005"] >= 0.20
        and min(out["patterns_f014"].values()) >= 0.30,
        "S2": out["observer_diff"] == 0.0 and out["observer_alone_event"] == 0,
        "S3": out["scattered"] - out["clustered"] >= 0.10,
        "S4": out["repair_weak"] - out["repair_random"] >= 0.02,
        "S5": out["shared"] - out["proxy"] >= 0.15
        and out["proxy_order"] >= out["shared_order"] - 0.02,
        "S6": out["scattered"] - out["against005"] >= 0.10
        and out["scattered"] - out["c015"] >= 0.10,
        "S7": out["scattered"] - out["knowing_off"] >= 0.20,
        "S8": out["wave_similar"] - out["wave_dissimilar"] >= 0.10
        and out["detection_auc"] >= 0.80
        and out["shuffled_fp_rate"] <= 0.25,
        "S9": champ_eff - single_eff >= 0.01
        and evo["unique_fraction"] >= 0.50,
        "S10": out["event_f014"] >= 0.70 and out["event_f0"] == 0
        and out["removal_final"] - out["removal_post"] >= 0.15,
    }
    out["claims"] = {k: bool(v) for k, v in claims.items()}
    out["pass"] = int(sum(claims.values()))
    return out


def main():
    results = {"primary": evaluate(SETS["primary"], 400000),
               "robustness": evaluate(SETS["robustness"], 410000)}
    with open("results_v0.1.0.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    lines = ["<!-- SPDX-License-Identifier: AGPL-3.0-only -->",
             "<!-- Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP) -->",
             "# Results v0.1.0", "",
             "Classical toy / metaphor only. No SETI/life/DNA claim.", ""]
    for name, r in results.items():
        lines += [f"## {name}: {r['pass']}/10", ""]
        for k, v in r.items():
            if k not in ("claims", "evo_history"):
                lines.append(f"- {k}: {v}")
        lines += ["", "Claims: " + ", ".join(
            f"{k}={'PASS' if v else 'FAIL'}"
            for k, v in r["claims"].items()), ""]
    with open("results_v0.1.0.md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    for name, r in results.items():
        print(name, r["pass"], "/10", r["claims"])
        print(" patterns14", {k: round(v, 3)
                              for k, v in r["patterns_f014"].items()})
        print(" scat/clust", round(r["scattered"], 3),
              round(r["clustered"], 3), "repair",
              round(r["repair_weak"], 3), round(r["repair_random"], 3),
              "shared/proxy", round(r["shared"], 3), round(r["proxy"], 3),
              "against/c015/knowoff", round(r["against005"], 3),
              round(r["c015"], 3), round(r["knowing_off"], 3))
        print(" wave sim/diss/none", round(r["wave_similar"], 3),
              round(r["wave_dissimilar"], 3), round(r["wave_none"], 3),
              "auc", round(r["detection_auc"], 3), "fp",
              round(r["shuffled_fp_rate"], 3))
        print(" champ", r["champion"], round(r["champion_cryst"], 3),
              round(r["champion_eff"], 4), "single_eff",
              round(r["single_eff"], 4), "unique",
              round(r["evo_unique_fraction"], 3))
        print(" event", round(r["event_f014"], 3), "removal",
              round(r["removal_final"], 3), round(r["removal_post"], 3))


if __name__ == "__main__":
    main()
