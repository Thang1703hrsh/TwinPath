"""Use development prompts for two-path selection, baseline tuning and the final choice.

Rank by the worst of ordinary, length-adjusted and completion-first wins. Only the best eligible
complete run can be recommended. The quality profile also checks matched KD and development labels.
"""
import argparse

import numpy as np

from .config import (CONTROLS, TWINPATH_CANDIDATES, control_trials, dense_candidates, load, pilot_options,
                     quality, read_json, write_json)
from .judge import compare, lengths

METRICS = ("win", "win at equal length", "win completion first")


def choose(candidates, rows, reference, rule):
    """rows: {name: judged answers}. Returns the choice and the full table."""
    base = lengths(reference)
    table = {}
    for name in candidates:
        own = lengths(rows[name])
        stats = compare(rows[name], reference)
        ratio = own["median tokens"]/max(1.0, base["median tokens"])
        drop = base["ended"]-own["ended"]
        short = own["at most 5 tokens"]-base["at most 5 tokens"]
        passes = (rule.min_length_ratio <= ratio <= rule.max_length_ratio
                  and drop <= rule.max_completion_drop + 1e-12
                  and short <= getattr(rule, "max_short_increase", 1.) + 1e-12)
        table[name] = stats | own | {"length ratio": ratio, "completion drop": drop,
                                     "short increase": short, "passes": bool(passes),
                                     "score": min(stats[key] for key in METRICS)}
    passing = [n for n in candidates if table[n]["passes"]]
    best = max(passing or candidates, key=lambda n: table[n]["score"])
    return best, bool(passing), table


def label_checks(odds, candidates, controls):
    """Check changes in preferred-answer odds relative to SFT on paired development prompts."""
    base = odds["sft"]
    n = len(base)
    hits = {}
    for name, values in odds.items():
        if values.keys() != base.keys():
            raise ValueError(f"Mismatched development preference IDs for {name}")
        delta = np.array([values[i]-base[i] for i in base])
        if not np.isfinite(delta).all():
            raise ValueError(f"Invalid development preference scores for {name}")
        hits[name] = .5 + .5*np.sign(delta)
    opponents = {"tp_kd": "tp_kd", **{key: entry["chosen"] for key, entry in controls.items()}}
    checks = {}
    for name in candidates:
        own = hits[name]
        gaps = {}
        for key, other in opponents.items():
            diff = own-hits[other]
            gaps[key] = {"gap": float(diff.mean()) if n else None,
                         "se": float(diff.std(ddof=1)/np.sqrt(n)) if n > 1 else None}
        # Conservative screening heuristics, not post-selection significance tests.
        agreement = float(own.mean()) if n else None
        kd = gaps["tp_kd"]
        passed = n < 30 or (agreement >= .5-1/np.sqrt(n) and kd["gap"] >= -.02-2*kd["se"])
        checks[name] = {"pairs": n, "agreement": agreement, "vs": gaps, "active": n >= 30, "passes": bool(passed)}
    return checks


def choose_final(rows, rule, trials=None, odds=None):
    """Compare complete runs on identical dev prompts, before reading any test results."""
    names = [name for name in TWINPATH_CANDIDATES if name in rows]
    controls = {}
    for name, rates in (trials or {}).items():
        chosen, passed, results = choose(list(rates), rows, rows["sft"], rule)
        controls[name] = {"chosen": chosen, "lr": rates[chosen], "passed guardrails": passed,
                          "rates": rates, "table": results}
    _, _, table = choose(names, rows, rows["sft"], rule)
    checks = label_checks(odds, names, controls) if odds is not None else {}
    for name, line in table.items():
        opponents = {key: compare(rows[name], rows[controls[key]["chosen"] if controls else key])
                     for key in CONTROLS if key in rows}
        if checks:
            opponents["tp_kd"] = compare(rows[name], rows["tp_kd"])
            line["labels"] = checks[name]
            line["passes"] = line["passes"] and checks[name]["passes"]
        line["vs"] = opponents
        line["score"] = min(stats[metric] for stats in (line, *opponents.values())
                            for metric in METRICS)
    eligible = [name for name in names if table[name]["passes"]]
    best = max(eligible, key=lambda name: table[name]["score"], default=None)
    diagnostics = {f"{a} vs {b}": compare(rows[a], rows[b])
                   for a, b in (("teacher_dpo", "teacher"), ("tp_main", "tp_kd"), ("tp_full", "tp_main"))
                   if a in rows and b in rows}
    return {"chosen": best, "table": table, "rule": vars(rule), "controls": controls,
            "diagnostics": diagnostics, "metrics": METRICS,
            "ahead of all controls on dev": best is not None and table[best]["score"] > .5}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    if args.final:
        trials = {base: control_trials(cfg, base) for base in CONTROLS}
        names = ["sft", *(name for group in trials.values() for name in group), *TWINPATH_CANDIDATES,
                 "tp_kd", "teacher", "teacher_dpo"]
        rows = {name: read_json(cfg.out/"judge"/f"dev.{name}.json") for name in names}
        odds = None
        if quality(cfg):
            odds = {n: read_json(cfg.out/"judge"/"dev_labels"/f"{n}.json")
                    for n in names if not n.startswith("teacher")}
            if not odds["sft"].keys() <= {str(r["id"]) for r in rows["sft"]}:
                raise ValueError("Development preference IDs outside the judged split")
        result = choose_final(rows, cfg.selection, trials, odds)
        write_json(cfg.out/"select_final.json", result)
        print("Final development choice", result, flush=True)
        return
    candidates = dense_candidates(cfg)
    rows = {name: read_json(cfg.out/"judge"/f"dev.{name}.json") for name in [*candidates, "sft"]}
    best, passed, table = choose(candidates, rows, rows["sft"], cfg.selection)
    result = {"chosen": best, **pilot_options(cfg, best), "passed guardrails": passed, "rule": vars(cfg.selection),
              "reference": lengths(rows["sft"]), "table": table, "metrics": METRICS}
    if quality(cfg):
        result["calibration"] = read_json(cfg.out/"calibration.json")
        result["fixed paths"] = {f"{a} vs {b}": compare(rows[a], rows[b])
                                 for a, b in (("tp_post", "tp_pre"), ("tp_calibrated", "tp_pre"),
                                              ("tp_calibrated", "tp_post"))}
    write_json(cfg.out/"select.json", result)
    for name, line in table.items():
        print(name, "CHOSEN" if name == best else "", {k: round(v, 3) if isinstance(v, float) else v
                                                       for k, v in line.items()}, flush=True)
    if not passed:
        print("WARNING: no candidate passed the guardrails. The best one was still chosen. Check the lengths.", flush=True)


if __name__ == "__main__":
    main()
