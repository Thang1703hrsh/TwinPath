"""Use development prompts for two-path selection, baseline tuning and the final choice.

Rank by the worst of ordinary, length-adjusted and completion-first wins. Only the best eligible
complete run can be recommended. The matched KD and teacher comparisons are diagnostics.
"""
import argparse

from .config import CONTROLS, TWINPATH_CANDIDATES, control_trials, dense_candidates, load, read_json, write_json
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


def choose_final(rows, rule, trials=None):
    """Compare complete runs on identical dev prompts, before reading any test results."""
    names = [name for name in TWINPATH_CANDIDATES if name in rows]
    controls = {}
    for name, rates in (trials or {}).items():
        chosen, passed, results = choose(list(rates), rows, rows["sft"], rule)
        controls[name] = {"chosen": chosen, "lr": rates[chosen], "passed guardrails": passed,
                          "rates": rates, "table": results}
    _, _, table = choose(names, rows, rows["sft"], rule)
    for name, line in table.items():
        opponents = {key: compare(rows[name], rows[controls[key]["chosen"] if controls else key])
                     for key in CONTROLS if key in rows}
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
        result = choose_final(rows, cfg.selection, trials)
        write_json(cfg.out/"select_final.json", result)
        print("Final development choice", result, flush=True)
        return
    grid = vars(cfg.twinpath.grid)
    candidates = dense_candidates(cfg)
    rows = {name: read_json(cfg.out/"judge"/f"dev.{name}.json") for name in [*candidates, "sft"]}
    best, passed, table = choose(candidates, rows, rows["sft"], cfg.selection)
    result = {"chosen": best, **vars(grid[best]), "passed guardrails": passed, "rule": vars(cfg.selection),
              "reference": lengths(rows["sft"]), "table": table, "metrics": METRICS}
    write_json(cfg.out/"select.json", result)
    for name, line in table.items():
        print(name, "CHOSEN" if name == best else "", {k: round(v, 3) if isinstance(v, float) else v
                                                       for k, v in line.items()}, flush=True)
    if not passed:
        print("WARNING: no candidate passed the guardrails. The best one was still chosen. Check the lengths.", flush=True)


if __name__ == "__main__":
    main()
