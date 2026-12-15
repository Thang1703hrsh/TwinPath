"""Choose alpha and kd on development prompts, with a rule fixed before any result exists.

Candidates are the grid models, all trained on the same sampled answers. Each answers the dev prompts, and an
independent reward model compares the answers with the SFT student's. The winner is the candidate with the highest
win rate at equal length among those that pass the guardrails: median length between min_length_ratio and
max_length_ratio times the SFT student's, and at most max_completion_drop fewer finished answers. The benchmarks of
the final tables play no part.
"""
import argparse

from .config import load, read_json, write_json
from .judge import compare, lengths


def choose(candidates, rows, reference, rule):
    """rows: {name: judged answers}. Returns the choice and the full table."""
    base = lengths(reference)
    table = {}
    for name in candidates:
        own = lengths(rows[name])
        stats = compare(rows[name], reference)
        ratio = own["median tokens"]/max(1.0, base["median tokens"])
        drop = base["ended"]-own["ended"]
        table[name] = stats | own | {"length ratio": ratio, "completion drop": drop,
                                     "passes": bool(rule.min_length_ratio <= ratio <= rule.max_length_ratio
                                                    and drop <= rule.max_completion_drop)}
    passing = [n for n in candidates if table[n]["passes"]]
    best = max(passing or candidates, key=lambda n: table[n]["win at equal length"])
    return best, bool(passing), table


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    grid = vars(cfg.twinpath.grid)
    rows = {name: read_json(cfg.out/"judge"/f"dev.{name}.json") for name in [*grid, "sft"]}
    best, passed, table = choose(list(grid), rows, rows["sft"], cfg.selection)
    result = {"chosen": best, **vars(grid[best]), "passed guardrails": passed, "rule": vars(cfg.selection),
              "reference": lengths(rows["sft"]), "table": table}
    write_json(cfg.out/"select.json", result)
    for name, line in table.items():
        print(name, "CHOSEN" if name == best else "", {k: round(v, 3) if isinstance(v, float) else v
                                                       for k, v in line.items()}, flush=True)
    if not passed:
        print("WARNING: no candidate passed the guardrails. The best one was still chosen. Check the lengths.", flush=True)


if __name__ == "__main__":
    main()
