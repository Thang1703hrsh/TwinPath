"""Compare the chosen teacher, student and SFT model with the matching rows of the CTPD paper.

The long training only starts if each model reaches the paper's six-task average, less a margin of one standard error
of that average. Every benchmark is printed, so a model that meets the average but falls behind on one task is
visible too.
"""
import argparse
import math
import sys

from .config import load, read_json, write_json
from .evaluate import summary
from .paper import NAMES, TABLE1, TASKS, row

ROLES = {"teacher": "Teacher", "base": "Student", "sft": "SFT"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    report, passed = {}, True
    for name, label in ROLES.items():
        ours, paper = summary(cfg, name), row(TABLE1[cfg.paper][label])
        errors = [100*(read_json(cfg.out/"eval"/name/f"{t}.json")["stderr"] or 0) for t in TASKS]
        margin = math.sqrt(sum(e*e for e in errors))/len(TASKS)
        ok = ours["average"] >= paper["average"]-margin
        passed &= ok
        report[name] = {"model": {"teacher": cfg.teacher, "base": cfg.student_base, "sft": cfg.student_sft}[name],
                        "ours": ours, "paper": paper, "margin": margin, "passes": ok}
        print(f"{label} {report[name]['model']}", flush=True)
        for t in [*TASKS, "average"]:
            print(f"  {NAMES[t]:<11} ours {ours[t]:6.2f}   paper {paper[t]:6.2f}   {ours[t]-paper[t]:+.2f}", flush=True)
        print(f"  {'PASS' if ok else 'BELOW THE PAPER'} (margin {margin:.2f})", flush=True)
    write_json(cfg.out/"results"/"model_check.json", report | {"passed": passed})
    if not passed:
        print("A chosen model is below the paper's row. Choose another one in configs/, or run with --skip-check.",
              flush=True)
        if not cfg.eval.limit:   # the smoke test scores a handful of questions, which decides nothing
            sys.exit(3)


if __name__ == "__main__":
    main()
