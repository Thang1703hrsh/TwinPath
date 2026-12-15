"""Compare starting checkpoints on the configured paper tasks. Only a complete six-task run can gate training."""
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
    tasks = cfg.eval.tasks
    complete = set(tasks) == set(TASKS) and not cfg.eval.limit
    report, passed = {}, True
    for name, label in ROLES.items():
        ours, paper = summary(cfg, name), row(TABLE1[cfg.paper][label])
        errors = [100*(read_json(cfg.out/"eval"/name/f"{t}.json")["stderr"] or 0) for t in tasks]
        margin = math.sqrt(sum(e*e for e in errors))/len(tasks)
        means = [sum(scores[t] for t in tasks)/len(tasks) for scores in (ours, paper)]
        ok = means[0] >= means[1]-margin
        passed &= ok
        compared = [*tasks, "average"] if "average" in ours else tasks
        report[name] = {"model": {"teacher": cfg.teacher, "base": cfg.student_base, "sft": cfg.student_sft}[name],
                        "ours": ours, "paper": {t: paper[t] for t in compared}, "margin": margin, "passes": ok}
        print(f"{label} {report[name]['model']}", flush=True)
        for t in compared:
            print(f"  {NAMES[t]:<11} ours {ours[t]:6.2f}   paper {paper[t]:6.2f}   {ours[t]-paper[t]:+.2f}", flush=True)
        print(f"  {'PASS' if ok else 'BELOW THE PAPER'} (margin {margin:.2f})", flush=True)
    write_json(cfg.out/"results"/"model_check.json", report | {"passed": passed, "tasks": tasks, "gating": complete})
    if not complete:
        print("Partial evaluation. The comparison is diagnostic.", flush=True)
    elif not passed:
        print("A chosen model is below the paper's row. Choose another one in configs/, or run with --skip-check.",
              flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
