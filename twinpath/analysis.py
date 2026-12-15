"""Turn all results of one pair into tables and figures in results/<pair>/.

  report.md           every table below in one file, with the figures
  table1.csv          main comparison, next to the CTPD paper's Table 1
  table2.csv          importance weight estimation, next to the paper's Table 2
  table3.csv          the reference model, next to the paper's Table 3
  twinpath.csv        TwinPath ablation, with the development judgments used for the choice
  differences.csv     paired differences between methods on the same benchmark questions, with 95% intervals
  preference.csv      reward model wins against the SFT student and answer lengths on held-out prompts

A missing result leaves a dash, so the script also works while jobs are still running.
"""
import argparse
import csv
import math

import numpy as np

from .config import ROOT, load, read_json
from .evaluate import summary
from .judge import compare, lengths
from .paper import NAMES, TABLE1, TABLE2, TABLE3, TASKS, row

LABELS = {"teacher": "Teacher (SFT)", "teacher_dpo": "Teacher after DPO", "base": "Student", "sft": "SFT",
          "dpo": "DPO", "dpo_nll": "DPO + chosen likelihood", "tisdpo": "TIS-DPO", "ctpd_origin": "CTPD",
          "ctpd_average": "CTPD, Average", "ctpd_random": "CTPD, Random", "ctpd_student_est": "CTPD, Student est.",
          "ctpd_teacher_student": "CTPD, Teacher-student est.", "ctpd_student_ref": "CTPD, student reference",
          "tp_main": "TwinPath", "tp_joint": "TwinPath, joint normalization", "tp_pair": "TwinPath + pair loss",
          "tp_offpolicy": "TwinPath on the chosen answers"}
COLUMNS = [*TASKS, "average", "ifeval"]


def result(cfg, name):
    try:
        return summary(cfg, name)
    except FileNotFoundError:
        return {}


def cell(values, key):
    return f"{values[key]:.2f}" if key in values else "–"


def markdown(header, rows):
    lines = ["| "+" | ".join(header)+" |", "|"+"|".join(["---"]+["---:"]*(len(header)-1))+"|"]
    return "\n".join(lines+["| "+" | ".join(map(str, r))+" |" for r in rows])


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def scores(entries, paper=None):
    """Rows of benchmark scores. entries: (label, our values, paper values or None)."""
    out = []
    for label, ours, theirs in entries:
        out.append([label, *(cell(ours, c) for c in COLUMNS)])
        if theirs:
            out.append([f"{label} (CTPD paper)", *(cell(theirs, c) for c in COLUMNS)])
    return out


def documents(cfg, name, task):
    return read_json(cfg.out/"eval"/name/f"{task}.docs.json")


def difference(cfg, a, b):
    """Mean difference a - b per task with a 95% interval from paired differences on the same questions, and the
    six-task mean, whose interval treats the tasks as independent. One training seed: the interval covers the choice
    of questions, not the variation between training runs."""
    out, total, variance = {}, 0.0, 0.0
    for task in [*TASKS, "ifeval"]:
        try:
            x, y = documents(cfg, a, task), documents(cfg, b, task)
        except FileNotFoundError:
            continue
        keys = sorted(x.keys() & y.keys())
        d = 100*(np.array([x[k] for k in keys])-np.array([y[k] for k in keys]))
        error = d.std(ddof=1)/math.sqrt(len(d)) if len(d) > 1 else float("nan")
        out[task] = (d.mean(), d.mean()-1.96*error, d.mean()+1.96*error)
        if task in TASKS:
            total += d.mean()
            variance += error**2
    if all(t in out for t in TASKS):
        half = 1.96*math.sqrt(variance)/len(TASKS)
        out["average"] = (total/len(TASKS), total/len(TASKS)-half, total/len(TASKS)+half)
    return out


def contrasts(cfg):
    grid = list(vars(cfg.twinpath.grid))
    chosen = read_json(cfg.out/"select.json")["chosen"] if (cfg.out/"select.json").exists() else grid[0]
    pairs = [("tp_main", m) for m in ("sft", "dpo", "dpo_nll", "tisdpo", "ctpd_origin")]
    pairs += [("ctpd_origin", m) for m in ("sft", "tisdpo")]
    pairs += [(f"ctpd_{v}", "ctpd_origin") for v in ("average", "random", "student_est", "teacher_student", "student_ref")]
    pairs += [("tp_joint", chosen), ("tp_offpolicy", chosen), ("tp_pair", chosen), ("tp_main", chosen)]
    return pairs, chosen


def accuracy(cfg):
    """Share of held-out labelled pairs where a trained model raised the chosen answer more than the rejected one."""
    from .score import read_scores
    out = {}
    for side, role in (("teacher", "pos"), ("teacher", "neg"), ("student", "pos"), ("student", "neg")):
        try:
            own, base = read_scores(cfg, side, role, "cal"), read_scores(cfg, side, "sft", "cal")
        except FileNotFoundError:
            continue
        margin = np.array([(own["chosen"][i].sum()-base["chosen"][i].sum())-(own["rejected"][i].sum()-base["rejected"][i].sum())
                           for i in range(len(own["chosen"]))])
        out[f"{side} {role}"] = (float((margin > 0).mean()+.5*(margin == 0).mean()), len(margin))
    return out


def figures(cfg, folder, table2, gains, preference, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blue, orange, ink, soft, line = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft,
                         "ytick.color": ink, "axes.edgecolor": line, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "figure.facecolor": "white"})
    out = []

    def finish(fig, name):
        fig.savefig(folder/f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        out.append(name)

    def dots(ax, x, y, color, label=None):
        ax.plot(x, y, "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=label,
                linestyle="none", zorder=3)

    rows = [(label, ours.get("average"), theirs["average"] if theirs else None) for label, ours, theirs in table2]
    if any(ours is not None for _, ours, _ in rows):
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        for y, (label, ours, theirs) in enumerate(rows):
            ax.axhline(y, color=line, linewidth=1, zorder=1)
            if theirs is not None:
                dots(ax, [theirs], [y], orange, "CTPD paper" if y == 0 else None)
                ax.annotate(f"{theirs:.1f}", (theirs, y), xytext=(0, -15), textcoords="offset points", ha="center",
                            color=soft, fontsize=8.5)
            if ours is not None:
                dots(ax, [ours], [y], blue, "this repository" if y == 0 else None)
                ax.annotate(f"{ours:.1f}", (ours, y), xytext=(0, 8), textcoords="offset points", ha="center",
                            color=ink, fontsize=8.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_ylim(len(rows)-.4, -.7)
        ax.grid(axis="x", color=line, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlabel("mean of the six benchmarks (%)")
        ax.set_title("How the weights of CTPD are estimated (Table 2)", loc="left", fontsize=11)
        if any(theirs is not None for *_, theirs in rows):   # one series needs no legend, the title names it
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2, frameon=False, fontsize=9)
        finish(fig, "table2")

    tasks = [t for t in [*TASKS, "average"] if t in gains]
    if tasks:
        fig, ax = plt.subplots(figsize=(7.5, 2.9))
        for y, t in enumerate(tasks):
            mean, low, high = gains[t]
            ax.plot([low, high], [y, y], color=blue, linewidth=2, solid_capstyle="round", zorder=2)
            dots(ax, [mean], [y], blue)
            ax.annotate(f"{mean:+.1f}", (high, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                        color=ink)
        ax.axvline(0, color=soft, linewidth=1.5, dashes=(4, 2.7), zorder=1)
        ax.set_yticks(range(len(tasks)), [NAMES[t] for t in tasks])
        ax.invert_yaxis()
        ax.grid(axis="x", color=line, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlabel("points, TwinPath minus SFT on the same questions, 95% interval")
        ax.set_title("What TwinPath adds to the SFT student", loc="left", fontsize=11)
        finish(fig, "gains")

    if preference:
        names = list(preference)
        fig, ax = plt.subplots(figsize=(7.5, .45*len(names)+1.1))
        for y, name in enumerate(names):
            s = preference[name]
            ax.plot([s["p10"], s["p90"]], [y, y], color=blue, linewidth=2, solid_capstyle="round", zorder=2)
            dots(ax, [s["median tokens"]], [y], blue)
            ax.annotate(f"{s['median tokens']:.0f}", (s["median tokens"], y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=ink)
        ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
        ax.invert_yaxis()
        ax.set_ylim(len(names)-.4, -.7)
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=line, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_xlabel("tokens per answer on held-out prompts: median, 10th to 90th percentile")
        ax.set_title("Answer length", loc="left", fontsize=11)
        finish(fig, "lengths")

    if paths:
        from scipy.stats import spearmanr
        length = np.array(paths["length"])
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for ax, key, title in ((axes[0], "raw", "Raw score: sum of the teacher shift"),
                               (axes[1], "centred", "Centred score: shift minus its mean under the student")):
            y = np.array(paths[key])
            ax.plot(length, y, "o", color=blue, markersize=3.5, alpha=.45, markeredgewidth=0, linestyle="none")
            ax.axhline(0, color=soft, linewidth=1.5, dashes=(4, 2.7), zorder=1)
            ax.grid(axis="y", color=line, linewidth=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlabel("answer length (tokens)")
            ax.set_title(f"{title}\nrank correlation with length {spearmanr(length, y).statistic:+.2f}", loc="left", fontsize=10)
        axes[0].set_ylabel("path score (nats)")
        fig.tight_layout()
        finish(fig, "path_scores")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    folder = ROOT/"results"/cfg.pair
    folder.mkdir(parents=True, exist_ok=True)
    grid = vars(cfg.twinpath.grid)
    paper = {k: row(v) for k, v in TABLE1[cfg.paper].items()}
    theirs = {"teacher": "Teacher", "base": "Student", "sft": "SFT", "dpo": "DPO", "tisdpo": "TIS-DPO", "ctpd_origin": "CTPD"}
    ours = {name: result(cfg, name) for name in [*LABELS, *grid]}
    header = ["Method", *(NAMES[c] for c in COLUMNS)]
    sections = [f"# Results: {cfg.title}",
                "Percentages. The CTPD paper used other teacher and SFT checkpoints, so compare rows within this "
                "repository first. One seed for every run. The intervals cover the choice of benchmark questions, not "
                "the variation between training runs."]

    def table(name, title, entries, text):
        rows = scores(entries)
        write_csv(folder/f"{name}.csv", header, rows)
        sections.extend([f"## {title}", text, markdown(header, rows)])

    main_rows = ["teacher", "teacher_dpo", "base", "sft", "dpo", "dpo_nll", "tisdpo", "ctpd_origin", "tp_main"]
    table("table1", "Main comparison (Table 1 of the CTPD paper)",
          [(LABELS[n], ours[n], paper.get(theirs.get(n))) for n in main_rows],
          "DPO + chosen likelihood has no teacher: it shows how much of a gain needs one.")

    variants = {"Origin": "ctpd_origin", "Random": "ctpd_random", "Average": "ctpd_average",
                "Student est.": "ctpd_student_est", "Teacher-student est.": "ctpd_teacher_student"}
    second = [(label, ours[name], row(TABLE2[label]) if cfg.paper == "14b8b" else None) for label, name in variants.items()]
    table("table2", "Importance weight estimation (Table 2 of the CTPD paper)", second,
          "The paper reports this table for Qwen2.5-14B → Llama-3.1-8B only.")
    third = [("Teacher reference (origin)", ours["ctpd_origin"]), ("Student reference", ours["ctpd_student_ref"])]
    table("table3", "Reference model (Table 3 of the CTPD paper)",
          [(label, values, row(TABLE3[label]) if cfg.paper == "14b8b" else None) for label, values in third],
          "Same weights, with the SFT student instead of the SFT teacher as the reference.")

    selection = read_json(cfg.out/"select.json") if (cfg.out/"select.json").exists() else None
    names = [*grid, "tp_joint", "tp_offpolicy", "tp_pair", "tp_main"]
    labels = {g: f"α = {v.alpha:g}, KD = {v.kd:g}" for g, v in grid.items()}
    if selection:
        labels[selection["chosen"]] += " (chosen on dev)"
    dev = selection["table"] if selection else {}
    rows = [[labels.get(n, LABELS[n] if n in LABELS else n), *(cell(ours[n], c) for c in COLUMNS),
             f"{100*dev[n]['win at equal length']:.1f}" if n in dev else "–",
             f"{dev[n]['length ratio']:.2f}" if n in dev else "–"] for n in names]
    twin_header = [*header, "Dev win at equal length", "Dev length / SFT"]
    write_csv(folder/"twinpath.csv", twin_header, rows)
    sections.extend(["## TwinPath ablation",
                     "The first four rows train on the same answers sampled from the SFT student, a quarter of the "
                     "prompts. The choice uses the reward model on development prompts, never these benchmarks. Joint "
                     "normalization, chosen answers and the pair loss then change one thing each. The last row runs "
                     "the chosen setting on all prompts in on-policy rounds.", markdown(twin_header, rows)])

    pairs, chosen = contrasts(cfg)
    lines, gains = [], {}
    for a, b in pairs:
        found = difference(cfg, a, b)
        if not found:
            continue
        if (a, b) == ("tp_main", "sft"):
            gains = found
        name = lambda n: labels.get(n, LABELS.get(n, n))
        lines.append([f"{name(a)} − {name(b)}",
                      *(f"{found[c][0]:+.2f} [{found[c][1]:+.2f}, {found[c][2]:+.2f}]" if c in found else "–"
                        for c in COLUMNS)])
    write_csv(folder/"differences.csv", ["Difference", *(NAMES[c] for c in COLUMNS)], lines)
    sections.extend(["## Paired differences", "Points with 95% intervals from the same questions. Many comparisons are "
                     "shown, so single intervals that exclude zero are weak evidence.",
                     markdown(["Difference", *(NAMES[c] for c in COLUMNS)], lines)])

    preference = {}
    files = {p.name.split(".")[1]: p for p in (cfg.out/"judge").glob("test.*.json") if not p.name.endswith("answers.json")}
    if "sft" in files:
        reference = read_json(files["sft"])
        for name in ["sft", "dpo", "dpo_nll", "tisdpo", "ctpd_origin", "tp_main"]:
            if name in files:
                judged = read_json(files[name])
                preference[name] = lengths(judged) | (compare(judged, reference) if name != "sft" else {})
    pref_rows = [[LABELS[n], f"{100*s['win']:.1f} ± {100*s['se']:.1f}" if "win" in s else "–",
                  f"{100*s['win at equal length']:.1f}" if "win" in s else "–", f"{s['median tokens']:.0f}",
                  f"{100*s['ended']:.1f}", f"{100*s['at most 5 tokens']:.1f}"] for n, s in preference.items()]
    pref_header = ["Method", "Win vs SFT", "Win at equal length", "Median tokens", "Answers ended", "At most 5 tokens"]
    write_csv(folder/"preference.csv", pref_header, pref_rows)
    sections.extend(["## Preference on held-out prompts",
                     f"{cfg.judge.model}, which takes no part in training. Ties count half. One answer per prompt at "
                     f"temperature {cfg.judge.temperature:g}.", markdown(pref_header, pref_rows)])

    diagnostics = []
    for key, (value, n) in accuracy(cfg).items():
        diagnostics.append([f"Held-out pairs where {key} raised the chosen answer more", f"{100*value:.1f}% of {n}"])
    if (cfg.out/"weights/summary.json").exists():
        w = read_json(cfg.out/"weights/summary.json")
        diagnostics.append(["Spans of one student token", f"{100*w['single-token share']:.1f}%"])
        for v, c in w["clamped"].items():
            diagnostics.append([f"{v}: log ratios clamped below / above", f"{100*c['below']:.1f}% / {100*c['above']:.1f}%"])
    for f in sorted((cfg.out/"reads").glob("*.json")):
        r = read_json(f)
        diagnostics.append([f"Teacher mass in the stored events, {f.stem}",
                            f"mean {r['SFT mass covered']['mean']:.4f}, 1st percentile {r['SFT mass covered']['p1']:.3f}"])
    for f in sorted((cfg.out/"logs").glob("*.summary.json")):
        s = read_json(f)
        extra = f", learned {100*s['unseen']['absorbed']:.1f}% of the target on unseen prompts" if s.get("unseen") else ""
        diagnostics.append([f"Training {s['job']}", f"{s['updates']} updates, {s['seconds']/3600:.2f} h, "
                            f"peak {s['peak_gb'] or 0:.0f} GB{extra}"])
    write_csv(folder/"diagnostics.csv", ["Quantity", "Value"], diagnostics)
    sections.extend(["## Diagnostics", markdown(["Quantity", "Value"], diagnostics)])

    paths = read_json(cfg.out/"logs/path_scores.json") if (cfg.out/"logs/path_scores.json").exists() else None
    drawn = figures(cfg, folder, second, gains, preference, paths)
    captions = {"table2": "Table 2 against the paper", "gains": "TwinPath minus SFT per benchmark",
                "lengths": "Answer lengths on held-out prompts",
                "path_scores": "Path scores and length on answers sampled from the SFT student"}
    sections.extend([f"![{captions[name]}]({name}.png)" for name in drawn])
    (folder/"report.md").write_text("\n\n".join(sections)+"\n", encoding="utf-8")
    print("\n\n".join(sections), flush=True)


if __name__ == "__main__":
    main()
