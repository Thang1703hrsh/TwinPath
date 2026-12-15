"""Span weights and reference values for the CTPD family of losses.

For every answer of every labelled pair, a variant gives one weight per student token (all tokens of a span share it)
and one reference value R = sum over spans of weight * reference log probability. With the student's token log
probabilities, the weighted log ratio of CTPD is then

    r(x, y) = sum_j w_j log pi(s_j) - R,      loss = -log sigmoid(beta (r(x, y_w) - r(x, y_l))).

Span weights follow Section 3.4 of the CTPD paper: w = k exp(mu * clamp(z, L, U)) with z the log ratio of the positive
and the negative model on the span, mu = 1 for the chosen and -1 for the rejected answer. The variants differ in z:

  origin            teacher after DPO over teacher after reversed DPO (the paper's method)
  average           the origin weight divided by the number of student tokens in the span
  random            weights drawn uniformly from (-1, 1), as in the paper, with the fixed seed
  student_est       student after DPO over student after reversed DPO
  teacher_student   teacher SFT over student SFT
  student_ref       origin weights, but the student SFT instead of the teacher SFT as the reference (Table 3)
  tisdpo            student_est weights per token and the student reference: the TIS-DPO baseline
"""
import argparse

import numpy as np

from .config import CTPD_VARIANTS, load, write_json
from .events import EventMap
from .score import read_scores, untied
from .spans import align, totals
from .text import answer_ids, stop_ids, tokenizer

VARIANTS = (*CTPD_VARIANTS, "tisdpo")


def event_map(cfg):
    """Byte lengths need no model, so the output-layer sizes are taken from the vocabularies."""
    student, teacher = tokenizer(cfg.student_sft), tokenizer(cfg.teacher)
    return EventMap(student, teacher, student_size=len(student), teacher_size=len(teacher),
                    student_stops=stop_ids(cfg.student_sft), teacher_stops=stop_ids(cfg.teacher))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--origin-only", action="store_true", help="skip estimates requiring trained student scorers")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    w = cfg.weights
    student, teacher = tokenizer(cfg.student_sft), tokenizer(cfg.teacher)
    events = event_map(cfg)
    student_bytes, teacher_bytes = events.byte_lengths("student"), events.byte_lengths("teacher")
    rows = untied(cfg, "train")
    variants = ("origin",) if args.origin_only else VARIANTS
    sides = ("teacher",) if args.origin_only else ("teacher", "student")
    lp = {(side, role): read_scores(cfg, side, role, "train") for side in sides for role in ("sft", "pos", "neg")}
    out = {v: {f"{key}_{x}": [] for key in ("chosen", "rejected") for x in ("w", "n", "ref")} for v in variants}
    rng = np.random.default_rng(cfg.train_seed)
    stats = {"spans": 0, "single-token spans": 0, "clamped": {v: [0, 0] for v in variants if v != "random"}, "z": {}}
    samples = {v: [] for v in ("origin", "student_est", "teacher_student") if v in variants}

    def weigh(z, mu):
        return w.k*np.exp(mu*np.clip(z, w.low, w.high))

    for i, row in enumerate(rows):
        for key, mu in (("chosen", w.mu), ("rejected", -w.mu)):
            sids, tids = answer_ids(student, row[key]), answer_ids(teacher, row[key])
            s_span, t_span, count = align(sids, tids, student_bytes, teacher_bytes, cfg.data.max_answer)
            size = np.bincount(s_span, minlength=count)
            T = lambda role: totals(lp["teacher", role][key][i], t_span, count)
            teacher_sft = T("sft")
            z = {"origin": T("pos")-T("neg")}
            span = {"origin": weigh(z["origin"], mu)}
            refs = {"origin": teacher_sft}
            if not args.origin_only:
                S = lambda role: totals(lp["student", role][key][i], s_span, count)
                student_sft = S("sft")
                z["student_est"] = S("pos")-S("neg")
                z["teacher_student"] = teacher_sft-student_sft
                span["student_est"] = weigh(z["student_est"], mu)
                span["teacher_student"] = weigh(z["teacher_student"], mu)
                span["random"] = rng.uniform(-1., 1., count)
                span["average"] = span["origin"]/np.maximum(size, 1)
                span["student_ref"] = span["origin"]
                refs = {v: teacher_sft for v in span} | {"student_ref": student_sft}
                # TIS-DPO works on single student tokens, with the student as its own reference.
                token_z = (np.asarray(lp["student", "pos"][key][i], np.float64)
                           -np.asarray(lp["student", "neg"][key][i], np.float64))[:len(s_span)]
                token_w = weigh(token_z, mu)
                token_ref = float(token_w @ np.asarray(lp["student", "sft"][key][i], np.float64)[:len(s_span)])
                stats["clamped"]["tisdpo"][0] += int((token_z < w.low).sum())
                stats["clamped"]["tisdpo"][1] += int((token_z > w.high).sum())
            for v in variants:
                values = token_w if v == "tisdpo" else span[v][s_span]
                ref = token_ref if v == "tisdpo" else float(span[v] @ refs[v])
                out[v][f"{key}_w"].append(values.astype(np.float32))
                out[v][f"{key}_n"].append(len(values))
                out[v][f"{key}_ref"].append(ref)
            stats["spans"] += count
            stats["single-token spans"] += int((size == 1).sum())
            for v in samples:
                low, high = z[v] < w.low, z[v] > w.high
                stats["clamped"][v][0] += int(low.sum())
                stats["clamped"][v][1] += int(high.sum())
                if i % 50 == 0:
                    samples[v].append(z[v])
        if (i+1) % 10000 == 0:
            print(f"{i+1}/{len(rows)} pairs", flush=True)
    folder = cfg.out/"weights"
    folder.mkdir(parents=True, exist_ok=True)
    for v, data in out.items():
        temp = folder/f"{v}.tmp.npz"
        np.savez(temp, **{k: (np.concatenate(x) if k.endswith("_w") else np.asarray(x)) for k, x in data.items()})
        temp.replace(folder/f"{v}.npz")
    stats["single-token share"] = stats["single-token spans"]/max(1, stats["spans"])
    stats["clamped"] = {v: {"below": a/max(1, stats["spans"]), "above": b/max(1, stats["spans"])}
                        for v, (a, b) in stats["clamped"].items() if v not in ("average", "student_ref")}
    stats["z"] = {v: {f"p{q}": float(np.percentile(np.concatenate(x), q)) for q in (1, 10, 50, 90, 99)}
                  for v, x in samples.items() if x}
    write_json(folder/"summary.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    main()
