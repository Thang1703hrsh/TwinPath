"""Training on labelled pairs: teacher DPO, the DPO baselines and every CTPD variant.

All of them minimize -log sigmoid(beta (r_w - r_l)) with r = sum_j w_j log pi(s_j) - R for each answer. They differ
only in the model, the token weights w, the reference R and an optional likelihood term:

  teacher_pos, teacher_neg   teacher LoRA, w = 1, R from the SFT teacher; neg swaps the two answers
  dpo, dpo_neg               student, w = 1, R from the SFT student; neg swaps the two answers
  dpo_nll                    dpo plus the mean negative log-likelihood of the chosen answer, a control without teacher
  tp_span                    DPO + chosen NLL, with centered teacher credit across aligned spans
  tp_full                    the same loss after dense training: it starts from tp_main, which is also the reference
  ctpd_nll                   CTPD origin plus the same chosen NLL on the full capped student answer
  tisdpo, ctpd_*             student, w and R from weights/<variant>.npz

The reference R is computed once by the scoring stage, so the trained model is the only one on the GPU.
"""
import argparse
import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import CONTROLS, CTPD_VARIANTS, control_trials, load, write_json
from .events import byte_tokens
from .lm import Updater, device, free, save, token_logps, trainable
from .score import read_scores, source, untied, views
from .spans import preference_weights
from .text import answer_ids, cut, packs, prompt_ids, tokenizer

JOBS = {"teacher_pos": ("teacher", None, False), "teacher_neg": ("teacher", None, True),
        "dpo": ("student", None, False), "dpo_neg": ("student", None, True), "dpo_nll": ("student", None, False),
        "tisdpo": ("student", "tisdpo", False)}
CTPD = {f"ctpd_{v}": v for v in CTPD_VARIANTS}
JOBS |= {name: ("student", variant, False) for name, variant in CTPD.items()}
JOBS["ctpd_nll"] = ("student", "origin", False)
# The student model that a span job starts from, which is also its reference.
SPANS = {"tp_span": "sft", "tp_full": "main"}
JOBS |= {name: ("student", None, False) for name in SPANS}


def span_examples(cfg, rows, start):
    """Use the stored scores of the teacher, before and after DPO, and of the starting student. No teacher is loaded
    for training."""
    student, teacher = tokenizer(cfg.student_sft), tokenizer(cfg.teacher)

    def lengths(tok):
        sizes = np.zeros(len(tok), dtype=np.int64)
        for i, word in byte_tokens(tok).items():
            sizes[i] = len(word)
        return sizes

    sb, tb = lengths(student), lengths(teacher)
    ref = read_scores(cfg, "student", start, "train")
    zero = read_scores(cfg, "teacher", "sft", "train")
    plus = read_scores(cfg, "teacher", "pos", "train")
    if any(len(side) != len(rows) for pack in (ref, zero, plus) for side in pack.values()):
        raise ValueError("Score counts differ from the number of untied training pairs")
    data = []
    for i, row in enumerate(rows):
        p = prompt_ids(student, row["prompt"])
        a, b = (answer_ids(student, row[key]) for key in ("chosen", "rejected"))
        prefix = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        sides = []
        for key, student_ids, sign in (("chosen", a, 1), ("rejected", b, -1)):
            ids = cut(student_ids, cfg.data.max_answer)
            teacher_ids = answer_ids(teacher, row[key])
            w = preference_weights(student_ids, teacher_ids, sb, tb, zero[key][i], plus[key][i],
                                   prefix=prefix, limit=cfg.data.max_answer, sign=sign,
                                   strength=cfg.span.strength, scale=cfg.span.scale)
            if len(ids) != len(w) or len(ids) != len(ref[key][i]):
                raise ValueError(f"Student score length differs for {row['id']}")
            sides.extend((ids, w, float(w.astype(np.float64) @ ref[key][i])))
        data.append((p, *sides))
    return data


def examples(cfg, job):
    """One record per pair: prompt, the two answers with token weights, and the two reference values."""
    side, variant, reverse = JOBS[job]
    rows = untied(cfg, "train")
    if job in SPANS:
        return span_examples(cfg, rows, SPANS[job]), side
    tokens = views(cfg, side, rows)
    if variant is None:
        scores = read_scores(cfg, side, "sft", "train")
        data = [(p, c, np.ones(len(c), np.float32), float(scores["chosen"][i].sum()), r,
                 np.ones(len(r), np.float32), float(scores["rejected"][i].sum()))
                for i, (p, c, r) in enumerate(tokens)]
        if any(len(c) != len(scores["chosen"][i]) or len(r) != len(scores["rejected"][i])
               for i, (_, c, r) in enumerate(tokens)):
            raise ValueError("The scores belong to other answers")
    else:
        # Materialize each compressed-file member once, then take views for individual rows.
        with np.load(cfg.out/"weights"/f"{variant}.npz") as archive:
            pack = dict(archive)
        data, at = [], {"chosen": 0, "rejected": 0}
        for key in at:
            sizes = pack[f"{key}_n"]
            if (len(sizes) != len(rows) or np.any(sizes <= 0) or sizes.sum() != len(pack[f"{key}_w"])
                    or len(pack[f"{key}_ref"]) != len(rows)):
                raise ValueError(f"Inconsistent {key} weights for {variant}")
        for i, (p, c, r) in enumerate(tokens):
            sides = []
            for key, ids in (("chosen", c), ("rejected", r)):
                n = int(pack[f"{key}_n"][i])
                w = pack[f"{key}_w"][at[key]:at[key]+n]
                at[key] += n
                if n > len(ids):
                    raise ValueError(f"More {key} weights than tokens at row {i}")
                if job == "ctpd_nll" and key == "chosen" and n < len(ids):
                    # The extra tokens contribute to NLL, with zero weight in the original CTPD margin.
                    w = np.pad(w, (0, len(ids)-n))
                    n = len(ids)
                sides += [ids[:n], w, float(pack[f"{key}_ref"][i])]   # spans kept a prefix of the answer
            data.append((p, *sides))
    if reverse:
        data = [(p, r, wr, rr, c, wc, rc) for p, c, wc, rc, r, wr, rr in data]
    return data, side


def margins(model, batch, beta, *, nll=False):
    """Per-pair margins beta (r_w - r_l), and the mean chosen token NLL of each pair."""
    items = [(p, y) for p, c, _, _, r, _, _ in batch for y in (c, r)]
    logps, owner = token_logps(model, items)
    weights = torch.from_numpy(np.concatenate([w for _, _, wc, _, _, wr, _ in batch for w in (wc, wr)])).to(logps.device)
    totals = logps.new_zeros(len(items)).index_add(0, owner, weights*logps)
    refs = torch.tensor([x for _, _, _, rc, _, _, rr in batch for x in (rc, rr)], dtype=torch.float32, device=logps.device)
    ratio = totals-refs
    margin = beta*(ratio[::2]-ratio[1::2])
    if not nll:
        return margin, None
    plain = logps.new_zeros(len(items)).index_add(0, owner, -logps)[::2]
    return margin, plain/torch.tensor([len(c) for _, c, *_ in batch], device=logps.device)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    trials = {name: (base, rate) for base in CONTROLS for name, rate in control_trials(cfg, base).items()}
    job, rate = trials.get(args.job, (args.job, None))
    if job not in JOBS:
        parser.error(f"Unknown preference job {args.job}")
    data, side = examples(cfg, job)
    settings = copy.copy(cfg.teacher_dpo if side == "teacher" else cfg.student_pref)
    if rate is not None:
        settings.lr = rate
    elif job == "dpo_neg":
        settings.lr = cfg.control_lrs[0]  # match the DPO scorer used for TIS-DPO
    beta, nll = settings.beta, job in {"dpo_nll", "ctpd_nll", *SPANS}
    torch.manual_seed(cfg.train_seed)
    rng = random.Random(cfg.train_seed)
    name = source(cfg, side, SPANS.get(job, "sft"))[0]
    model = trainable(name, device(), rank=settings.rank, checkpointing=settings.checkpointing)
    size = lambda i: len(data[i][0])+max(len(data[i][1]), len(data[i][4]))
    total = settings.epochs*((len(data)+settings.batch-1)//settings.batch)
    updater = Updater(model, settings, total)
    print(f"{args.job}: lr {settings.lr:g}, {len(data)} pairs, {total} updates", flush=True)
    begin, records = time.time(), []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for _ in range(settings.epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for first in range(0, len(order), settings.batch):
            update = order[first:first+settings.batch]

            def loss(group):
                margin, likelihood = margins(model, [data[i] for i in group], beta, nll=nll)
                value = F.softplus(-margin).sum()
                parts = {"wrong": (margin.detach() <= 0).float().sum().item()/len(update)}
                if nll:
                    value = value+likelihood.sum()
                    parts["nll"] = likelihood.detach().sum().item()/len(update)
                return value/len(update), parts

            records.append(updater.update(lambda budget: packs(update, size, budget, width=2), loss))
            step = len(records)
            if step % 100 == 0 or step == total or step == 10:
                recent = records[-100:]
                print(f"{args.job} {step}/{total} loss {sum(r['loss'] for r in recent)/len(recent):.4f} "
                      f"wrong {sum(r['wrong'] for r in recent)/len(recent):.3f} {time.time()-begin:.0f}s", flush=True)
    record = {"job": args.job, "train_seed": cfg.train_seed, "pairs": len(data),
              "updates": len(records), "seconds": time.time()-begin,
              "settings": vars(settings), "records": records,
              "peak_gb": torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else None}
    if job in SPANS:
        weights = [w for _, _, a, _, _, b, _ in data for w in (a, b)]
        record["span"] = vars(cfg.span) | {
            "changed token fraction": sum(np.count_nonzero(w != 1.) for w in weights)/sum(map(len, weights)),
            "mean absolute change": float(sum(np.abs(w-1.).sum(dtype=np.float64) for w in weights)/sum(map(len, weights)))}
    target = cfg.out/("adapters" if settings.rank else "models")/args.job
    save(model, tokenizer(name), target, record=record)
    write_json(cfg.out/"logs"/f"{args.job}.summary.json", {k: v for k, v in record.items() if k != "records"} |
               {"final_loss": sum(r["loss"] for r in records[-100:])/len(records[-100:])})
    del model, updater
    free()


if __name__ == "__main__":
    main()
