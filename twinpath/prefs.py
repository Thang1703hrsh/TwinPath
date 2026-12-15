"""Training on labelled pairs: teacher DPO, the DPO baselines and every CTPD variant.

All of them minimize -log sigmoid(beta (r_w - r_l)) with r = sum_j w_j log pi(s_j) - R for each answer. They differ
only in the model, the token weights w, the reference R and an optional likelihood term:

  teacher_pos, teacher_neg   teacher LoRA, w = 1, R from the SFT teacher; neg swaps the two answers
  dpo, dpo_neg               student, w = 1, R from the SFT student; neg swaps the two answers
  dpo_nll                    dpo plus the mean negative log-likelihood of the chosen answer, a control without teacher
  tisdpo, ctpd_*             student, w and R from weights/<variant>.npz

The reference R is computed once by the scoring stage, so the trained model is the only one on the GPU.
"""
import argparse
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import CTPD_VARIANTS, load, write_json
from .lm import Updater, device, free, save, token_logps, trainable
from .score import read_scores, source, untied, views
from .text import packs, tokenizer

JOBS = {"teacher_pos": ("teacher", None, False), "teacher_neg": ("teacher", None, True),
        "dpo": ("student", None, False), "dpo_neg": ("student", None, True), "dpo_nll": ("student", None, False),
        "tisdpo": ("student", "tisdpo", False)}
CTPD = {f"ctpd_{v}": v for v in CTPD_VARIANTS}
JOBS |= {name: ("student", variant, False) for name, variant in CTPD.items()}


def examples(cfg, job):
    """One record per pair: prompt, the two answers with token weights, and the two reference values."""
    side, variant, reverse = JOBS[job]
    rows = untied(cfg, "train")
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
        pack = np.load(cfg.out/"weights"/f"{variant}.npz")
        data, at = [], {"chosen": 0, "rejected": 0}
        for i, (p, c, r) in enumerate(tokens):
            sides = []
            for key, ids in (("chosen", c), ("rejected", r)):
                n = int(pack[f"{key}_n"][i])
                w = pack[f"{key}_w"][at[key]:at[key]+n]
                at[key] += n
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
    parser.add_argument("--job", choices=sorted(JOBS), required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    data, side = examples(cfg, args.job)
    settings = cfg.teacher_dpo if side == "teacher" else cfg.student_pref
    beta, nll = settings.beta, args.job == "dpo_nll"
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    name = source(cfg, side, "sft")[0]
    model = trainable(name, device(), rank=settings.rank, checkpointing=settings.checkpointing)
    size = lambda i: len(data[i][0])+max(len(data[i][1]), len(data[i][4]))
    total = settings.epochs*((len(data)+settings.batch-1)//settings.batch)
    updater = Updater(model, settings, total)
    print(f"{args.job}: {len(data)} pairs, {total} updates", flush=True)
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
    record = {"job": args.job, "pairs": len(data), "updates": len(records), "seconds": time.time()-begin,
              "settings": vars(settings), "records": records,
              "peak_gb": torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else None}
    target = cfg.out/("adapters" if settings.rank else "models")/args.job
    save(model, tokenizer(name), target, record=record)
    write_json(cfg.out/"logs"/f"{args.job}.summary.json", {k: v for k, v in record.items() if k != "records"} |
               {"final_loss": sum(r["loss"] for r in records[-100:])/len(records[-100:])})
    del model, updater
    free()


if __name__ == "__main__":
    main()
