"""Per-token log probabilities of both answers of every labelled pair, under one model.

Outputs scores/<side>_<role>.<split>.<shard>.npz with, for chosen and rejected, one flat array of token log
probabilities and the number of scored tokens per row. side is "teacher" or "student" and picks the tokenizer. An
answer is scored up to data.max_answer tokens, the same cap that training uses.
"""
import argparse

import numpy as np
import torch

from .config import load, read_jsonl
from .lm import device, free, frozen, token_logps
from .text import answer_ids, cut, packs, prompt_ids, tokenizer


def source(cfg, side, role):
    """Model name and adapter of one scorer."""
    if side == "teacher":
        return cfg.teacher, None if role == "sft" else cfg.out/"adapters"/f"teacher_{role}"
    return (cfg.student_sft if role == "sft" else str(cfg.out/"models"/("dpo" if role == "pos" else "dpo_neg"))), None


def untied(cfg, split):
    return [r for r in read_jsonl(cfg.out/"data"/f"{split}.jsonl") if not r["tie"]]


def views(cfg, side, rows):
    """(prompt IDs, chosen IDs, rejected IDs) of every row in one model's tokens, answers capped."""
    tok = tokenizer(cfg.teacher if side == "teacher" else cfg.student_sft)
    limit = cfg.data.max_answer
    return [(prompt_ids(tok, r["prompt"]), cut(answer_ids(tok, r["chosen"]), limit),
             cut(answer_ids(tok, r["rejected"]), limit)) for r in rows]


@torch.no_grad()
def score(model, items, budget):
    """Log probabilities per answer token, one array per item, in the order of items."""
    out = [None]*len(items)
    size = lambda i: len(items[i][0])+len(items[i][1])
    for group in packs(range(len(items)), size, budget):
        values, owner = token_logps(model, [items[i] for i in group])
        values, owner = values.float().cpu().numpy(), owner.cpu().numpy()
        for k, i in enumerate(group):
            out[i] = values[owner == k]
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--side", choices=["teacher", "student"], required=True)
    parser.add_argument("--role", choices=["sft", "pos", "neg"], required=True)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    part, parts = map(int, args.shard.split("/"))
    name, adapter = source(cfg, args.side, args.role)
    model = frozen(name, device(), adapter)
    for split in ("train", "cal"):
        rows = untied(cfg, split)
        index = list(range(part, len(rows), parts))
        prompts = views(cfg, args.side, [rows[i] for i in index])
        items = [(p, y) for p, c, r in prompts for y in (c, r)]
        scores = score(model, items, cfg.score.tokens)
        target = cfg.out/"scores"/f"{args.side}_{args.role}.{split}.{part}of{parts}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(target.name+".tmp.npz")
        np.savez(temp, row=np.asarray(index, np.int64),
                 **{f"{side}_{key}": value for k, side in enumerate(("chosen", "rejected"))
                    for key, value in (("lp", np.concatenate(scores[k::2] or [np.zeros(0, np.float32)])),
                                       ("n", np.asarray([len(s) for s in scores[k::2]], np.int64)))})
        temp.replace(target)
        print(f"{target.name}: {len(index)} pairs", flush=True)
    del model
    free()


def read_scores(cfg, side, role, split):
    """Arrays per row: {"chosen": [array per row], "rejected": [...]} from all shards."""
    folder = cfg.out/"scores"
    files = sorted(folder.glob(f"{side}_{role}.{split}.*of*.npz"))
    if not files:
        raise FileNotFoundError(f"No scores {side}_{role} for {split}")
    parts = {int(f.name.split(".")[2].split("of")[1]) for f in files}
    if len(parts) != 1 or len(files) != parts.pop():
        raise ValueError(f"Incomplete or mixed shards for {side}_{role} {split}: {[f.name for f in files]}")
    size = sum(len(np.load(f)["row"]) for f in files)
    out = {"chosen": [None]*size, "rejected": [None]*size}
    for f in files:
        data = np.load(f)
        for key in out:
            ends = np.cumsum(data[f"{key}_n"])
            for row, start, stop in zip(data["row"], ends-data[f"{key}_n"], ends):
                out[key][row] = data[f"{key}_lp"][start:stop]
    return out


if __name__ == "__main__":
    main()
