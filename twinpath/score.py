"""Per-token log probabilities of both answers of every labelled pair, under one model.

Outputs scores/<side>_<role>.<split>.<shard>.npz with, for chosen and rejected, one flat array of token log
probabilities and the number of scored tokens per row. side is "teacher" or "student" and picks the tokenizer. An
answer is scored up to data.max_answer tokens, the same cap that training uses.
"""
import argparse

import numpy as np
import torch

from .config import load, read_jsonl, selected_model, write_json
from .lm import device, free, frozen, token_logps
from .text import answer_ids, cut, packs, prompt_ids, tokenizer


def source(cfg, side, role):
    """Model name and adapter of one scorer. main is the student after dense training."""
    if side == "teacher":
        return cfg.teacher, None if role == "sft" else cfg.out/"adapters"/f"teacher_{role}"
    trained = {"pos": "dpo", "neg": "dpo_neg", "main": "tp_main"}
    return (cfg.student_sft if role == "sft" else str(cfg.out/"models"/trained[role])), None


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


def test_log_odds(cfg, students):
    label_log_odds(cfg, students, "test")


def label_log_odds(cfg, students, split):
    """Score complete, untied pairs in identical student tokens, independently of generated answers."""
    if split not in ("dev", "test"):
        raise ValueError("Expected dev or test")
    folder = cfg.out/"judge"/("labels" if split == "test" else "dev_labels")
    pending = [name for name in students if not (folder/f"{name}.json").exists()]
    if not pending:
        return
    tok = tokenizer(cfg.student_sft)
    rows = untied(cfg, split)
    items, ids = [], []
    for row, (p, c, r) in zip(rows, views(cfg, "student", rows), strict=True):
        if c[-1] == r[-1] == tok.eos_token_id and c != r:
            ids.append(row["id"])
            items.extend(((p, c), (p, r)))
    if len(set(ids)) != len(ids):
        raise ValueError(f"Repeated prompt ID in labeled {split} data")
    print(f"Scoring {len(ids)}/{len(rows)} complete, untied {split} pairs", flush=True)
    if not items:
        if split == "dev":
            for name in pending:
                write_json(folder/f"{name}.json", {})
        return
    for name in pending:
        checkpoint = selected_model(cfg, name) if split == "test" else name
        path = cfg.student_sft if name == "sft" else str(cfg.out/"models"/checkpoint)
        model = frozen(path, device())
        logps = score(model, items, cfg.score.tokens)
        odds = [float(c.sum(dtype=np.float64)-r.sum(dtype=np.float64)) for c, r in zip(logps[::2], logps[1::2], strict=True)]
        if not np.isfinite(odds).all():
            raise ValueError(f"Nonfinite {split} log odds for {name}")
        write_json(folder/f"{name}.json", dict(zip(ids, odds, strict=True)))
        del model
        free()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--side", choices=["teacher", "student"], required=True)
    parser.add_argument("--role", choices=["sft", "pos", "neg", "main"], required=True)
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
    size = 0
    for f in files:
        with np.load(f) as shard:
            size += len(shard["row"])
    out = {"chosen": [None]*size, "rejected": [None]*size}
    seen = np.zeros(size, dtype=bool)
    for f in files:
        with np.load(f) as data:
            rows = data["row"]
            if (np.any(rows < 0) or np.any(rows >= size) or len(np.unique(rows)) != len(rows)
                    or seen[rows].any()):
                raise ValueError(f"Duplicate or out-of-range row in {f}")
            seen[rows] = True
            for key in out:
                # Indexing an NpzFile reads the entire member. Slice one in-memory array per side.
                lengths, flat = data[f"{key}_n"], data[f"{key}_lp"]
                if (len(lengths) != len(rows) or np.any(lengths <= 0) or lengths.sum() != len(flat)
                        or not np.isfinite(flat).all()):
                    raise ValueError(f"Invalid {key} token scores in {f}")
                ends = np.cumsum(lengths)
                for row, start, stop in zip(rows, ends-lengths, ends, strict=True):
                    out[key][row] = flat[start:stop]
    return out


if __name__ == "__main__":
    main()
