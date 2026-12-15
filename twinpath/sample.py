"""The paths that TwinPath trains on.

Sets, all from the training prompts in one fixed random order (seed), without labels:
  r1        one answer per prompt from the SFT student, for the first 1/rounds of the prompts
  r2, r3..  the next parts of the prompts, sampled from the student of the previous round
  pair      two answers per prompt from the SFT student, for the first half of r1's prompts
  chosen    the preferred answers of r1's prompts instead of samples, the off-policy ablation
  cal       one answer per calibration prompt from the SFT student, to measure learning on unseen prompts
Output: paths/<set>.jsonl with the prompt and token ID lists in the student's tokens.
"""
import argparse
import random
from collections import Counter

from .config import load, read_jsonl, write_json, write_jsonl
from .events import byte_tokens
from .generate import generate
from .text import answer_ids, cut, prompt_ids, stop_ids, tokenizer


def parts(cfg, rows):
    """Index ranges of the rounds: equal whole numbers of updates, the last round takes the rest."""
    t = cfg.twinpath
    size = -(-len(rows)//(t.rounds*t.batch))*t.batch
    return [(a, min(a+size, len(rows))) for a in range(0, len(rows), size)]


def chosen_order(cfg):
    rows = read_jsonl(cfg.out/"data/train.jsonl")
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    return [rows[i] for i in order]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--set", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    t, name = cfg.twinpath, args.set
    tok = tokenizer(cfg.student_sft)
    stops = stop_ids(cfg.student_sft)
    ordinary = byte_tokens(tok)
    rows = read_jsonl(cfg.out/"data/cal.jsonl") if name == "cal" else chosen_order(cfg)
    draws, model = 1, cfg.student_sft
    if name in ("r1", "chosen"):
        a, b = parts(cfg, rows)[0]
    elif name == "pair":
        a, b = parts(cfg, rows)[0]
        b, draws = a+(b-a)//2, 2
    elif name == "cal":
        a, b = 0, len(rows)
    else:
        k = int(name.removeprefix("r"))
        a, b = parts(cfg, rows)[k-1]
        model = cfg.out/"models"/f"tp_main_r{k-1}"
    rows = rows[a:b]
    if name == "chosen":
        answers = [[{"ids": cut(answer_ids(tok, r["chosen"]), t.horizon)}] for r in rows]
        for x in answers:
            x[0]["ended"] = x[0]["ids"][-1] == tok.eos_token_id
    else:
        answers = generate(model, [prompt_ids(tok, r["prompt"]) for r in rows], draws=draws, horizon=t.horizon,
                           temperature=t.temperature, seed=cfg.seed, stops=stops, eos=tok.eos_token_id)
    kept, count = [], Counter()
    for r, group in zip(rows, answers, strict=True):
        # A control token inside an answer has no text, so neither model can be compared there. Keep whole prompts only.
        bad = sum(any(i not in ordinary for i in (x["ids"][:-1] if x["ended"] else x["ids"])) for x in group)
        count["answers"] += len(group)
        count["ended"] += sum(x["ended"] for x in group)
        count["with control tokens"] += bad
        count["tokens"] += sum(len(x["ids"]) for x in group)
        if not bad:
            kept.append({"id": r["id"], "prompt": r["prompt"], "paths": [x["ids"] for x in group]})
    write_jsonl(cfg.out/"paths"/f"{name}.jsonl", kept)
    info = {"model": str(model), "prompts": [a, b], "kept prompts": len(kept), "draws": draws, **count,
            "ended share": count["ended"]/max(1, count["answers"])}
    write_json(cfg.out/"paths"/f"{name}.info.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
