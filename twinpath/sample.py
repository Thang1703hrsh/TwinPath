"""The paths that TwinPath trains on.

Sets, all from the training prompts in one fixed random order (seed), without labels:
  r1        one answer per prompt from the SFT student, for the first 1/rounds of the prompts
  r2, r3..  the next parts of the prompts, sampled from the student of the previous round
  t1, t2..  one answer of the teacher after DPO to each prompt of r1, r2.., rewritten in the student's tokens
  b1, b2..  answers from the teacher before DPO, for the control without a preference shift
  k1, k2..  the control reuses r1, then samples from its own previous student
  pair      two answers per prompt from the SFT student, for the first half of r1's prompts
  chosen    the preferred answers of r1's prompts instead of samples, the off-policy ablation
  cal       one answer per calibration prompt from the SFT student, to measure learning on unseen prompts
Output: paths/<set>.jsonl with the prompt and token ID lists in the student's tokens.
"""
import argparse
import random
from collections import Counter

from .config import load, read_jsonl, round_checkpoint, write_json, write_jsonl
from .events import byte_tokens
from .generate import generate
from .text import answer_ids, cut, normal, prompt_ids, spells_control, stop_ids, tokenizer


def path_name(name):
    """The first student rollout is shared. Teacher readings of that rollout are branch-specific."""
    return "r1" if name == "k1" else name


def parts(cfg, rows):
    """Index ranges of the rounds: equal whole numbers of updates, the last round takes the rest."""
    t = cfg.twinpath
    size = -(-len(rows)//(t.rounds*t.batch))*t.batch
    return [(a, min(a+size, len(rows))) for a in range(0, len(rows), size)]


def chosen_order(cfg):
    rows = read_jsonl(cfg.out/"data/train.jsonl")
    order = list(range(len(rows)))
    random.Random(cfg.train_seed).shuffle(order)
    return [rows[i] for i in order]


def teacher_answers(cfg, rows, after):
    """Answers of the teacher, before or after DPO, as token IDs of the student, or None where the text cannot be
    carried over."""
    t, tok, own = cfg.twinpath, tokenizer(cfg.teacher), tokenizer(cfg.student_sft)
    found = generate(cfg.teacher, [prompt_ids(tok, r["prompt"]) for r in rows], draws=1, horizon=t.teacher_horizon,
                     temperature=t.temperature, seed=cfg.train_seed, stops=stop_ids(cfg.teacher), eos=tok.eos_token_id,
                     adapter=cfg.out/"adapters/teacher_pos" if after else None, rank=cfg.teacher_dpo.rank)
    out = []
    for (answer,) in found:
        text = tok.decode(answer["ids"][:-1] if answer["ended"] else answer["ids"], clean_up_tokenization_spaces=False)
        if not answer["ended"]:
            text = text.rstrip("\ufffd")   # the horizon can cut a character in half
        text = normal(text)
        readable = bool(text) and "\ufffd" not in text and not any(spells_control(x, text) for x in (tok, own))
        ids = answer_ids(own, text) if readable else None
        out.append([{"ids": ids if answer["ended"] or ids is None else ids[:-1], "ended": answer["ended"]}])
    return out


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
        k = int(name[1:])
        a, b = parts(cfg, rows)[k-1]
        if name[0] in "tb":
            model = cfg.teacher
        elif name[0] in "rk" and k > 1:
            branch = "tp_kd" if name[0] == "k" else "tp_main"
            model = round_checkpoint(cfg, branch, k-1)
        else:
            raise ValueError(f"Unexpected set {name}")
    rows = rows[a:b]
    if name == "chosen":
        answers = [[{"ids": cut(answer_ids(tok, r["chosen"]), t.horizon)}] for r in rows]
        for x in answers:
            x[0]["ended"] = x[0]["ids"][-1] == tok.eos_token_id
    elif name[0] in "tb":
        answers = teacher_answers(cfg, rows, after=name[0] == "t")
    else:
        seed = cfg.seed if name == "cal" else cfg.train_seed
        answers = generate(model, [prompt_ids(tok, r["prompt"]) for r in rows], draws=draws, horizon=t.horizon,
                           temperature=t.temperature, seed=seed, stops=stops, eos=tok.eos_token_id)
    kept, count = [], Counter()
    for r, group in zip(rows, answers, strict=True):
        count["unreadable"] += sum(x["ids"] is None for x in group)
        group = [x for x in group if x["ids"]]
        # A control token inside an answer has no text, so neither model can be compared there. Keep whole prompts only.
        bad = sum(any(i not in ordinary for i in (x["ids"][:-1] if x["ended"] else x["ids"])) for x in group)
        count["answers"] += len(group)
        count["ended"] += sum(x["ended"] for x in group)
        count["with control tokens"] += bad
        count["tokens"] += sum(len(x["ids"]) for x in group)
        if group and not bad:
            kept.append({"id": r["id"], "prompt": r["prompt"], "paths": [x["ids"] for x in group]})
    write_jsonl(cfg.out/"paths"/f"{name}.jsonl", kept)
    info = {"model": str(model), "prompts": [a, b], "kept prompts": len(kept), "draws": draws, **count,
            "ended share": count["ended"]/max(1, count["answers"])}
    write_json(cfg.out/"paths"/f"{name}.info.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    main()
