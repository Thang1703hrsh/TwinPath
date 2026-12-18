"""Answers on held-out prompts, scored by a reward model that takes no part in any training.

  python -m twinpath.judge --pair 7b1b --split dev --models sft,tp_a1,tp_a3

Writes judge/<split>.<model>.json: per prompt the reward, the length in tokens and characters, and whether the model
ended the answer before the horizon. Finished files are kept, so a run can add models later.
"""
import argparse
import math

import numpy as np
import torch

from .config import load, local, read_json, read_jsonl, selected_model, write_json
from .evaluate import source
from .generate import generate
from .lm import device, free
from .text import TEMPLATE_DATE, packs, padded, prompt_ids, stop_ids, tokenizer


def answers(cfg, split, name):
    target = cfg.out/"judge"/f"{split}.{name}.answers.json"
    if target.exists():
        return read_json(target)
    model, adapter = source(cfg, selected_model(cfg, name) if split == "test" else name)
    origin = cfg.teacher if name.startswith("teacher") else cfg.student_sft   # whose tokenizer and stop tokens it uses
    tok = tokenizer(origin)
    rows = read_jsonl(cfg.out/"data"/f"{split}.jsonl")
    j = cfg.judge
    found = generate(model, [prompt_ids(tok, r["prompt"]) for r in rows], draws=1, horizon=j.horizon,
                     temperature=j.temperature, seed=cfg.seed, stops=stop_ids(origin), eos=tok.eos_token_id,
                     adapter=adapter, rank=cfg.teacher_dpo.rank)
    out = []
    for r, (a,) in zip(rows, found, strict=True):
        body = a["ids"][:-1] if a["ended"] else a["ids"]
        text = tok.decode(body, skip_special_tokens=True)
        out.append({"id": r["id"], "prompt": r["prompt"], "text": text, "tokens": len(body), "chars": len(text),
                    "ended": a["ended"]})
    write_json(target, out)
    return out


@torch.inference_mode()
def rewards(name, pairs, budget):
    """One scalar per (prompt, answer), read at the last token of the conversation."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local(name))
    model = AutoModelForSequenceClassification.from_pretrained(local(name), dtype=torch.bfloat16).to(device()).eval()
    if model.score.out_features != 1:
        raise ValueError("The judge must give one score")
    ids = [tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": a}], tokenize=True,
                                   date_string=TEMPLATE_DATE) for p, a in pairs]
    out = [0.0]*len(ids)
    for group in packs(range(len(ids)), lambda i: len(ids[i]), budget):
        x = padded([ids[i] for i in group], 0, device())   # right padding never reaches the last real token
        last = torch.tensor([len(ids[i])-1 for i in group], device=device())
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[torch.arange(len(group), device=device()), last]
        for i, v in zip(group, model.score(hidden).float()[:, 0].tolist(), strict=True):
            out[i] = v
    del model
    free()
    return out


def compare(a, b):
    """Win rate of a over b on the same prompts, ties as half, plain and at equal length.

    The second number comes from a logistic fit of the win on a bounded length difference, read at difference zero, as
    in length-controlled AlpacaEval. Lengths are in characters, so models with different tokenizers compare fairly."""
    if not a or len(a) != len(b):
        raise ValueError("A paired comparison needs two equal nonempty prompt sets")
    if any("id" in r for group in (a, b) for r in group):
        ids = [r.get("id") for r in a]
        if None in ids or len(set(ids)) != len(ids) or ids != [r.get("id") for r in b]:
            raise ValueError("Judgments must have identical, unique prompt IDs in the same order")
    if not all(math.isfinite(r["reward"]) for group in (a, b) for r in group):
        raise ValueError("Nonfinite reward in a preference comparison")
    wins = np.array([.5 if x["reward"] == y["reward"] else float(x["reward"] > y["reward"]) for x, y in zip(a, b)])
    # A capped answer loses to a completed answer. With equal completion status, use the ordinary reward.
    completion = np.array([int(x["ended"])-int(y["ended"]) for x, y in zip(a, b)])
    finished = np.where(completion == 0, wins, completion > 0)
    gap = np.array([x["chars"]-y["chars"] for x, y in zip(a, b)], dtype=np.float64)
    z = np.tanh(gap/(gap.std() or 1.0))
    X, w = np.stack((np.ones_like(z), z), 1), np.zeros(2)
    ridge = np.array([1e-9, 1e-3])   # keeps the length slope finite when wins and lengths separate perfectly
    for _ in range(50):
        p = 1/(1+np.exp(np.clip(-X@w, -700, 700)))
        step = np.linalg.solve((X*(p*(1-p))[:, None]).T@X+np.diag(ridge), X.T@(p-wins)+ridge*w)
        w = w-step
        if np.abs(step).max() < 1e-10:
            break
    n = len(wins)
    return {"win": float(wins.mean()), "se": float(wins.std(ddof=1)/math.sqrt(n)) if n > 1 else None,
            "win at equal length": float(1/(1+math.exp(min(-w[0], 700)))),
            "win completion first": float(finished.mean()),
            "reward gain": float(np.mean([x["reward"]-y["reward"] for x, y in zip(a, b)])), "prompts": n}


def lengths(rows):
    n = np.array([r["tokens"] for r in rows])
    return {"median tokens": float(np.median(n)), "p10": float(np.percentile(n, 10)), "p90": float(np.percentile(n, 90)),
            "at most 5 tokens": float((n <= 5).mean()), "ended": float(np.mean([r["ended"] for r in rows]))}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--models", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answers-only", action="store_true")
    mode.add_argument("--rewards-only", action="store_true")
    mode.add_argument("--labels-only", action="store_true")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    folder = cfg.out/"judge"
    if args.labels_only:
        from .score import label_log_odds
        label_log_odds(cfg, [m for m in args.models.split(",") if not m.startswith("teacher")], args.split)
        return
    if args.answers_only:
        for name in args.models.split(","):
            answers(cfg, args.split, name)
        return
    todo = [m for m in args.models.split(",") if not (folder/f"{args.split}.{m}.json").exists()]
    given = {m: answers(cfg, args.split, m) for m in todo}
    if todo:
        flat = [(r["prompt"], r["text"]) for m in todo for r in given[m]]
        scores = iter(rewards(cfg.judge.model, flat, cfg.judge.tokens))
        for m in todo:
            rows = [{k: r[k] for k in ("id", "tokens", "chars", "ended")} | {"reward": next(scores)} for r in given[m]]
            write_json(folder/f"{args.split}.{m}.json", rows)
    reference = read_json(folder/f"{args.split}.sft.json")
    for m in args.models.split(","):
        rows = read_json(folder/f"{args.split}.{m}.json")
        line = lengths(rows) | ({} if m == "sft" else compare(rows, reference))
        print(m, {k: round(v, 3) if isinstance(v, float) else v for k, v in line.items()}, flush=True)
    if args.split == "test" and not args.rewards_only:
        from .score import test_log_odds
        test_log_odds(cfg, [m for m in args.models.split(",") if not m.startswith("teacher")])


if __name__ == "__main__":
    main()
