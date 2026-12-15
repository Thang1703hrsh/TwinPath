"""Cleaned UltraFeedback for one model pair.

train.jsonl comes from train_prefs. cal, dev and test come from test_prefs, so no held-out prompt is ever trained on.
A row keeps the prompt, the two answers and a flag for pairs whose scores tie. Preference losses skip ties because
their label is arbitrary. On-policy training only needs prompts and uses every row.
"""
import argparse
import collections
import random

from .config import ROOT, load, read_json, write_json, write_jsonl
from .text import normal, prompt_ids, spells_control, tokenizer


def load_split(source, split):
    from datasets import load_dataset
    return load_dataset(source, split=split)


def clean(records, cfg, *, skip_ids, skip_prompts):
    """Keep single-turn rows that both models can read in full, with two different, nonempty answers."""
    tokenizers = [tokenizer(cfg.teacher), tokenizer(cfg.student_sft)]
    why, seen, rows = collections.Counter(), set(), []
    for r in records:
        prompt = normal(r["prompt"])
        key = prompt.strip()
        if r["prompt_id"] in skip_ids:
            why["benchmark question"] += 1
            continue
        if key in skip_prompts:
            why["also in the held-out split"] += 1
            continue
        if key in seen:
            why["repeated prompt"] += 1
            continue
        roles = [m["role"] for m in r["chosen"]], [m["role"] for m in r["rejected"]]
        if roles != (["user", "assistant"],)*2:
            why["not single-turn"] += 1
            continue
        chosen, rejected = normal(r["chosen"][1]["content"]), normal(r["rejected"][1]["content"])
        if not key or not chosen.strip() or not rejected.strip():
            why["empty text"] += 1
            continue
        if chosen == rejected:
            why["identical answers"] += 1
            continue
        if any(spells_control(t, x) for t in tokenizers for x in (prompt, chosen, rejected)):
            why["control token in text"] += 1
            continue
        if any(len(prompt_ids(t, prompt)) > cfg.data.max_prompt for t in tokenizers):
            why["prompt too long"] += 1
            continue
        seen.add(key)
        rows.append({"id": r["prompt_id"], "prompt": prompt, "chosen": chosen, "rejected": rejected,
                     "tie": r["score_chosen"] == r["score_rejected"]})
    return rows, dict(why)


def prepare(cfg):
    folder = cfg.out/"data"
    overlap = read_json(ROOT/"assets/benchmark_overlap.json")
    source = cfg.data.source
    test = load_split(source, "test_prefs")
    train = load_split(source, "train_prefs")
    held_prompts = {normal(p).strip() for p in test["prompt"]}
    # Runs on part of the data. The light run keeps every held-out row, so its splits equal those of the full run.
    if cfg.data.limit:
        train = train.select(range(cfg.data.limit))
    if cfg.data.test:
        test = test.select(range(min(len(test), cfg.data.cal+cfg.data.dev+cfg.data.test)))
    rows, dropped = clean(train, cfg, skip_ids=overlap["hf_train"], skip_prompts=held_prompts)
    held, held_dropped = clean(test, cfg, skip_ids=overlap["hf_test"], skip_prompts=set())
    random.Random(cfg.seed).shuffle(held)
    a, b = cfg.data.cal, cfg.data.cal+cfg.data.dev
    splits = {"train": rows, "cal": held[:a], "dev": held[a:b], "test": held[b:]}
    if any(not part for part in splits.values()) or not any(not r["tie"] for r in rows):
        raise ValueError("Cleaning left an empty split or no labeled training pairs")
    for name, part in splits.items():
        write_jsonl(folder/f"{name}.jsonl", part)
    info = {"train": {"rows": len(train), "kept": len(rows), "ties": sum(r["tie"] for r in rows), "dropped": dropped},
            "held out": {"rows": len(test), "kept": len(held), "dropped": held_dropped},
            "sizes": {k: len(v) for k, v in splits.items()}}
    write_json(folder/"info.json", info)
    print(info, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    args = parser.parse_args(argv)
    prepare(load(args.pair))


if __name__ == "__main__":
    main()
