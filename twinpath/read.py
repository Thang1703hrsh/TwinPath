"""Teacher readings of student paths.

For every position of a path where both tokenizations start a token, this stage stores the top_k events that either
teacher (SFT, or after DPO) finds most likely, with both probabilities. The stop event and the event that the student
actually took are always stored. For preference-only training other events have zero log shift. With knowledge
distillation, their aggregate probability is estimated from the residual mass in each distribution.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from .config import load, local, read_jsonl, write_json
from .events import EventMap, event_probs
from .lm import adapter_off, device, final_states, free, frozen, head_weight
from .sample import path_name
from .text import packs, prompt_ids, stop_ids, tokenizer


def vocabulary(name):
    """Rows of a model's output layer, which can exceed the tokenizer's vocabulary."""
    return AutoConfig.from_pretrained(local(name)).vocab_size


def event_map(cfg):
    return EventMap(tokenizer(cfg.student_sft), tokenizer(cfg.teacher), student_size=vocabulary(cfg.student_sft),
                    teacher_size=vocabulary(cfg.teacher), student_stops=stop_ids(cfg.student_sft),
                    teacher_stops=stop_ids(cfg.teacher))


@torch.no_grad()
def top_events(sft, dpo, weight, event, size, actual, eos, top_k, chunk=1024):
    """Stored events per position: IDs, SFT probabilities and DPO probabilities, plus the SFT mass they cover."""
    out = []
    for start in range(0, len(sft), chunk):
        a, taken = sft[start:start+chunk], actual[start:start+chunk]
        p0 = event_probs(F.linear(a.float(), weight), event, size)
        # The KD control must not use the adapted teacher even to choose which events to store.
        p1 = p0 if dpo is None else event_probs(F.linear(dpo[start:start+chunk].float(), weight), event, size)
        score = torch.maximum(p0, p1)
        rows = torch.arange(len(score), device=score.device)
        score[:, eos] = 2.0          # above every probability, so both are always among the stored events
        score[rows, taken] = 2.0
        ids = score.topk(top_k, dim=-1, sorted=False).indices
        q0 = p0.gather(1, ids)
        stored = q0.half().cpu().numpy()
        adapted = p1.gather(1, ids).half().cpu().numpy() if dpo is not None else stored
        out.append((ids.to(torch.int32).cpu().numpy(), stored, adapted, q0.sum(-1).cpu().numpy()))
    return [np.concatenate(x) for x in zip(*out)]


@torch.no_grad()   # switching the adapter off and on makes its weights trainable again, so gradients must be off here
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--set", required=True)
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    part, count = map(int, args.shard.split("/"))
    events = event_map(cfg)
    student_event = events.student_event.numpy()
    teacher_tok = tokenizer(cfg.teacher)
    control = args.set.startswith(("b", "k"))
    rows = read_jsonl(cfg.out/"paths"/f"{path_name(args.set)}.jsonl")
    flat = [(row["prompt"], path) for row in rows for path in row["paths"]]
    items, unread = [], 0
    for index in range(part, len(flat), count):
        prompt, path = flat[index]
        found = events.read(path)
        if found is None:
            unread += 1
            continue
        answer, t, j = found
        items.append({"path": index, "native": prompt_ids(teacher_tok, prompt), "answer": answer, "t": t, "j": j,
                      "taken": student_event[np.asarray(path)[t]]})
    dev = device()
    model = frozen(cfg.teacher, dev, None if control else cfg.out/"adapters/teacher_pos")
    weight = head_weight(model).float()
    events.student_event, events.teacher_event = events.student_event.to(dev), events.teacher_event.to(dev)
    size = lambda item: len(item["native"])+len(item["answer"])
    columns = {"path": [], "t": [], "ids": [], "p0": [], "p1": [], "covered": []}
    for done, group in enumerate(packs(items, size, cfg.score.tokens)):
        sequences = [x["native"]+x["answer"] for x in group]
        owner = [k for k, x in enumerate(group) for _ in x["j"]]
        places = [len(x["native"])-1+j for x in group for j in x["j"]]
        if control:
            sft = final_states(model, sequences, owner, places)
            dpo = None
        else:
            with adapter_off(model):
                sft = final_states(model, sequences, owner, places)
            dpo = final_states(model, sequences, owner, places)
        taken = torch.as_tensor(np.concatenate([x["taken"] for x in group]), device=dev, dtype=torch.long)
        ids, p0, p1, covered = top_events(sft, dpo, weight, events.teacher_event, events.size, taken, events.eos,
                                          min(cfg.twinpath.top_k, events.size))
        columns["path"].append(np.repeat([x["path"] for x in group], [len(x["j"]) for x in group]).astype(np.int32))
        columns["t"].append(np.concatenate([x["t"] for x in group]).astype(np.int32))
        for key, value in (("ids", ids), ("p0", p0), ("p1", p1), ("covered", covered)):
            if not (control and key == "p1"):
                columns[key].append(value)
        if done % 50 == 0:
            print(f"{args.set} batch {done}", flush=True)
    target = cfg.out/"reads"/f"{args.set}.{part}of{count}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name+".tmp.npz")
    # In the control p1 is identical to p0, so store the probabilities only once.
    np.savez(temp, **{k: np.concatenate(v) for k, v in columns.items() if k != "covered" and v})
    temp.replace(target)
    covered = np.concatenate(columns["covered"])
    info = {"paths": len(items), "unread paths": unread, "adapted teacher": not control,
            "positions": int(sum(len(x["j"]) for x in items)),
            "SFT mass covered": {"mean": float(covered.mean()), "p1": float(np.percentile(covered, 1))}}
    write_json(target.with_suffix(".json"), info)
    print(info, flush=True)
    del model
    free()


def readings(cfg, name, paths):
    """All shards of one set in path order: positions, stored events and probabilities, and the slice of each path.
    paths is the number of paths in the set, so paths without any reading get an empty slice."""
    files = sorted((cfg.out/"reads").glob(f"{name}.*of*.npz"))
    parts = {int(f.name.split(".")[1].split("of")[1]) for f in files}
    if len(parts) != 1 or len(files) != next(iter(parts)):
        raise ValueError(f"Incomplete or mixed shards for set {name}: {[f.name for f in files]}")
    keys = ("path", "t", "ids", "p0") if name.startswith(("b", "k")) else ("path", "t", "ids", "p0", "p1")
    data = {}
    for key in keys:
        parts = []
        for f in files:
            with np.load(f) as shard:
                parts.append(shard[key])
        data[key] = np.concatenate(parts)
        del parts
    order = np.lexsort((data["t"], data["path"]))
    for key in keys:
        data[key] = data[key][order]
    if "p1" not in data:
        data["p1"] = data["p0"]
    if len(data["path"]) and data["path"].max() >= paths:
        raise ValueError(f"The readings of {name} belong to another set of paths")
    return data, np.searchsorted(data["path"], np.arange(paths+1))


if __name__ == "__main__":
    main()
