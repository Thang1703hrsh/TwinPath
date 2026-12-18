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

from .config import load, local, read_json, read_jsonl, write_json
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


def _select(p0, p1, taken, eos, top_k):
    # Never let the adapted teacher influence which outcomes the control sees.
    score = p0.clone() if p1 is None else torch.maximum(p0, p1)
    score[:, eos] = 2.0
    score[torch.arange(len(score), device=score.device), taken] = 2.0
    ids = score.topk(top_k, dim=-1, sorted=False).indices
    q0 = p0.gather(1, ids)
    stored = q0.half().cpu().numpy()
    adapted = p1.gather(1, ids).half().cpu().numpy() if p1 is not None else stored
    return ids.to(torch.int32).cpu().numpy(), stored, adapted, q0.sum(-1).cpu().numpy()


@torch.no_grad()
def top_events(sft, dpo, weight, event, size, actual, eos, top_k, chunk=1024, *, also_control=False):
    """Stored events per position: IDs, SFT probabilities and DPO probabilities, plus the SFT mass they cover."""
    out, control = [], []
    for start in range(0, len(sft), chunk):
        a, taken = sft[start:start+chunk], actual[start:start+chunk]
        p0 = event_probs(F.linear(a.float(), weight), event, size)
        p1 = None if dpo is None else event_probs(F.linear(dpo[start:start+chunk].float(), weight), event, size)
        out.append(_select(p0, p1, taken, eos, top_k))
        if also_control:
            control.append(_select(p0, None, taken, eos, top_k))
        del p0, p1
    primary = [np.concatenate(x) for x in zip(*out)]
    return (primary, [np.concatenate(x) for x in zip(*control)]) if also_control else primary


def save_readings(cfg, name, part, count, columns, paths, unread):
    target = cfg.out/"reads"/f"{name}.{part}of{count}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name+".tmp.npz")
    # Pop each member after joining it to limit peak RAM while writing large shards.
    covered = np.concatenate(columns.pop("covered"))
    values = {key: np.concatenate(columns.pop(key)) for key in list(columns) if columns[key]}
    np.savez(temp, **values)
    temp.replace(target)
    info = {"paths": paths, "unread paths": len(unread), "unread indices": unread, "adapted teacher": "p1" in values,
            "positions": len(covered),
            "SFT mass covered": {"mean": float(covered.mean()), "p1": float(np.percentile(covered, 1))}}
    write_json(target.with_suffix(".json"), info)
    print(name, {k: v for k, v in info.items() if k != "unread indices"}, flush=True)


@torch.no_grad()   # switching the adapter off and on makes its weights trainable again, so gradients must be off here
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--set", required=True)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--also-k1", action="store_true")
    args = parser.parse_args(argv)
    if args.also_k1 and args.set != "r1":
        parser.error("Only the first student rollout is shared with KD")
    cfg = load(args.pair)
    part, count = map(int, args.shard.split("/"))
    events = event_map(cfg)
    student_event = events.student_event.numpy()
    teacher_tok = tokenizer(cfg.teacher)
    control = args.set.startswith(("b", "k"))
    rows = read_jsonl(cfg.out/"paths"/f"{path_name(args.set)}.jsonl")
    flat = [(row["prompt"], path) for row in rows for path in row["paths"]]
    items, unread = [], []
    for index in range(part, len(flat), count):
        prompt, path = flat[index]
        found = events.read(path)
        if found is None:
            unread.append(index)
            continue
        answer, t, j = found
        items.append({"path": index, "native": prompt_ids(teacher_tok, prompt), "answer": answer, "t": t, "j": j,
                      "taken": student_event[np.asarray(path)[t]]})
    dev = device()
    model = frozen(cfg.teacher, dev, None if control else cfg.out/"adapters/teacher_pos")
    weight = head_weight(model).float()
    events.student_event, events.teacher_event = events.student_event.to(dev), events.teacher_event.to(dev)
    size = lambda item: len(item["native"])+len(item["answer"])
    names = [args.set, "k1"] if args.also_k1 else [args.set]
    outputs = {name: {key: [] for key in ("path", "t", "ids", "p0", "p1", "covered")} for name in names}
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
        result = top_events(sft, dpo, weight, events.teacher_event, events.size, taken, events.eos,
                            min(cfg.twinpath.top_k, events.size), also_control=args.also_k1)
        path = np.repeat([x["path"] for x in group], [len(x["j"]) for x in group]).astype(np.int32)
        pos = np.concatenate([x["t"] for x in group]).astype(np.int32)
        for name, values in zip(names, result if args.also_k1 else [result], strict=True):
            columns = outputs[name]
            columns["path"].append(path)
            columns["t"].append(pos)
            for key, value in zip(("ids", "p0", "p1", "covered"), values, strict=True):
                if key != "p1" or not name.startswith(("b", "k")):
                    columns[key].append(value)
        if done % 50 == 0:
            print(f"{args.set} batch {done}", flush=True)
    for name in names:
        if not outputs[name]["covered"]:
            raise ValueError(f"No readable paths for {name} shard {args.shard}")
        save_readings(cfg, name, part, count, outputs[name], len(items), unread)
    del model
    free()


def shard_files(cfg, name):
    files = sorted((cfg.out/"reads").glob(f"{name}.*of*.npz"))
    parts = {int(f.name.split(".")[1].split("of")[1]) for f in files}
    if len(parts) != 1 or len(files) != next(iter(parts)):
        raise ValueError(f"Incomplete or mixed shards for set {name}: {[f.name for f in files]}")
    return files


def unread_indices(cfg, name, count):
    """Read only shard metadata for the other branch of a matched comparison."""
    info = [read_json(f.with_suffix(".json")) for f in shard_files(cfg, name)]
    unread = {i for part in info for i in part["unread indices"]}
    if (any(i < 0 or i >= count for i in unread) or len(unread) != sum(p["unread paths"] for p in info)
            or len(unread)+sum(p["paths"] for p in info) != count):
        raise ValueError(f"Invalid reading coverage for {name}")
    return unread


def readings(cfg, name, paths):
    """All shards of one set in path order: positions, stored events and probabilities, and the slice of each path.
    paths is the number of paths in the set, so paths without any reading get an empty slice."""
    files = shard_files(cfg, name)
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
