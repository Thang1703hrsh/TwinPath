"""TwinPath: the student learns, on its own answers, to move its next-token distribution the way DPO moved the teacher.

At a position h where both tokenizations start a token, the teacher before DPO (T0) and after DPO (T+) give the shift
d(w|h) = log T+(w|h) - log T0(w|h) of every shared event w (events.py). With P the frozen SFT student, the target is

    q(v|h) proportional to P(v|h) exp(alpha d(w(v)|h) + kd (log T0(w(v)|h) - log P(w(v)|h))).

alpha = 3 is the ratio of the teacher's DPO beta to the student's in the CTPD settings (0.3 / 0.1): P exp(alpha d) is
then the optimal policy for the teacher's implicit reward. kd moves the target towards the teacher itself.

Normalizing over all tokens at once also changes when an answer ends. Large shifts among the other tokens raise the
sum over continuing tokens more than the shift of the stop token alone would justify (by Jensen's inequality), so
answers grow longer even where both teachers agree about stopping. The target is therefore built in two steps: the
stop probability moves by the teachers' own shift of stopping against continuing, and the tokens that continue are
tilted among themselves. The "joint" variant normalizes everything at once.

The loss is KL(q || student), averaged over the positions of sampled answers. The target of every position is exact,
so the only sampling noise comes from which answers are visited. Teacher probabilities come from read.py, so the
teachers are not on the GPU during training.
"""
import argparse
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import TWINPATH_ABLATIONS, load, read_json, read_jsonl, write_json
from .lm import Updater, device, final_states, free, frozen, head_weight, save, trainable
from .read import event_map, readings
from .sample import parts
from .text import packs, prompt_ids, tokenizer


def kl(probs, log_q, log_p, legal):
    """KL divergence per row. Illegal tokens have probability zero and log probability minus infinity on both sides."""
    return (probs*(log_q-log_p).masked_fill(~legal, 0)).sum(-1)


def tilted(base, ids, p0, p1, event, stop, size, eos, *, alpha, kd, floor, joint):
    """log q for positions with teacher readings. ids, p0 and p1 are the stored events with their probabilities."""
    own = base.exp()
    values = alpha*((p1+floor)/(p0+floor)).log()
    tilt = own.new_zeros(len(own), size)
    if kd:
        mass = own.new_zeros(len(own), size).index_add_(1, event, own)
        tilt = kd*(math.log(floor)-(mass+floor).log())   # events outside the stored list: the teacher gives them ~0
        values = values+kd*((p0+floor).log()-(mass.gather(1, ids)+floor).log())
    tilt = tilt.scatter(1, ids, values)
    logits = base+tilt[:, event]
    if joint:
        return logits.log_softmax(-1)
    at_stop = ids == eos
    if not bool((at_stop.sum(-1) == 1).all()):
        raise ValueError("Every reading must store the stop event once")
    t0, t1 = (p.masked_select(at_stop) for p in (p0, p1))
    stopping = own[:, stop].sum(-1)
    move = alpha*(((t1+floor)/(t0+floor)).log()-((1-t1+floor)/(1-t0+floor)).log())
    if kd:
        move = move+kd*(((t0+floor)/(stopping+floor)).log()-((1-t0+floor)/(1-stopping+floor)).log())
    q_stop = torch.sigmoid(torch.logit(stopping, eps=1e-6)+move).clamp(1e-6, 1-1e-6)
    go = logits.masked_fill(stop, -torch.inf).log_softmax(-1)+torch.log1p(-q_stop)[:, None]
    end = base.masked_fill(~stop, -torch.inf).log_softmax(-1)+q_stop.log()[:, None]
    return torch.where(stop, end, go)


def local_terms(states, reference, tokens, where, ids, p0, p1, head, ref_head, maps, options):
    """Per position: KL(q || student), KL(q || P), KL(P || student), log student and log P of the taken token. With
    the pair loss, also the taken event's shift and its mean under P."""
    event, legal, stop, size, eos = maps
    with torch.no_grad():
        base = F.linear(reference.float(), ref_head).masked_fill(~legal, -torch.inf).log_softmax(-1)
        target = base
        shift = mean_shift = base.new_zeros(len(base))
        if len(where):
            p0, p1 = p0.float(), p1.float()
            target = base.clone()
            target[where] = tilted(base[where], ids, p0, p1, event, stop, size, eos,
                                   **{k: options[k] for k in ("alpha", "kd", "floor", "joint")})
            if options["pair"]:
                d = ((p1+options["floor"])/(p0+options["floor"])).log()
                taken = event[tokens[where]][:, None] == ids
                own = base[where].exp()
                mass = own.new_zeros(len(where), size).index_add_(1, event, own).gather(1, ids)
                shift, mean_shift = shift.clone(), mean_shift.clone()
                shift[where] = (d*taken).sum(-1)
                mean_shift[where] = (mass*d).sum(-1)
        probs = target.exp()
        prior = kl(probs, target, base, legal)
    current = F.linear(states.float(), head).masked_fill(~legal, -torch.inf).log_softmax(-1)
    gap = kl(probs, target, current, legal)
    with torch.no_grad():
        drift = kl(base.exp(), base, current, legal)
    pick = tokens[:, None]
    return gap, prior, drift, current.gather(1, pick)[:, 0], base.gather(1, pick)[:, 0], shift, mean_shift


class Batch:
    """Reads the student, its reference and the stored teacher events for a group of paths."""

    def __init__(self, model, reference, data, starts, events, options, chunk):
        self.model, self.reference, self.data, self.starts = model, reference, data, starts
        self.options, self.chunk = options, chunk
        dev = next(model.parameters()).device
        event = events.student_event.to(dev)
        self.maps = event.clamp_min(0), event >= 0, event == events.eos, events.size, events.eos
        self.head, self.ref_head = head_weight(model), head_weight(reference).float()
        self.dev = dev

    def __call__(self, items):
        """items: (prompt IDs, path IDs, path number). Returns the terms of local_terms and each position's item."""
        sequences = [p+y for p, y, _ in items]
        lengths = np.asarray([len(y) for _, y, _ in items])
        offsets = np.concatenate(([0], np.cumsum(lengths)[:-1]))
        owner = np.repeat(np.arange(len(items)), lengths)
        columns = np.concatenate([np.arange(n)+len(p)-1 for (p, _, _), n in zip(items, lengths)])
        own = final_states(self.model, sequences, owner, columns)
        with torch.no_grad():
            ref = final_states(self.reference, sequences, owner, columns)
        tokens = torch.as_tensor(np.concatenate([y for _, y, _ in items]), device=self.dev, dtype=torch.long)
        slices = [(self.starts[i], self.starts[i+1]) for _, _, i in items]
        rows = np.concatenate([np.arange(a, b) for a, b in slices]).astype(np.int64)
        where = np.concatenate([offsets[k]+self.data["t"][a:b] for k, (a, b) in enumerate(slices)]).astype(np.int64)
        ids, p0, p1 = (torch.from_numpy(self.data[k][rows]).to(self.dev, non_blocking=True) for k in ("ids", "p0", "p1"))
        ids, where_all = ids.long(), torch.as_tensor(where, device=self.dev)
        out, total = [], len(tokens)
        for start in range(0, total, self.chunk):
            stop = min(start+self.chunk, total)
            a, b = np.searchsorted(where, (start, stop))   # where increases, because paths and positions do
            args = (own[start:stop], ref[start:stop], tokens[start:stop], where_all[a:b]-start, ids[a:b], p0[a:b],
                    p1[a:b], self.head, self.ref_head, self.maps, self.options)
            # The vocabulary-wide tensors of a chunk are recomputed in the backward pass instead of kept.
            out.append(checkpoint(local_terms, *args, use_reentrant=False) if torch.is_grad_enabled()
                       else local_terms(*args))
        return [torch.cat(column) for column in zip(*out)], torch.as_tensor(owner, device=self.dev)


def pair_terms(terms, owner, items, options):
    """Soft-label DPO between the answers of one prompt, on centred path scores (see the README)."""
    gap, prior, drift, logp, base, shift, mean_shift = terms
    sums = lambda x: x.new_zeros(len(items)).index_add(0, owner, x)
    delta = sums(logp-base)                 # log ratio of the student to its reference
    score = sums(shift-mean_shift).detach()  # zero on average under the reference, whatever the length
    first, second = (torch.tensor([k for k in range(start, len(items), 2)], device=delta.device) for start in (0, 1))
    label = torch.sigmoid(options["beta"]*options["alpha"]*(score[first]-score[second]))
    margin = options["beta"]*(delta[first]-delta[second])
    return label*F.softplus(-margin)+(1-label)*F.softplus(margin)


@torch.no_grad()
def absorbed(batch, items, budget):
    """Share of the target that the student has learned on unseen paths: 1 - KL(q || student) / KL(q || P)."""
    was = batch.model.training
    batch.model.eval()
    sums, count = [0.0, 0.0, 0.0], 0
    for group in packs(items, lambda x: len(x[0])+len(x[1]), budget):
        terms, _ = batch(group)
        for k in range(3):
            sums[k] += terms[k].sum().item()
        count += len(terms[0])
    batch.model.train(was)
    gap, prior, drift = (s/max(1, count) for s in sums)
    return {"gap": gap, "prior": prior, "drift": drift, "absorbed": 1-gap/prior if prior else None, "positions": count}


@torch.no_grad()
def path_scores(batch, items, budget):
    """Sums over each path of the taken event's shift, raw and minus its mean under the reference, with the length.
    The raw sum is the score that the original TwinPath compared whole answers with."""
    raw, centred = np.zeros(len(items)), np.zeros(len(items))
    size = lambda i: len(items[i][0])+len(items[i][1])
    for group in packs(range(len(items)), size, budget):
        terms, owner = batch([items[i] for i in group])
        owner = owner.cpu().numpy()
        shift, mean = terms[5].double().cpu().numpy(), terms[6].double().cpu().numpy()
        for k, i in enumerate(group):
            raw[i], centred[i] = shift[owner == k].sum(), (shift-mean)[owner == k].sum()
    return {"length": [len(y) for _, y, _ in items], "raw": raw.tolist(), "centred": centred.tolist()}


def plan(cfg, job):
    """Set of paths, starting model, options and schedule of one training job."""
    t = cfg.twinpath
    grid = vars(t.grid)
    if job in grid:
        return "r1", cfg.student_sft, vars(grid[job]) | {"joint": False, "pair": False}, 0, None
    chosen = read_json(cfg.out/"select.json")
    options = {"alpha": chosen["alpha"], "kd": chosen["kd"], "joint": False, "pair": False}
    if job in TWINPATH_ABLATIONS:
        options |= {"tp_joint": {"joint": True}, "tp_pair": {"pair": True}, "tp_offpolicy": {}}[job]
        return {"tp_joint": "r1", "tp_pair": "pair", "tp_offpolicy": "chosen"}[job], cfg.student_sft, options, 0, None
    rounds = t.rounds
    k = rounds if job == "tp_main" else int(job.removeprefix("tp_main_r"))
    sizes = [(b-a+t.batch-1)//t.batch for a, b in parts(cfg, read_jsonl(cfg.out/"data/train.jsonl"))]
    start = cfg.student_sft if k == 1 else cfg.out/"models"/f"tp_main_r{k-1}"
    return f"r{k}", start, options, sum(sizes[:k-1]), sum(sizes)


def load_set(cfg, name, tok):
    rows = read_jsonl(cfg.out/"paths"/f"{name}.jsonl")
    paths = sum(len(r["paths"]) for r in rows)
    data, starts = readings(cfg, name, paths)
    items, index = [], 0
    for r in rows:
        prompt = prompt_ids(tok, r["prompt"])
        items.append([(prompt, path, index+k) for k, path in enumerate(r["paths"])])
        index += len(r["paths"])
    return items, data, starts


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    t = cfg.twinpath
    name, start, options, offset, total = plan(cfg, args.job)
    options |= {"floor": t.floor, "beta": t.beta}
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    tok = tokenizer(cfg.student_sft)
    prompts, data, starts = load_set(cfg, name, tok)
    held, held_data, held_starts = load_set(cfg, "cal", tok)
    dev = device()
    events = event_map(cfg)
    model = trainable(str(start), dev, checkpointing=t.checkpointing)
    reference = frozen(cfg.student_sft, dev)
    batch = Batch(model, reference, data, starts, events, options, t.chunk)
    updates = -(-len(prompts)//t.batch)
    updater = Updater(model, t, total or updates, offset, rewarm=t.rewarm if offset else 0)
    draws = len(prompts[0])
    print(f"{args.job}: {options}, {len(prompts)} prompts x {draws}, {updates} updates from {offset}", flush=True)
    begin, records = time.time(), []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    order = list(range(len(prompts)))
    rng.shuffle(order)
    size = lambda i: max(len(p)+len(y) for p, y, _ in prompts[i])
    for first in range(0, len(order), t.batch):
        update = order[first:first+t.batch]
        positions = sum(len(y) for i in update for _, y, _ in prompts[i])

        def loss(group):
            items = [x for i in group for x in prompts[i]]
            terms, owner = batch(items)
            value = terms[0].sum()/positions
            stats = {k: terms[n].detach().sum().item()/positions for n, k in ((0, "gap"), (1, "prior"), (2, "drift"))}
            if options["pair"]:
                pair = pair_terms(terms, owner, items, options).sum()/len(update)
                stats["pair"] = pair.item()
                value = value+pair
            return value, stats

        records.append(updater.update(lambda budget: packs(update, size, budget, width=draws), loss))
        step = len(records)
        if step % 50 == 0 or step in (10, updates):
            recent = records[-50:]
            mean = {k: sum(r.get(k, 0) for r in recent)/len(recent) for k in ("gap", "prior", "drift")}
            print(f"{args.job} {step}/{updates} " + " ".join(f"{k} {v:.4f}" for k, v in mean.items())
                  + f" {time.time()-begin:.0f}s", flush=True)
    held_batch = Batch(model, reference, held_data, held_starts, events, options | {"pair": False}, t.chunk)
    unseen = absorbed(held_batch, [x for group in held for x in group], t.tokens)
    print(f"{args.job} on unseen prompts: {unseen}", flush=True)
    if args.job == next(iter(vars(t.grid))):   # a property of the teachers and the reference, not of this model
        scorer = Batch(model, reference, held_data, held_starts, events, options | {"pair": True}, t.chunk)
        write_json(cfg.out/"logs"/"path_scores.json", path_scores(scorer, [x for g in held for x in g], t.tokens))
    summary = {"job": args.job, "set": name, "start": str(start), "options": options, "prompts": len(prompts),
               "updates": len(records), "seconds": time.time()-begin, "unseen": unseen,
               "peak_gb": torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else None}
    # A later round starts from this checkpoint, so its weights keep full precision until then.
    middle = args.job.startswith("tp_main_r")
    save(model, tok, cfg.out/"models"/args.job, dtype=torch.float32 if middle else torch.bfloat16,
         record=summary | {"records": records})
    write_json(cfg.out/"logs"/f"{args.job}.summary.json", summary)
    del model, reference, batch, held_batch, updater
    free()


if __name__ == "__main__":
    main()
