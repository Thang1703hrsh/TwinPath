"""Offline CUDA check of the output heads and KL only. No model downloads or training data."""
import argparse
import json
import statistics
import time

import torch
from torch.utils.checkpoint import checkpoint

from .config import load
from .dense import _ChunkedKL, local_terms


def benchmark(pair, small, repeats):
    t = load(pair).twinpath
    # Synthetic student dimensions and sparse readings. Leave several illegal tokens and two end tokens.
    width, chunk = (128, 64) if small else (2048 if pair == "7b1b" else 4096, t.chunk)
    n, vocab, size = 3*chunk, 128256, 100000
    torch.manual_seed(123)
    device = torch.device("cuda")
    head = (torch.randn(vocab, width, device=device)/width**.5).requires_grad_()
    ref_head = head.detach()*.95
    h = torch.randn(n, width, device=device, requires_grad=True)
    event = torch.arange(vocab, device=device) % (size-1)
    event[-256:], event[-2:] = -1, size-1
    stop = event == size-1
    maps = event.clamp_min(0), event >= 0, stop, size, size-1
    stops = stop.nonzero().flatten()
    opts = dict(alpha=1., kd=1., joint=False, stop_anchor=.5, floor=t.floor)
    weights = head.new_full((n,), 1/n)
    chunks = []
    for start in range(0, n, chunk):
        s = slice(start, start+chunk)
        pos = torch.arange(chunk, device=device)
        where = pos[pos % 32 != 0]
        ids = (torch.arange(t.top_k, device=device)[None, :]+where[:, None]) % (size-1)
        ids[:, -1] = size-1
        p0, p1 = torch.randn(2, len(where), t.top_k, device=device).softmax(-1).half()
        chunks.append((s, h[s].detach(), pos, where, ids, p0, p1, pos % 2 == 0,
                       torch.full_like(where, t.top_k-1)))

    def step(fast):
        if fast:
            loss, _ = _ChunkedKL.apply(h, head, weights, chunks, ref_head, maps, opts, stops)
        else:
            parts = [checkpoint(local_terms, h[s], *inputs, head, ref_head, maps, opts, use_reentrant=False)[-1]
                     for s, *inputs, _ in chunks]
            loss = torch.cat(parts).mean()
        return loss.detach(), *torch.autograd.grad(loss, (h, head))

    a, b = step(False), step(True)
    errors = {key: ((x-y).norm()/x.norm().clamp_min(1e-12)).item()
              for key, x, y in zip(("loss", "hidden gradient", "head gradient"), a, b, strict=True)}
    del a, b
    times, peak = {False: [], True: []}, {False: 0, True: 0}
    for iteration in range(repeats):
        for fast in (bool(iteration % 2), not iteration % 2):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            step(fast)
            torch.cuda.synchronize()
            times[fast].append(time.perf_counter()-start)
            peak[fast] = max(peak[fast], torch.cuda.max_memory_allocated())
    old, new = (statistics.median(times[k]) for k in (False, True))
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
            "scope": "synthetic output heads and KL forward + backward", "positions": n, "chunk": chunk,
            "width": width, "vocabulary": vocab, "repeats": repeats,
            "relative L2 errors": errors, "reference median ms": 1000*old, "single pass median ms": 1000*new,
            "reference peak GB": peak[False]/1e9, "single pass peak GB": peak[True]/1e9, "speedup": old/new}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", choices=["7b1b", "14b8b"], default="7b1b")
    parser.add_argument("--small", action="store_true", help="use a narrow head and 64-position chunks")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        parser.error("Need a CUDA GPU and at least one timing repetition")
    print(json.dumps(benchmark(args.pair, args.small, args.repeats), indent=2, allow_nan=False))
