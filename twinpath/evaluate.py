"""Benchmarks through lm-evaluation-harness with the vLLM backend, in the setting of the CTPD paper.

The paper uses the Open LLM Leaderboard tasks with their shot counts, plain text prompts and no BOS token. Newer
versions of the harness leave BOS to the tokenizer, and Llama's tokenizer would add one, so it is switched off here.
IFEval is an addition of this repository and uses the model's chat template, because it tests following instructions.
"""
import argparse
import json
import time

from .config import load, local, read_json, selected_model, write_json
from .generate import leave
from .paper import TASKS as PAPER_TASKS
from .text import END_TOKENS, TEMPLATE_DATE, tokenizer

TASKS = {"hellaswag": (10, "acc_norm,none"), "arc_challenge": (25, "acc_norm,none"), "mmlu": (5, "acc,none"),
         "truthfulqa_mc2": (0, "acc,none"), "winogrande": (5, "acc,none"), "gsm8k": (5, "exact_match,strict-match"),
         "ifeval": (0, "prompt_level_strict_acc,none")}
CHAT = {"ifeval"}
SEEDS = dict(random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)


def source(cfg, name):
    """Model folder and, for the teacher after DPO, its adapter."""
    if name == "teacher":
        return cfg.teacher, None
    if name == "teacher_dpo":
        return cfg.teacher, cfg.out/"adapters/teacher_pos"
    if name == "base":
        return cfg.student_base, None
    if name == "sft":
        return cfg.student_sft, None
    return str(cfg.out/"models"/name), None


def dated_tokenizer(cfg, path):
    """A copy of the tokenizer with the fixed date and the end token of text.py, where the original differs."""
    tok = tokenizer(path)
    dated = tok.chat_template and "strftime_now" in tok.chat_template
    if not dated and path not in END_TOKENS:
        return local(path)
    from transformers import AutoTokenizer
    target = cfg.out/"tokenizers"/str(path).replace("/", "_")
    if not target.exists():
        copy = AutoTokenizer.from_pretrained(local(path))
        if dated:
            copy.chat_template = f'{{%- set date_string = "{TEMPLATE_DATE}" %}}\n'+copy.chat_template
        copy.eos_token = tok.eos_token
        copy.save_pretrained(target)
    return str(target)


def evaluate(cfg, name, tasks, limit=None):
    from importlib.metadata import version

    import lm_eval
    from lm_eval.models.vllm_causallms import VLLM
    folder = cfg.out/"eval"/name
    todo = [t for t in tasks if not (folder/f"{t}.json").exists()]
    if not todo:
        return
    path, adapter = source(cfg, selected_model(cfg, name))
    options = dict(pretrained=local(path), tokenizer=dated_tokenizer(cfg, path), dtype="bfloat16", add_bos_token=False,
                   max_model_len=8192, gpu_memory_utilization=.85, enable_prefix_caching=True, seed=cfg.seed)
    if adapter:
        options |= dict(lora_local_path=str(adapter), max_lora_rank=cfg.teacher_dpo.rank)
    model = VLLM(**options)
    for task in todo:
        shots, metric = TASKS[task]
        begin = time.time()
        result = lm_eval.simple_evaluate(model=model, tasks=[task], num_fewshot=shots, limit=limit, log_samples=True,
                                         apply_chat_template=task in CHAT, **SEEDS)
        values = result["results"][task]
        key, kind = metric.split(",")
        documents = {f"{sub}/{s['doc_id']}": float(s[key]) for sub, samples in result["samples"].items()
                     for s in samples if s.get("filter", kind) == kind}
        write_json(folder/f"{task}.docs.json", documents)
        error = values.get(f"{key}_stderr,{kind}")   # the harness writes "N/A" where it has none
        row = {"task": task, "shots": shots, "metric": metric, "value": values[metric],
               "stderr": error if isinstance(error, (int, float)) else None, "limit": limit,
               "seconds": time.time()-begin,
               "model": str(path), "lm_eval": version("lm_eval"), "vllm": version("vllm")}
        if task == "gsm8k":
            row["flexible"] = values.get("exact_match,flexible-extract")
        write_json(folder/f"{task}.json", row)
        print(f"{name} {task}: {100*row['value']:.2f} ({row['seconds']:.0f}s)", flush=True)


def summary(cfg, name):
    """{task: percentage} of a finished evaluation, and the six-task mean of the paper's tables."""
    folder = cfg.out/"eval"/name
    out = {t: 100*read_json(folder/f"{t}.json")["value"] for t in [*cfg.eval.tasks, *cfg.eval.extra]
           if (folder/f"{t}.json").exists()}
    if all(t in out for t in PAPER_TASKS):
        out["average"] = sum(out[t] for t in PAPER_TASKS)/len(PAPER_TASKS)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    tasks = [*cfg.eval.tasks, *([] if args.model == "base" else cfg.eval.extra)]
    evaluate(cfg, args.model, tasks, cfg.eval.limit)
    print(args.model, json.dumps(summary(cfg, args.model)), flush=True)


if __name__ == "__main__":
    main()
    leave()
