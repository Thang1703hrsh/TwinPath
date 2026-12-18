"""Upload checkpoints and results of one run to the Hugging Face Hub.

  python -m twinpath.hub --pair 7b1b --namespace NAME --model tp_main          one checkpoint as a model repository
  python -m twinpath.hub --pair 7b1b --namespace NAME --model dpo --chosen     the learning rate chosen on dev for dpo
  python -m twinpath.hub --pair 7b1b --namespace NAME --results                tables, judgments and scores as a dataset

run.py --hub NAME adds these as jobs, each as soon as its checkpoint exists. A repository is private unless --public
is given when it is created. Each upload is one commit, so an interrupted upload leaves the repository as it was, and
running it again replaces the files.

Repository names follow the pair and the run, and student names start with Llama, as the Llama licences ask of
derived models: NAME/Llama-3.2-1B-twinpath-7b1b-tp_main, NAME/Qwen2.5-7B-Instruct-twinpath-7b1b-teacher_pos (a LoRA
adapter) and NAME/twinpath-7b1b-results.
"""
import argparse
import json
import re
import time
from pathlib import Path

from .config import CONTROLS, REVISIONS, ROOT, load, read_json, selected_model

NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?")
TEACHER = ("teacher_pos", "teacher_neg")   # the teacher's LoRA adapters; every other checkpoint is a student
SKIP = (".tmp",)


def valid(name):
    return bool(NAME.fullmatch(name)) and "--" not in name and ".." not in name


def stem(model):
    """Llama-3.2-1B for unsloth/Llama-3.2-1B, and Llama-3.1-8B for unsloth/Meta-Llama-3.1-8B."""
    return str(model).rstrip("/").split("/")[-1].removeprefix("Meta-")


def repo_id(cfg, namespace, checkpoint):
    origin = cfg.teacher if checkpoint in TEACHER else cfg.student_base
    name = f"{stem(origin)}-twinpath-{cfg.run_name}-{checkpoint}"
    if not (valid(namespace) and valid(name)):
        raise ValueError(f"{namespace}/{name} is not a valid Hugging Face repository name")
    return f"{namespace}/{name}"


def results_id(cfg, namespace):
    name = f"twinpath-{cfg.run_name}-results"
    if not (valid(namespace) and valid(name)):
        raise ValueError(f"{namespace}/{name} is not a valid Hugging Face repository name")
    return f"{namespace}/{name}"


def folder(cfg, checkpoint):
    """The adapter or the full checkpoint written by the job of that name."""
    for kind in ("adapters", "models"):
        path = cfg.out/kind/checkpoint
        if path.is_dir():
            return path, kind == "adapters"
    raise FileNotFoundError(f"No checkpoint {checkpoint} in {cfg.out}")


def files(path, prefix=""):
    """(name in the repository, file) for every finished file under path."""
    return [(prefix+f.relative_to(path).as_posix(), f) for f in sorted(path.rglob("*"))
            if f.is_file() and not any(part.endswith(SKIP) for part in f.relative_to(path).parts)]


def revision(model):
    pinned = REVISIONS.get(model)
    return f" at revision `{pinned[:12]}`" if pinned else ""


def model_card(cfg, repo, checkpoint, adapter, chosen_for=None):
    base = cfg.teacher if adapter else cfg.student_sft
    head = ["---", f"base_model: {base}", f"library_name: {'peft' if adapter else 'transformers'}",
            "tags:", "- twinpath", "- knowledge-distillation", "- cross-tokenizer", "- preference-optimization",
            "datasets:", f"- {cfg.data.source}", "---", ""]
    text = [f"# {repo.split('/')[-1]}", "",
            f"Checkpoint `{checkpoint}` of a TwinPath run ({cfg.title}): teacher `{cfg.teacher}`"
            f"{revision(cfg.teacher)}, student `{cfg.student_sft}`{revision(cfg.student_sft)}. Run `{cfg.run_name}`, "
            f"training seed {cfg.train_seed}, preference prompts from `{cfg.data.source}`.", ""]
    if chosen_for:
        text += [f"This is the learning rate chosen for `{chosen_for}` on the development prompts.", ""]
    if adapter:
        text += [f"A LoRA adapter of rank {cfg.teacher_dpo.rank} for `{cfg.teacher}`"
                 + (", the teacher after DPO (`teacher_dpo` in the report)." if checkpoint == "teacher_pos" else "."),
                 "", "```python", "from peft import PeftModel", "from transformers import AutoModelForCausalLM", "",
                 f'base = AutoModelForCausalLM.from_pretrained("{cfg.teacher}"'
                 + (f', revision="{REVISIONS[cfg.teacher]}"' if cfg.teacher in REVISIONS else "")
                 + ', torch_dtype="bfloat16")', f'model = PeftModel.from_pretrained(base, "{repo}")', "```", ""]
    else:
        text += ["Full weights in bfloat16, with the tokenizer.", "", "```python",
                 "from transformers import AutoModelForCausalLM, AutoTokenizer", "",
                 f'model = AutoModelForCausalLM.from_pretrained("{repo}", torch_dtype="bfloat16")',
                 f'tok = AutoTokenizer.from_pretrained("{repo}")', "```", ""]
    text += ["`training.json` holds the training settings and the loss of every update.", ""]
    if not adapter:
        text += [f"Built with Llama. Use is subject to the licence of `{cfg.student_sft}` and of the Meta Llama model "
                 "it derives from.", ""]
    else:
        text += [f"Use is subject to the licence of `{cfg.teacher}`.", ""]
    return "\n".join(head+text)


def results_files(cfg):
    """The report of analysis.py, and the small JSON files of the run folder behind it. No data, paths or logs."""
    out = files(ROOT/"results"/cfg.run_name, "results/") if (ROOT/"results"/cfg.run_name).is_dir() else []
    run = cfg.out
    for name in ("select.json", "select_final.json", "calibration.json"):
        if (run/name).is_file():
            out.append((f"run/{name}", run/name))
    for sub in ("judge", "eval"):
        if (run/sub).is_dir():
            out += [(n, f) for n, f in files(run/sub, f"run/{sub}/") if f.suffix in (".json", ".jsonl")]
    if (run/"logs").is_dir():
        out += [(f"run/logs/{f.name}", f) for f in sorted((run/"logs").glob("*.json"))]
    return out


def extras(cfg):
    """Settings of the run and the time of each job, without the names of the servers."""
    timings = {}
    for marker in sorted((cfg.out/"done").glob("*.json")):
        try:
            done = read_json(marker)
        except (OSError, ValueError):
            continue
        timings[marker.stem] = {k: done.get(k) for k in ("seconds", "gpu", "finished")} | {"worker": bool(done.get("host"))}
    settings = cfg.raw | {"pair": cfg.pair, "run_name": cfg.run_name, "train_seed": cfg.train_seed,
                          "profile": getattr(cfg, "profile", "study")}
    return {"run/settings.json": settings, "run/timings.json": timings}


def results_card(cfg, repo):
    return "\n".join(["---", "tags:", "- twinpath", "- knowledge-distillation", "---", "",
                      f"# {repo.split('/')[-1]}", "",
                      f"Results of the TwinPath run `{cfg.run_name}` on {cfg.title}, training seed {cfg.train_seed}.", "",
                      "- `results/`: the report and tables of analysis.py, when the run got that far.",
                      "- `run/select.json`, `run/select_final.json`: the development choices.",
                      "- `run/judge/`: reward model judgments and answers on the development and test prompts.",
                      "- `run/eval/`: benchmark scores, per task and per question.",
                      "- `run/logs/`: training summaries. `run/settings.json` and `run/timings.json`: settings and job times.",
                      ""])


def permanent(error):
    """A wrong token, a missing namespace or a refused name fails the same way when tried again."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status in (400, 401, 403, 404, 409, 422)


def commit(repo, kind, content, card, public, message, attempts=3):
    """Create the repository if needed and add every file in one commit, trying again after network failures."""
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    for attempt in range(attempts):
        try:
            api.create_repo(repo, repo_type=kind, private=not public, exist_ok=True)
            operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path) if isinstance(path, Path)
                                             else path) for name, path in content]
            operations.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode("utf-8")))
            info = api.create_commit(repo, operations, commit_message=message, repo_type=kind)
            return info.commit_url
        except Exception as error:
            if permanent(error) or attempt == attempts-1:
                raise
            wait = 60*(attempt+1)
            print(f"upload to {repo} failed ({type(error).__name__}: {error}), trying again in {wait} s", flush=True)
            time.sleep(wait)


def check(namespace):
    """Stop before a run whose uploads would fail: no login on this server, a read-only token or a foreign namespace."""
    from huggingface_hub import HfApi
    if not valid(namespace):
        raise SystemExit(f"--hub {namespace!r} is not a valid Hugging Face user or organization name")
    try:
        me = HfApi().whoami()
    except Exception as error:
        raise SystemExit("--hub needs a Hugging Face login on this server. Run huggingface-cli login with a token "
                         f"that can write ({type(error).__name__}).")
    allowed = {me["name"], *(org["name"] for org in me.get("orgs", []))}
    if namespace not in allowed:
        raise SystemExit(f"The Hugging Face account {me['name']} cannot write to {namespace}. "
                         f"Use one of: {', '.join(sorted(allowed))}.")
    if me.get("auth", {}).get("accessToken", {}).get("role") == "read":
        raise SystemExit("The Hugging Face token on this server is read-only. Log in again with a write token.")
    return me["name"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", required=True)
    parser.add_argument("--namespace", required=True, help="Hugging Face user or organization")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--model", help="the job name of a checkpoint, such as tp_main or teacher_pos")
    what.add_argument("--results", action="store_true", help="the report, judgments and benchmark scores")
    parser.add_argument("--chosen", action="store_true", help="for a control, upload the learning rate chosen on dev")
    parser.add_argument("--public", action="store_true", help="create new repositories as public")
    args = parser.parse_args(argv)
    cfg = load(args.pair)
    if args.results:
        repo = results_id(cfg, args.namespace)
        content = results_files(cfg)
        content += [(name, json.dumps(value, indent=1, ensure_ascii=False).encode("utf-8"))
                    for name, value in extras(cfg).items()]
        url = commit(repo, "dataset", content, results_card(cfg, repo), args.public, f"Results of {cfg.run_name}")
        print(f"uploaded {len(content)} files to {repo}: {url}", flush=True)
        return
    if args.chosen and args.model not in CONTROLS:
        parser.error(f"--chosen applies to {', '.join(CONTROLS)}")
    checkpoint = selected_model(cfg, args.model) if args.chosen else args.model
    path, adapter = folder(cfg, checkpoint)
    repo = repo_id(cfg, args.namespace, checkpoint)
    content = [(n, f) for n, f in files(path) if n != "README.md"]
    size = sum(f.stat().st_size for _, f in content)
    print(f"uploading {checkpoint} from {path}, {size/1e9:.1f} GB in {len(content)} files, to {repo}", flush=True)
    card = model_card(cfg, repo, checkpoint, adapter, args.model if args.chosen else None)
    url = commit(repo, "model", content, card, args.public, f"{checkpoint} of {cfg.run_name}")
    print(f"uploaded {checkpoint} to {repo}: {url}", flush=True)


if __name__ == "__main__":
    main()
