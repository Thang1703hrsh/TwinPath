"""Download every model and dataset before any GPU job starts, so no GPU waits for the network.

  python -m twinpath.download --pairs 7b1b,14b8b
"""
import argparse

from .config import REVISIONS, load

FILES = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args(argv)
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    models, tasks, sources = set(), set(), set()
    for pair in args.pairs.split(","):
        cfg = load(pair)
        models |= {cfg.teacher, cfg.student_sft, cfg.judge.model}
        if not args.dev_only:
            models.add(cfg.student_base)
            tasks |= {*cfg.eval.tasks, *cfg.eval.extra}
        sources.add(cfg.data.source)
    for name in sorted(models):
        revision = REVISIONS.get(name)
        print("model", name, f"at {revision[:12]}" if revision else "at its latest revision", flush=True)
        # The .bin files of some repositories hold the same weights a second time.
        snapshot_download(name, revision=revision, allow_patterns=FILES,
                          ignore_patterns=["original/*", "*.pth", "*.bin", "*.gguf"])
    for source in sorted(sources):
        print("dataset", source, flush=True)
        for split in ("train_prefs", "test_prefs"):
            load_dataset(source, split=split)
    if tasks:
        from lm_eval.tasks import TaskManager, get_task_dict
        for task in sorted(tasks):
            print("benchmark", task, flush=True)
            get_task_dict([task], TaskManager())
    print("all models and datasets are in the Hugging Face cache", flush=True)


if __name__ == "__main__":
    main()
