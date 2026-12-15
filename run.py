"""Run the whole study of one teacher-student pair on the GPUs of this machine.

  python run.py --pair 7b1b              Qwen2.5-7B  -> Llama-3.2-1B
  python run.py --pair 14b8b             Qwen2.5-14B -> Llama-3.1-8B
  python run.py --pair all               both, one after the other
  python run.py --pair smoke             every stage on a few rows, to check the installation
  python run.py --pair 7b1b --dry-run    print the job graph without running it

Every job uses one GPU, and jobs run side by side as far as their dependencies allow. A finished job leaves a
marker in runs/<pair>/done, so running the same command again continues where the last run stopped. Logs are in
runs/<pair>/logs. A failed job stops only the jobs that need it.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from twinpath.config import CTPD_VARIANTS, TWINPATH_ABLATIONS, load, pairs, write_json

SHARDS = 2   # scoring and teacher reading split into this many jobs, independent of the number of GPUs
ROOT = Path(__file__).resolve().parent


@dataclass
class Job:
    name: str
    command: list
    needs: list = field(default_factory=list)
    gpu: bool = True
    clears: list = field(default_factory=list)   # outputs that --redo removes


def graph(cfg, skip_check=False):
    """All jobs of one pair in order of priority: the longest chain of dependent jobs first, evaluations last."""
    pair, grid, rounds = cfg.pair, list(vars(cfg.twinpath.grid)), cfg.twinpath.rounds
    out = []

    def job(name, module, *args, needs=(), gpu=True, clears=()):
        out.append(Job(name, [sys.executable, "-m", f"twinpath.{module}", "--pair", pair, *args], list(needs), gpu,
                       list(clears)))
        return name

    def sharded(name, module, *args, needs=(), clears=()):
        return [job(f"{name}.{k}", module, *args, "--shard", f"{k}/{SHARDS}", needs=needs, clears=clears)
                for k in range(SHARDS)]

    job("data", "data", gpu=False)
    start = [job(f"eval_{m}", "evaluate", "--model", m, clears=[f"eval/{m}"]) for m in ("teacher", "base", "sft")]
    gate = [job("check", "check", needs=start, gpu=False)] if not skip_check else []
    ready = ["data", *gate]

    teacher_sft = sharded("score_teacher_sft", "score", "--side", "teacher", "--role", "sft", needs=ready)
    for role in ("pos", "neg"):
        job(f"teacher_{role}", "prefs", "--job", f"teacher_{role}", needs=teacher_sft)
    sample_cal = job("sample_cal", "sample", "--set", "cal", needs=ready)
    sample_r1 = job("sample_r1", "sample", "--set", "r1", needs=ready)
    read = {}
    read["cal"] = sharded("read_cal", "read", "--set", "cal", needs=[sample_cal, "teacher_pos"])
    read["r1"] = sharded("read_r1", "read", "--set", "r1", needs=[sample_r1, "teacher_pos"])
    trained = [job(g, "dense", "--job", g, needs=read["r1"]+read["cal"], clears=[f"models/{g}"]) for g in grid]
    judged = ["sft", *grid]
    job("judge_dev", "judge", "--split", "dev", "--models", ",".join(judged), needs=trained,
        clears=[f"judge/dev.{m}.json" for m in judged]+[f"judge/dev.{m}.answers.json" for m in judged])
    job("select", "choose", needs=["judge_dev"], gpu=False)

    previous = None
    for k in range(1, rounds+1):
        name = "tp_main" if k == rounds else f"tp_main_r{k}"
        if k > 1:
            sampled = job(f"sample_r{k}", "sample", "--set", f"r{k}", needs=[previous])
            read[f"r{k}"] = sharded(f"read_r{k}", "read", "--set", f"r{k}", needs=[sampled])
        previous = job(name, "dense", "--job", name, needs=["select", *read[f"r{k}"], *read["cal"]],
                       clears=[f"models/{name}"])
    job("cleanup", "cleanup", needs=["tp_main"], gpu=False)

    sets = {"tp_joint": "r1", "tp_pair": "pair", "tp_offpolicy": "chosen"}
    for ablation in TWINPATH_ABLATIONS:
        s = sets[ablation]
        if s not in read:
            sampled = job(f"sample_{s}", "sample", "--set", s, needs=ready, gpu=s != "chosen")
            read[s] = sharded(f"read_{s}", "read", "--set", s, needs=[sampled, "teacher_pos"])
        job(ablation, "dense", "--job", ablation, needs=["select", *read[s], *read["cal"]], clears=[f"models/{ablation}"])

    student_sft = sharded("score_student_sft", "score", "--side", "student", "--role", "sft", needs=ready)
    for name in ("dpo", "dpo_neg", "dpo_nll"):
        job(name, "prefs", "--job", name, needs=student_sft, clears=[f"models/{name}"])
    scores = list(teacher_sft)+list(student_sft)
    for side, role, model in (("teacher", "pos", "teacher_pos"), ("teacher", "neg", "teacher_neg"),
                              ("student", "pos", "dpo"), ("student", "neg", "dpo_neg")):
        scores += sharded(f"score_{side}_{role}", "score", "--side", side, "--role", role, needs=[model])
    job("weights", "weights", needs=scores, gpu=False)
    preference = ["tisdpo", *(f"ctpd_{v}" for v in CTPD_VARIANTS)]
    for name in preference:
        job(name, "prefs", "--job", name, needs=["weights"], clears=[f"models/{name}"])

    models = ["dpo", "dpo_nll", *preference, *grid, *TWINPATH_ABLATIONS, "tp_main"]
    if cfg.eval.models:   # the smoke test scores only a few models
        models = [m for m in models if m in cfg.eval.models]
    evaluations = [job("eval_teacher_dpo", "evaluate", "--model", "teacher_dpo", needs=["teacher_pos"],
                       clears=["eval/teacher_dpo"])]
    evaluations += [job(f"eval_{m}", "evaluate", "--model", m, needs=[m], clears=[f"eval/{m}"]) for m in models]
    final = ["sft", "dpo", "dpo_nll", "tisdpo", "ctpd_origin", "tp_main"]
    job("judge_test", "judge", "--split", "test", "--models", ",".join(final), needs=final[1:],
        clears=[f"judge/test.{m}.json" for m in final]+[f"judge/test.{m}.answers.json" for m in final])
    job("analysis", "analysis", needs=[*start, *evaluations, "judge_test", "select", "weights"], gpu=False)
    names = [j.name for j in out]
    missing = {n for j in out for n in j.needs} - set(names)
    if missing or len(set(names)) != len(names):
        raise ValueError(f"Broken job graph: unknown {missing} or repeated names")
    return out


def find_gpus(given):
    if given:
        return given.split(",")
    listed = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
    found = [x.strip() for x in listed.stdout.splitlines() if x.strip()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",") if visible else found


class Scheduler:
    def __init__(self, cfg, jobs, gpus, only=None):
        self.cfg, self.jobs, self.gpus, self.only = cfg, {j.name: j for j in jobs}, gpus, only
        self.done_folder, self.log_folder = cfg.out/"done", cfg.out/"logs"
        self.log_folder.mkdir(parents=True, exist_ok=True)
        self.running, self.failed = {}, {}

    def marker(self, name):
        return self.done_folder/f"{name}.json"

    def is_done(self, name):
        return self.marker(name).exists()

    def blocked(self, job):
        """Needs that failed, or that --only leaves out without being finished."""
        return [n for n in job.needs if n in self.failed or (self.only and n not in self.only and not self.is_done(n))]

    def waiting(self):
        return [j for n, j in self.jobs.items() if not self.is_done(n) and n not in self.running and n not in self.failed
                and (not self.only or n in self.only)]

    def start(self, job, gpu):
        # PCI order makes CUDA number the GPUs like nvidia-smi does.
        env = os.environ | {"CUDA_VISIBLE_DEVICES": gpu or "", "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONUNBUFFERED": "1",
                            "TOKENIZERS_PARALLELISM": "false"}
        log = open(self.log_folder/f"{job.name}.log", "w", encoding="utf-8")
        process = subprocess.Popen(job.command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        self.running[job.name] = (process, gpu, time.time(), log)
        self.say(f"start  {job.name}" + (f" on GPU {gpu}" if gpu else " on the CPU"))

    def finish(self, name):
        process, gpu, begin, log = self.running.pop(name)
        log.close()
        seconds = round(time.time()-begin)
        if process.returncode == 0:
            write_json(self.marker(name), {"seconds": seconds, "gpu": gpu, "finished": time.strftime("%F %T")})
            self.say(f"done   {name} after {seconds//60} min {seconds%60} s")
        else:
            self.failed[name] = f"exit code {process.returncode}, see {self.log_folder/name}.log"
            self.say(f"FAILED {name} after {seconds//60} min: {self.failed[name]}")

    def say(self, text):
        print(f"[{time.strftime('%H:%M:%S')}] {self.cfg.pair} {text}", flush=True)
        write_json(self.cfg.out/"status.json", {"running": {n: {"gpu": g, "minutes": round((time.time()-b)/60)}
                                                             for n, (_, g, b, _) in self.running.items()},
                                                "done": sorted(p.stem for p in self.done_folder.glob("*.json")),
                                                "failed": self.failed})

    def stop(self):
        for name, (process, *_) in self.running.items():
            os.killpg(process.pid, signal.SIGTERM)
        for name, (process, _, _, log) in self.running.items():
            process.wait(timeout=60)
            log.close()

    def run(self):
        self.done_folder.mkdir(parents=True, exist_ok=True)
        free, slots = list(self.gpus), 2   # at most two CPU jobs at once
        self.say(f"{len(self.jobs)} jobs, {sum(self.is_done(n) for n in self.jobs)} already done, GPUs {', '.join(self.gpus)}")
        while True:
            for job in self.waiting():
                if not all(self.is_done(n) for n in job.needs):
                    continue
                if job.gpu and free:
                    self.start(job, free.pop(0))
                elif not job.gpu and sum(g is None for _, g, _, _ in self.running.values()) < slots:
                    self.start(job, None)
            if not self.running:
                break
            time.sleep(2)
            for name in [n for n, (p, *_) in self.running.items() if p.poll() is not None]:
                gpu = self.running[name][1]
                self.finish(name)
                if gpu is not None:
                    free.append(gpu)
        left = [j.name for j in self.waiting()]
        for name in left:
            self.say(f"skipped {name}: needs {', '.join(self.blocked(self.jobs[name])) or 'jobs that did not run'}")
        self.say(f"finished: {sum(self.is_done(n) for n in self.jobs)}/{len(self.jobs)} jobs done, "
                 f"{len(self.failed)} failed, {len(left)} skipped")
        return not self.failed and not left


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pair", required=True, help="7b1b, 14b8b, smoke, or all")
    parser.add_argument("--gpus", help="comma-separated GPU indices, by default all")
    parser.add_argument("--only", help="comma-separated job names; their needs must already be done")
    parser.add_argument("--redo", help="comma-separated job names to run again, with their old outputs removed")
    parser.add_argument("--skip-check", action="store_true", help="do not compare the chosen models with the paper first")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    names = pairs() if args.pair == "all" else [args.pair]
    gpus = find_gpus(args.gpus)
    if not gpus and not args.dry_run:
        raise SystemExit("No GPU found. Pass --gpus, or run with --dry-run to see the plan.")
    ok = True
    if not args.dry_run and not args.only:
        subprocess.run([sys.executable, "-m", "twinpath.download", "--pairs", ",".join(names)], cwd=ROOT, check=True)
    for pair in names:
        cfg = load(pair)
        jobs = graph(cfg, args.skip_check)
        known = {j.name: j for j in jobs}
        for name in args.redo.split(",") if args.redo else []:
            if name not in known:
                raise SystemExit(f"Unknown job {name}. --dry-run lists them.")
            for path in [cfg.out/"done"/f"{name}.json", *(cfg.out/c for c in known[name].clears)]:
                shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
        if args.dry_run:
            for j in jobs:
                state = "done" if (cfg.out/"done"/f"{j.name}.json").exists() else ("GPU" if j.gpu else "CPU")
                print(f"{state:4}  {j.name:24} needs {', '.join(j.needs) or '-'}")
            print(f"{len(jobs)} jobs, {sum(j.gpu for j in jobs)} on a GPU")
            continue
        only = set(args.only.split(",")) if args.only else None
        if only and only-set(known):
            raise SystemExit(f"Unknown jobs {only-set(known)}")
        scheduler = Scheduler(cfg, jobs, gpus, only)
        try:
            ok &= scheduler.run()
        except KeyboardInterrupt:
            print("stopping the running jobs", flush=True)
            scheduler.stop()
            raise SystemExit(130)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
