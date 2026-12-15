"""The job graph, the scheduler, the selection rule and the report, without any model."""
import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import run
from twinpath import analysis, config as settings
from twinpath.judge import compare
from twinpath.paper import TABLE2, TASKS, row
from twinpath.choose import choose


class GraphTest(unittest.TestCase):
    def test_every_pair_has_a_complete_graph(self):
        for pair in ("smoke", *settings.pairs()):
            cfg = settings.load(pair)
            names = [j.name for j in run.graph(cfg)]
            self.assertEqual(len(names), len(set(names)))
            if pair == "smoke":
                self.assertEqual({n for n in names if n.startswith("eval_")}, {"eval_teacher", "eval_base", "eval_sft",
                                 "eval_teacher_dpo", "eval_dpo", "eval_ctpd_origin", "eval_tp_main"})
                continue
            for model in ("ctpd_origin", "ctpd_random", "ctpd_average", "ctpd_student_est", "ctpd_teacher_student",
                          "ctpd_student_ref", "tisdpo", "dpo", "dpo_nll", "tp_main", "tp_joint"):
                self.assertIn(f"eval_{model}", names)
            self.assertIn("tp_main_r1" if cfg.twinpath.rounds > 1 else "tp_main", names)
            self.assertNotIn("check", [j.name for j in run.graph(cfg, skip_check=True)])

    def test_the_check_gates_all_training(self):
        jobs = {j.name: j for j in run.graph(settings.load("14b8b"))}

        def needs(name, seen):
            for n in jobs[name].needs:
                if n not in seen:
                    seen.add(n)
                    needs(n, seen)
            return seen
        for name, job in jobs.items():
            if name not in ("data", "eval_teacher", "eval_base", "eval_sft", "check"):
                self.assertIn("check", needs(name, set()), name)


@unittest.skipIf(sys.platform == "win32", "the server runs Linux")
class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)/"tiny"
        self.record = Path(self.temp.name)/"order.txt"
        self.cfg = settings.namespace({"pair": "tiny"})
        self.cfg.out = self.out

    def tearDown(self):
        self.temp.cleanup()

    def job(self, name, needs=(), gpu=True, code=0, seconds=0.2):
        script = (f"import os, time; time.sleep({seconds}); "
                  f"open({str(self.record)!r}, 'a').write({name!r}+' '+os.environ['CUDA_VISIBLE_DEVICES']+'\\n'); "
                  f"raise SystemExit({code})")
        return run.Job(name, [sys.executable, "-c", script], list(needs), gpu)

    def lines(self):
        return [line.split() for line in self.record.read_text().splitlines()]

    def test_order_gpus_failures_and_resume(self):
        jobs = [self.job("a"), self.job("b", ["a"]), self.job("c", ["a"]), self.job("cpu", gpu=False),
                self.job("broken", ["b"], code=1), self.job("after", ["broken"]), self.job("d", ["b", "c"])]
        ok = run.Scheduler(self.cfg, jobs, ["0", "1"]).run()
        self.assertFalse(ok)
        order = [line[0] for line in self.lines()]
        self.assertLess(order.index("a"), min(order.index("b"), order.index("c")))
        self.assertLess(max(order.index("b"), order.index("c")), order.index("d"))
        self.assertNotIn("after", order)
        self.assertEqual({line[1] for line in self.lines() if len(line) > 1} - {"0", "1"}, set())
        self.assertEqual([line for line in self.lines() if line[0] == "cpu"], [["cpu"]])   # no GPU
        self.assertTrue((self.out/"done/d.json").exists() and not (self.out/"done/broken.json").exists())
        self.assertEqual(settings.read_json(self.out/"status.json")["failed"].keys(), {"broken"})
        jobs[4] = self.job("broken", ["b"])   # fixed, and everything finished before stays finished
        self.record.unlink()
        self.assertTrue(run.Scheduler(self.cfg, jobs, ["0"]).run())
        self.assertEqual([line[0] for line in self.lines()], ["broken", "after"])

    def test_gpu_jobs_wait_for_a_free_gpu(self):
        jobs = [self.job(f"g{k}", seconds=.6) for k in range(4)]
        begin = time.time()
        self.assertTrue(run.Scheduler(self.cfg, jobs, ["0", "1"]).run())
        self.assertGreater(time.time()-begin, 1.1)   # four jobs of 0.6 s on two GPUs

    def test_only_refuses_unfinished_needs(self):
        jobs = [self.job("a"), self.job("b", ["a"])]
        self.assertFalse(run.Scheduler(self.cfg, jobs, ["0"], {"b"}).run())
        self.assertFalse(self.record.exists())


def judged(n, reward, length, ended=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return [{"reward": float(reward+rng.normal()), "tokens": int(length*rng.uniform(.5, 1.5)), "chars": int(4*length*rng.uniform(.5, 1.5)),
             "ended": bool(rng.random() < ended)} for _ in range(n)]


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.rule = settings.namespace({"min_length_ratio": .5, "max_length_ratio": 2.0, "max_completion_drop": .05})
        self.reference = judged(400, 0.0, 100)

    def test_collapsed_and_rambling_models_are_rejected(self):
        rows_ = {"short": judged(400, 3.0, 5, seed=1), "long": judged(400, 3.0, 400, seed=2),
                 "unfinished": judged(400, 3.0, 100, .5, seed=3), "good": judged(400, .5, 90, seed=4)}
        best, passed, table = choose(list(rows_), rows_, self.reference, self.rule)
        self.assertEqual((best, passed), ("good", True))
        self.assertEqual([table[n]["passes"] for n in ("short", "long", "unfinished", "good")], [False, False, False, True])
        self.assertGreater(table["good"]["win at equal length"], .55)

    def test_without_a_passing_candidate_the_best_win_rate_is_kept_and_flagged(self):
        rows_ = {"short": judged(400, 3.0, 5, seed=1), "shorter": judged(400, 1.0, 5, seed=2)}
        best, passed, _ = choose(list(rows_), rows_, self.reference, self.rule)
        self.assertEqual((best, passed), ("short", False))

    def test_equal_length_win_removes_the_effect_of_length(self):
        rng = np.random.default_rng(5)
        a, b = [], []
        for _ in range(4000):
            x, y = int(rng.integers(50, 150)), int(rng.integers(50, 150))
            # Only length decides the reward, and the first model writes 20 characters more.
            a.append({"reward": x+20+5*rng.normal(), "chars": x+20, "tokens": x, "ended": True})
            b.append({"reward": y+5*rng.normal(), "chars": y, "tokens": y, "ended": True})
        result = compare(a, b)
        self.assertGreater(result["win"], .55)
        self.assertLess(abs(result["win at equal length"]-.5), .05)


class ReportTest(unittest.TestCase):
    def test_report_from_partial_results(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            cfg = settings.load("14b8b")
            cfg.out = root/"runs"
            original = analysis.load, analysis.ROOT
            analysis.load, analysis.ROOT = lambda pair: cfg, root
            try:
                rng = np.random.default_rng(0)
                values = {"sft": .5, "ctpd_origin": .53, "tp_main": .56, "ctpd_random": .4}
                for name, level in values.items():
                    for task in [*TASKS, "ifeval"]:
                        docs = {f"t/{i}": float(rng.random() < level) for i in range(300)}
                        (cfg.out/"eval"/name).mkdir(parents=True, exist_ok=True)
                        (cfg.out/"eval"/name/f"{task}.docs.json").write_text(json.dumps(docs))
                        value = np.mean(list(docs.values()))
                        (cfg.out/"eval"/name/f"{task}.json").write_text(json.dumps({"value": value, "stderr": .03}))
                for name in ("sft", "tp_main"):
                    settings.write_json(cfg.out/"judge"/f"test.{name}.json", judged(50, values[name], 80, seed=len(name)))
                analysis.main(["--pair", "14b8b"])
            finally:
                analysis.load, analysis.ROOT = original
            folder = root/"results/14b8b"
            report = (folder/"report.md").read_text(encoding="utf-8")
            paper = row(TABLE2["Random"])["average"]
            self.assertIn(f"{paper:.2f}", report)
            self.assertIn("TwinPath − SFT", report)
            self.assertIn("| DPO | – |", report)   # a model without results
            for name in ("table1", "table2", "table3", "twinpath", "differences", "preference"):
                self.assertTrue((folder/f"{name}.csv").exists(), name)
            for name in ("table2", "gains", "lengths"):
                self.assertTrue((folder/f"{name}.png").exists(), name)
            # The paired interval of one task equals the direct calculation.
            found = analysis.difference(cfg, "tp_main", "sft")["gsm8k"]
            a, b = (np.array(list(json.loads((cfg.out/"eval"/n/"gsm8k.docs.json").read_text()).values())) for n in ("tp_main", "sft"))
            d = 100*(a-b)
            self.assertAlmostEqual(found[0], d.mean())
            self.assertAlmostEqual(found[2]-found[1], 2*1.96*d.std(ddof=1)/math.sqrt(300))


if __name__ == "__main__":
    unittest.main()
