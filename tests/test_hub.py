"""Uploads to the Hugging Face Hub: names, the upload jobs, what is uploaded and the scheduling. No network: the Hub
client is replaced by a recorder."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run
from twinpath import config as settings, hub


class FakeApi:
    calls = []
    failures = []   # errors raised by the next create_commit calls

    def __init__(self, *args, **kwargs):
        pass

    def create_repo(self, repo, **options):
        FakeApi.calls.append(("repo", repo, options))

    def create_commit(self, repo, operations, **options):
        if FakeApi.failures:
            raise FakeApi.failures.pop(0)
        FakeApi.calls.append(("commit", repo, sorted(op.path_in_repo for op in operations), options))
        return SimpleNamespace(commit_url=f"https://huggingface.co/{repo}/commit/1")


class Refused(Exception):
    response = SimpleNamespace(status_code=403)


class NameTest(unittest.TestCase):
    def test_students_start_with_llama_and_teacher_adapters_with_qwen(self):
        small, large = settings.load("7b1b"), settings.load("14b8b")
        self.assertEqual(hub.repo_id(small, "me", "tp_main"), "me/Llama-3.2-1B-twinpath-7b1b-tp_main")
        self.assertEqual(hub.repo_id(large, "me", "dpo_lr2"), "me/Llama-3.1-8B-twinpath-14b8b-dpo_lr2")
        self.assertEqual(hub.repo_id(small, "me", "teacher_pos"), "me/Qwen2.5-7B-Instruct-twinpath-7b1b-teacher_pos")
        self.assertEqual(hub.results_id(large, "me"), "me/twinpath-14b8b-results")
        with patch.dict("os.environ", TWINPATH_TRAIN_SEED="42"):
            self.assertEqual(hub.repo_id(settings.load("7b1b"), "me", "tp_kd"), "me/Llama-3.2-1B-twinpath-7b1b-seed42-tp_kd")

    def test_invalid_names_fail_before_the_run(self):
        cfg = settings.load("7b1b")
        for namespace in ("bad name", "-me", "a--b", "x"*97):
            with self.assertRaises(ValueError):
                hub.repo_id(cfg, namespace, "tp_main")
        with self.assertRaises(ValueError):
            run.graph(cfg, namespace="bad name")


class GraphTest(unittest.TestCase):
    def test_without_a_namespace_the_graph_is_unchanged(self):
        for pair in ("smoke", "light", *settings.pairs()):
            cfg = settings.load(pair)
            for dev_only in (False, True):
                names = [j.name for j in run.graph(cfg, dev_only=dev_only)]
                self.assertFalse(any(n.startswith("hub_") for n in names))
                self.assertEqual(names, [j.name for j in run.study(cfg, dev_only=dev_only)])

    def test_final_uploads_follow_their_checkpoints_and_the_chosen_rate(self):
        for pair in ("smoke", *settings.pairs()):
            cfg = settings.load(pair)
            jobs = {j.name: j for j in run.graph(cfg, namespace="me")}
            uploads = {n: j for n, j in jobs.items() if j.upload}
            self.assertEqual(set(uploads), {"hub_teacher_pos", "hub_tp_main", "hub_tp_span", "hub_tp_full", "hub_tp_kd",
                                            "hub_dpo", "hub_dpo_nll", "hub_ctpd_origin", "hub_ctpd_nll", "hub_tisdpo",
                                            "hub_results"})
            self.assertEqual(uploads["hub_tp_main"].needs, ["tp_main"])
            self.assertEqual(set(uploads["hub_dpo"].needs), {"select_final", "dpo", "dpo_lr2"})
            self.assertIn("--chosen", uploads["hub_dpo"].command)
            self.assertEqual(uploads["hub_results"].needs, ["analysis"])
            self.assertTrue(all(not j.gpu and set(j.needs) <= jobs.keys() for j in uploads.values()))
            self.assertFalse(any(n.startswith("hub_") for j in jobs.values() for n in j.needs))   # nothing waits

    def test_development_run_uploads_its_own_results(self):
        jobs = {j.name: j for j in run.graph(settings.load("7b1b"), dev_only=True, namespace="me")}
        self.assertEqual(jobs["hub_results_dev"].needs, ["select_final"])
        self.assertFalse({"hub_results", "hub_tisdpo"} & jobs.keys())

    def test_all_and_twinpath_choices(self):
        cfg = settings.load("7b1b")
        everything = {j.name for j in run.graph(cfg, namespace="me", upload="all") if j.upload}
        self.assertTrue({"hub_teacher_neg", "hub_dpo_lr2", "hub_tp_a1", "hub_tp_joint", "hub_ctpd_random"} <= everything)
        self.assertFalse(any(run.ROUND.fullmatch(n.removeprefix("hub_")) for n in everything))
        few = {j.name for j in run.graph(cfg, namespace="me", upload="twinpath", public=True) if j.upload}
        self.assertEqual(few, {"hub_teacher_pos", "hub_tp_main", "hub_tp_span", "hub_tp_full", "hub_tp_kd", "hub_results"})
        self.assertTrue(all("--public" in j.command for j in run.graph(cfg, namespace="me", public=True) if j.upload))

    def test_the_quality_profile_uploads_its_own_models_under_its_own_names(self):
        with patch.dict("os.environ", TWINPATH_PROFILE="quality"):
            cfg = settings.load("7b1b")
            self.assertEqual(hub.repo_id(cfg, "me", "tp_main"), "me/Llama-3.2-1B-twinpath-7b1b-quality-tp_main")
            final = {j.name for j in run.graph(cfg, namespace="me") if j.upload}
            self.assertEqual(final, {"hub_teacher_pos", "hub_tp_main", "hub_tp_span", "hub_tp_full", "hub_tp_kd",
                                     "hub_dpo", "hub_dpo_nll", "hub_ctpd_origin", "hub_ctpd_nll", "hub_results"})
            everything = {j.name for j in run.graph(cfg, namespace="me", upload="all") if j.upload}
            self.assertTrue({"hub_tp_pre", "hub_tp_post", "hub_tp_calibrated", "hub_tp_twin_balanced"} <= everything)
            dense = {j.name for j in run.graph(cfg, dense_only=True, namespace="me") if j.upload}
            self.assertEqual(dense, {"hub_teacher_pos", "hub_tp_main", "hub_tp_kd"})


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cfg = settings.load("smoke")
        self.cfg.out = Path(self.temp.name)/"smoke"
        self.cfg.run_name = "smoke-test-upload"
        FakeApi.calls, FakeApi.failures = [], []
        self.patches = [patch.object(hub, "load", return_value=self.cfg), patch("huggingface_hub.HfApi", FakeApi),
                        patch.object(hub.time, "sleep")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.temp.cleanup()

    def write(self, name, text="x"):
        path = self.cfg.out/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_a_checkpoint_is_one_private_commit_with_its_card(self):
        for name in ("models/tp_main/model.safetensors", "models/tp_main/config.json", "models/tp_main/training.json",
                     "models/tp_main.tmp/model.safetensors"):
            self.write(name)
        hub.main(["--pair", "smoke", "--namespace", "me", "--model", "tp_main"])
        repo = "me/Llama-3.2-1B-twinpath-smoke-test-upload-tp_main"
        self.assertEqual(FakeApi.calls[0], ("repo", repo, {"repo_type": "model", "private": True, "exist_ok": True}))
        self.assertEqual(FakeApi.calls[1][2], ["README.md", "config.json", "model.safetensors", "training.json"])
        card = hub.model_card(self.cfg, repo, "tp_main", False)
        self.assertIn("Built with Llama", card)
        self.assertIn(f"base_model: {self.cfg.student_sft}", card)

    def test_a_control_uploads_the_rate_chosen_on_dev(self):
        self.write("models/dpo_lr2/model.safetensors")
        settings.write_json(self.cfg.out/"select_final.json", {"controls": {"dpo": {"chosen": "dpo_lr2"}}})
        hub.main(["--pair", "smoke", "--namespace", "me", "--model", "dpo", "--chosen"])
        self.assertEqual(FakeApi.calls[-1][1], "me/Llama-3.2-1B-twinpath-smoke-test-upload-dpo_lr2")

    def test_the_teacher_adapter_replaces_the_peft_card(self):
        for name in ("adapters/teacher_pos/adapter_model.safetensors", "adapters/teacher_pos/README.md"):
            self.write(name)
        hub.main(["--pair", "smoke", "--namespace", "me", "--model", "teacher_pos", "--public"])
        self.assertEqual(FakeApi.calls[0][2]["private"], False)
        self.assertEqual(FakeApi.calls[1][2], ["README.md", "adapter_model.safetensors"])
        card = hub.model_card(self.cfg, "me/x", "teacher_pos", True)
        self.assertIn("library_name: peft", card)
        self.assertIn("PeftModel.from_pretrained", card)

    def test_results_leave_out_data_paths_logs_and_server_names(self):
        for name in ("select_final.json", "judge/dev.tp_main.json", "eval/tp_main/gsm8k.json", "logs/tp_main.summary.json",
                     "logs/tp_main.log", "data/train.jsonl", "paths/r1.jsonl", "judge/dev.x.json.tmp"):
            self.write(name)
        settings.write_json(self.cfg.out/"done/tp_main.json", {"seconds": 5, "gpu": "0", "host": "me@10.0.0.2",
                                                                 "finished": "2026-12-16 10:00:00"})
        hub.main(["--pair", "smoke", "--namespace", "me", "--results"])
        kind, repo, names, options = FakeApi.calls[-1]
        self.assertEqual(repo, "me/twinpath-smoke-test-upload-results")
        self.assertEqual(options["repo_type"], "dataset")
        self.assertEqual(set(names), {"README.md", "run/select_final.json", "run/judge/dev.tp_main.json",
                                      "run/eval/tp_main/gsm8k.json", "run/logs/tp_main.summary.json",
                                      "run/settings.json", "run/timings.json"})
        timings = hub.extras(self.cfg)["run/timings.json"]
        self.assertEqual(timings["tp_main"], {"seconds": 5, "gpu": "0", "finished": "2026-12-16 10:00:00", "worker": True})
        self.assertNotIn("10.0.0.2", json.dumps(hub.extras(self.cfg)))

    def test_network_failures_are_retried_and_refusals_are_not(self):
        self.write("models/tp_kd/model.safetensors")
        FakeApi.failures = [ConnectionError("reset")]
        hub.main(["--pair", "smoke", "--namespace", "me", "--model", "tp_kd"])
        self.assertEqual(FakeApi.calls[-1][0], "commit")
        FakeApi.failures = [Refused("no")]
        with self.assertRaises(Refused):
            hub.main(["--pair", "smoke", "--namespace", "me", "--model", "tp_kd"])

    def test_a_missing_checkpoint_fails(self):
        with self.assertRaises(FileNotFoundError):
            hub.main(["--pair", "smoke", "--namespace", "me", "--model", "tp_full"])


class AccessTest(unittest.TestCase):
    def check(self, me):
        api = SimpleNamespace(whoami=lambda: me)
        with patch("huggingface_hub.HfApi", lambda *a, **k: api):
            return hub.check("team")

    def test_namespace_and_write_access_are_checked_first(self):
        user = {"name": "me", "orgs": [{"name": "team"}], "auth": {"accessToken": {"role": "write"}}}
        self.assertEqual(self.check(user), "me")
        with self.assertRaises(SystemExit):
            self.check(user | {"orgs": []})
        with self.assertRaises(SystemExit):
            self.check(user | {"auth": {"accessToken": {"role": "read"}}})


class SchedulingTest(unittest.TestCase):
    def test_uploads_run_one_at_a_time_beside_the_cpu_jobs(self):
        with tempfile.TemporaryDirectory() as root:
            record = Path(root)/"times.txt"
            cfg = settings.namespace({"pair": "tiny"})
            cfg.out = Path(root)/"tiny"

            def job(name, upload):
                script = (f"import time; a = time.time(); time.sleep(.8); "
                          f"open({str(record)!r}, 'a').write(f'{name} {{a}} {{time.time()}}\\n')")
                return run.Job(name, [sys.executable, "-c", script], [], gpu=False, upload=upload)
            jobs = [job("c1", False), job("c2", False), job("u1", True), job("u2", True)]
            self.assertTrue(run.Scheduler(cfg, jobs, []).run())
            times = {n: (float(a), float(b)) for n, a, b in (line.split() for line in record.read_text().splitlines())}
            first = [times[n] for n in ("c1", "c2", "u1")]
            self.assertLess(max(a for a, _ in first), min(b for _, b in first))   # all three ran together
            (a1, b1), (a2, b2) = sorted([times["u1"], times["u2"]])
            self.assertLessEqual(b1, a2)   # never two uploads at once


if __name__ == "__main__":
    unittest.main()
