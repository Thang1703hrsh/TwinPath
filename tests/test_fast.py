"""Equivalence and resumption tests for the two-GPU profiles, runnable without vLLM."""
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run
from tests.helpers import config, rows, write_data
from twinpath import analysis, calibrate, choose, cleanup, config as settings, dense, judge, prefs, read, sample, score, weights
from twinpath.lm import frozen
from twinpath.text import answer_ids, tokenizer


class ProfileTest(unittest.TestCase):
    def test_baseline_check_still_gates_evaluation_after_dev_only(self):
        with patch.dict(os.environ, TWINPATH_PROFILE="quality"):
            cfg = settings.load("7b1b")
        jobs = {j.name: j for j in run.graph(cfg)}
        for name in ("eval_teacher_dpo", "eval_tp_main", "eval_ctpd_nll", "judge_test_answers.0",
                     "judge_test_answers.1", "judge_test", "test_labels", "analysis"):
            self.assertIn("check", jobs[name].needs)

    def test_focused_profiles_keep_the_controls_and_resume_without_retraining(self):
        for profile in ("fast", "balanced", "quality"):
            for pair in ("smoke", "light", "7b1b", "14b8b"):
                with patch.dict(os.environ, TWINPATH_PROFILE=profile):
                    cfg = settings.load(pair)
                self.assertTrue(cfg.run_name.endswith("-"+profile))
                full = {j.name: j for j in run.graph(cfg, skip_check=True)}
                dev = {j.name: j for j in run.graph(cfg, dev_only=True)}
                train = {j.name: j for j in run.graph(cfg, dense_only=True)}
                for jobs in (train, dev, full):
                    seen = set()
                    for name, job in jobs.items():
                        self.assertTrue(set(job.needs) <= seen, (name, set(job.needs)-seen))
                        seen.add(name)
                    self.assertTrue({"tp_kd", "tp_main", "tp_twin", "tp_twin_stop"} <= jobs.keys())
                    self.assertEqual("tp_twin_balanced" in jobs, profile != "fast")
                    self.assertEqual("calibrate" in jobs, profile == "quality")
                    if profile == "quality":
                        self.assertIn("calibrate", jobs["tp_calibrated"].needs)
                        self.assertEqual(jobs["tp_post"].needs, jobs["tp_pre"].needs)
                        self.assertCountEqual(jobs["tp_post"].needs + ["calibrate"], jobs["tp_calibrated"].needs)
                        self.assertIn("read_b1.0", jobs["tp_post"].needs)
                        self.assertIn("read_t2.1", jobs["tp_kd_r2" if cfg.twinpath.rounds > 2 else "tp_kd"].needs)
                        self.assertFalse(jobs["calibrate"].gpu)
                        self.assertIn("score_teacher_pos.1", jobs["calibrate"].needs)
                        if "select_final" in jobs:
                            self.assertTrue({"dev_labels.0", "dev_labels.1"} <= set(jobs["select_final"].needs))
                    self.assertFalse({"tp_main_r1", "read_k1.0", "sample_cal", "dpo_neg", "tp_pair"} & jobs.keys())
                    self.assertIn("--also-k1", jobs["read_r1.0"].command)
                    self.assertIn("read_r1.1", jobs["tp_kd_r1"].needs)
                    self.assertIn("sample_b1", jobs["tp_twin"].needs)
                    self.assertEqual(jobs["sample_r2"].needs, ["select"])
                self.assertEqual(train, {n: dev[n] for n in train})
                self.assertEqual(dev, {n: full[n] for n in dev})
                self.assertFalse({"teacher_neg", "tp_full", "judge_test", "ctpd_origin"} & train.keys())
                self.assertFalse({"test_labels", "judge_test", "judge_test_answers.0"} & dev.keys())
                self.assertIn("test_labels", full["analysis"].needs)
                self.assertIn("--origin-only", full["weights"].command)
                for name in settings.CONTROLS:
                    self.assertTrue({name, name+"_lr2"} <= dev.keys())
                    if not cfg.eval.models or name in cfg.eval.models:
                        self.assertIn("select_final", full["eval_"+name].needs)
                for name in ("judge_dev", "judge_finalists", "judge_test"):
                    shards = [full[f"{name}_answers.{i}"] for i in range(2)]
                    assigned = [m for j in shards for m in j.command[-1].split(",")]
                    expected = full[name].command[-1].split(",")
                    self.assertCountEqual(assigned, expected[1:] if name == "judge_finalists" else expected)
                    self.assertTrue(all(j.name in full[name].needs for j in shards))
                    if name == "judge_test":
                        self.assertTrue(all(j.needs == ["select_final"] for j in shards))

    def test_selected_checkpoint_requires_a_matched_fp32_first_round(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TWINPATH_PROFILE="balanced"):
            cfg = settings.load("14b8b")
            cfg.out = Path(tmp)
            write_data(cfg, train=rows(128))
            name = "tp_twin_balanced"
            options = vars(cfg.twinpath.grid.tp_twin_balanced)
            settings.write_json(cfg.out/"select.json", {"chosen": name, **options})
            pilot = dense.plan(cfg, name)
            self.assertEqual(pilot, dense.plan(cfg, "tp_main_r1"))
            self.assertEqual(pilot[-2:], (0, 8))
            path = cfg.out/"models"/name
            record = {"job": name, "train_seed": cfg.train_seed, "schedule rounds": 4, "precision": "float32",
                      "matched prompts": True, "options": options}
            settings.write_json(path/"training.json", record)
            main, kd = dense.plan(cfg, "tp_main_r2"), dense.plan(cfg, "tp_kd_r2")
            self.assertEqual(main[1], path)
            self.assertEqual(main[-2:], (2, 8))
            self.assertEqual(main[-2:], kd[-2:])
            self.assertEqual(main[2] | {"alpha": 0.}, kd[2])
            self.assertTrue(kd[2]["equal_answers"])
            for change in ({"matched prompts": False}, {"precision": "bfloat16"}, {"schedule rounds": 2},
                           {"options": options | {"equal_answers": False}}, {"train_seed": cfg.train_seed+1}):
                settings.write_json(path/"training.json", record | change)
                with self.assertRaises(ValueError):
                    dense.plan(cfg, "tp_main_r2")


class NumericalTest(unittest.TestCase):
    def test_shared_first_read_is_two_independent_top_k_selections(self):
        torch.manual_seed(0)
        sft, dpo = torch.randn(2, 13, 5)
        args = (torch.randn(17, 5), torch.tensor([*range(12), 3, 4, 5, -1, -1]), 12, torch.arange(13)%12, 11, 5)
        both = read.top_events(sft, dpo, *args, chunk=4, also_control=True)
        self.assertTrue(np.any(both[0][0] != both[1][0]))
        for got, adapted in zip(both, (dpo, None), strict=True):
            for a, b in zip(got, read.top_events(sft, adapted, *args, chunk=4), strict=True):
                np.testing.assert_array_equal(a, b)

    def test_single_pass_matches_autograd_with_tied_embeddings_and_split_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            tok = tokenizer(cfg.student_sft)
            events = read.event_map(cfg)
            student, reference = [frozen(cfg.student_sft, torch.device("cpu")) for _ in range(2)]
            student.lm_head.weight = student.model.embed_tokens.weight
            student.requires_grad_(True)
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            student.train()
            params = list(student.parameters())
            items = [([4, 5], [6, 7, 8, 9, tok.eos_token_id], 0, True),
                     ([4, 5], [9, 8, 7, 6, 5, 4, 3, 7], 1, False),
                     ([7, 9], [6, 4], 2, True)]
            positions = sum(len(y) for _, y, *_ in items)
            data = dict(t=np.array([0, 2, 4, 1, 7], dtype=np.int32),
                        ids=np.array([[0, 1, events.eos], [1, events.eos, 2], [events.eos, 3, 4],
                                      [4, 2, events.eos], [1, 3, events.eos]], dtype=np.int32),
                        p0=np.full((5, 3), .15, np.float16), p1=np.full((5, 3), .25, np.float16))
            for balanced, alpha in ((False, 1.), (True, 1.), (True, 0.)):
                options = dict(alpha=alpha, kd=1., floor=1e-4, joint=False, stop_anchor=.5, equal_answers=balanced)
                batch = dense.Batch(student, reference, data, [0, 3, 5, 5], events, options, chunk=3)
                terms, owner = batch(items)
                exact = (torch.stack([terms[-1][owner == i].mean() for i in range(len(items))]).mean()
                         if balanced else terms[-1].mean())
                expected = torch.autograd.grad(1.7*exact, params)
                for split in ([items], [items[:1], items[1:]]):
                    chunks = [batch.train_kl(g, positions, len(items)) for g in split]
                    value = sum(x[0] for x in chunks)
                    torch.testing.assert_close(value, exact, atol=2e-6, rtol=2e-6)
                    for k, key in enumerate(("gap", "prior", "drift")):
                        self.assertAlmostEqual(sum(x[1][key] for x in chunks), terms[k].mean().item(), places=5)
                    actual = torch.autograd.grad(1.7*value, params)
                    for got, want in zip(actual, expected, strict=True):
                        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
            data["ids"][0, 2] = 2
            with self.assertRaisesRegex(ValueError, "stop event"):
                batch.train_kl(items, positions, len(items))


class TinyWorkflowTest(unittest.TestCase):
    def test_focused_training_then_dev_and_test(self):
        self.run_profile("balanced", "tp_twin_balanced")

    def test_quality_training_then_dev_and_test(self):
        self.run_profile("quality", "tp_calibrated")

    def run_profile(self, profile, expected):
        """Run real tiny transformers. Substitute local data, generation, rewards and benchmark results."""
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            cfg = config(tmp, twinpath={"rounds": 4, "chunk": 9})
            cfg.profile = profile
            with patch.dict(os.environ, TWINPATH_PROFILE=profile):
                cfg.twinpath.grid = settings.load("7b1b").twinpath.grid
            cfg.eval.tasks, cfg.eval.extra = ["truthfulqa_mc2", "winogrande"], []
            modules = (analysis, calibrate, choose, cleanup, dense, judge, prefs, read, sample, score, weights)
            for module in modules:
                stack.enter_context(patch.object(module, "load", return_value=cfg))
            stack.enter_context(patch.object(analysis, "ROOT", Path(tmp)))
            stack.enter_context(patch("torch.cuda.is_available", return_value=False))

            def generate(model, prompts, **kwargs):
                if str(model) not in (cfg.student_sft, cfg.teacher):
                    self.assertTrue((Path(model)/"model.safetensors").exists())
                tok = tokenizer(cfg.teacher if str(model) == cfg.teacher else cfg.student_sft)
                word = "Good" if Path(model).name == expected else "Fine"
                return [[{"ids": answer_ids(tok, f"{word} answer {i}."), "ended": True}]
                        for i in range(len(prompts))]

            for module in (sample, judge):
                stack.enter_context(patch.object(module, "generate", generate))
            stack.enter_context(patch.object(judge, "rewards",
                                            lambda _, pairs, budget: [float(a.startswith("Good")) for p, a in pairs]))
            write_data(cfg, train=rows(12, 1), cal=rows(2, 2), dev=rows(4, 3), test=rows(4, 4))
            done = {"data"}
            for flags in ({"dense_only": True}, {"dev_only": True}, {"skip_check": True}):
                for job in run.graph(cfg, **flags):
                    if job.name in done:
                        continue
                    self.assertTrue(set(job.needs) <= done)
                    if job.name.startswith("eval_"):
                        for task in cfg.eval.tasks:
                            folder = cfg.out/"eval"/job.name.removeprefix("eval_")
                            settings.write_json(folder/f"{task}.json", {"value": .5, "stderr": .1})
                            settings.write_json(folder/f"{task}.docs.json", {"a": 1., "b": 0.})
                    else:
                        module = next(m for m in modules if m.__name__ == job.command[2])
                        module.main(job.command[3:])
                    done.add(job.name)
                if "dense_only" in flags:
                    self.assertFalse((cfg.out/"select_final.json").exists())
                    self.assertFalse((cfg.out/"paths/cal.jsonl").exists())
                if "dev_only" in flags:
                    self.assertTrue((cfg.out/"select_final.json").exists())
                    self.assertFalse(list((cfg.out/"judge").glob("test.*")))
                    self.assertFalse((cfg.out/"judge/labels").exists())
                    if profile == "quality":
                        final = settings.read_json(cfg.out/"select_final.json")
                        self.assertIn("tp_kd", final["table"]["tp_full"]["vs"])
                        self.assertFalse(final["table"]["tp_full"]["labels"]["active"])
            self.assertTrue((Path(tmp)/"results/tiny/report.md").exists())
            self.assertIn("equal answer weights", (Path(tmp)/"results/tiny/report.md").read_text(encoding="utf-8"))
            self.assertTrue((cfg.out/"judge/labels/tp_kd.json").exists())
            # Check the adapter-disabled readings against a truly separate, unadapted teacher.
            shared, _ = read.readings(cfg, "k1", 3)
            for shard in ("0/2", "1/2"):
                read.main(["--pair", "tiny", "--set", "k1", "--shard", shard])
            separate, _ = read.readings(cfg, "k1", 3)
            for key in shared:
                np.testing.assert_array_equal(shared[key], separate[key])
            winner = settings.read_json(cfg.out/"select.json")["chosen"]
            self.assertEqual(winner, expected)
            if profile == "quality":
                selection = settings.read_json(cfg.out/"select.json")
                self.assertEqual(len(selection["fixed paths"]), 3)
                self.assertEqual(selection["alpha"], .5)
                self.assertTrue((Path(tmp)/"results/tiny/dev_labels.csv").exists())
                self.assertTrue((cfg.out/"judge/dev_labels/ctpd_origin_lr2.json").exists())
                # An unread answer on KD's teacher path must also be excluded from TwinPath.
                metadata = cfg.out/"reads/b2.0of2.json"
                meta = settings.read_json(metadata)
                settings.write_json(metadata, meta | {"paths": 1, "unread paths": 1, "unread indices": [0]})
                for branch in ("tp_main_r2", "tp_kd_r2"):
                    groups, *_ = dense.load_sets(cfg, dense.plan(cfg, branch)[0], tokenizer(cfg.student_sft), matched=True)
                    self.assertEqual(len(groups), 2)
                settings.write_json(metadata, meta)
            first = cfg.out/"models"/winner
            self.assertEqual(settings.read_json(cfg.out/"paths/r2.info.json")["model"], str(first))
            self.assertEqual(settings.read_json(cfg.out/"logs/tp_main_r2.summary.json")["start"], str(first))
            for model in ("tp_main", "tp_kd"):
                record = settings.read_json(cfg.out/"models"/model/"training.json")
                if profile == "quality":
                    self.assertEqual(record["options"]["alpha"], .5 if model == "tp_main" else 0.)
                    self.assertEqual(record["options"]["stop_anchor"], 1.)
                else:
                    self.assertTrue(record["options"]["equal_answers"])
                self.assertEqual((record["offset"], record["schedule updates"]), (9, 12))
            # A replay of the selected first round must produce exactly the saved pilot.
            dense.main(["--pair", "tiny", "--job", "tp_main_r1"])
            from safetensors.torch import load_file
            saved, replay = (load_file(p/"model.safetensors") for p in (first, cfg.out/"models/tp_main_r1"))
            torch.testing.assert_close(saved, replay, rtol=0, atol=0)
