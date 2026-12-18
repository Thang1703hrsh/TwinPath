"""Preference calibration and development checks without downloaded models."""
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tests.helpers import config, rows, write_data
from twinpath import calibrate, choose, config as settings, dense, score


class CalibrationTest(unittest.TestCase):
    def test_direction_neutrality_and_small_sample_fallback(self):
        x = np.zeros((100, 3))
        neutral = calibrate.calibrate(x, 2)
        self.assertEqual(neutral["alpha"], .5)
        self.assertAlmostEqual(neutral["log loss"]["0.0"], math.log(2))
        for sign, expected in [(1., .75), (-1., .25)]:
            x[:, 2] = sign
            result = calibrate.calibrate(x, 2)
            self.assertEqual(result["alpha"], expected)
            self.assertAlmostEqual(result["log loss"]["1.0"], np.logaddexp(0., -sign))
            self.assertEqual(calibrate.calibrate(x[:29], 2)["alpha"], .5)
        x[0, 2] = np.nan
        with self.assertRaises(ValueError):
            calibrate.calibrate(x, 2)

    def test_overconfident_teacher_is_tempered(self):
        # Optimal log odds of a 3:1 split are log(3). The teacher supplies twice that.
        rng = np.random.default_rng(5)
        data = rng.normal(size=(800, 3))
        data[:, 2] = 2*math.log(3)*np.where(np.arange(800) < 600, 1., -1.)
        result = calibrate.calibrate(data, 0)
        self.assertEqual(result["alpha"], .5)
        self.assertLess(result["log loss"]["0.5"], result["log loss"]["1.0"])
        self.assertEqual(result, calibrate.calibrate(data, 0))

    def test_calibration_filters_and_checks_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(tmp)
            pairs = rows(4)
            pairs[0].update(chosen="Yes", rejected="No")
            pairs[1]["tie"] = True
            pairs[2]["chosen"] = "No "*300
            pairs[3]["chosen"] = pairs[3]["rejected"]
            write_data(cfg, cal=pairs)
            views = score.views(cfg, "teacher", score.untied(cfg, "cal"))
            base = {"chosen": [-np.ones(len(c)) for p, c, r in views],
                    "rejected": [-np.ones(len(r)) for p, c, r in views]}
            post = {"chosen": [c.copy() for c in base["chosen"]], "rejected": base["rejected"]}
            post["chosen"][0][0] += .75
            with patch.object(calibrate, "read_scores", side_effect=[base, post]) as reader:
                data, n = calibrate.features(cfg)
                self.assertEqual(n, 3)
                self.assertEqual(data.shape, (1, 3))
                self.assertAlmostEqual(data[0, 2], .75*cfg.teacher_dpo.beta)
                self.assertTrue(all(c.args[-1] == "cal" for c in reader.call_args_list))
            post["chosen"][0] = post["chosen"][0][1:]
            with patch.object(calibrate, "read_scores", side_effect=[base, post]):
                with self.assertRaisesRegex(ValueError, "Misaligned"):
                    calibrate.features(cfg)

    def test_calibrated_weight_is_checked_before_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TWINPATH_PROFILE="quality"):
            cfg = settings.load("7b1b")
            cfg.out = Path(tmp)
            name = "tp_calibrated"
            settings.write_json(cfg.out/"calibration.json", {"alpha": .75})
            options = settings.pilot_options(cfg, name)
            self.assertEqual(options["alpha"], .75)
            settings.write_json(cfg.out/"select.json", {"chosen": name, **options})
            record = {"job": name, "train_seed": cfg.train_seed, "matched prompts": True, "precision": "float32",
                      "schedule rounds": cfg.twinpath.rounds, "options": options}
            settings.write_json(cfg.out/"models"/name/"training.json", record)
            self.assertEqual(settings.round_checkpoint(cfg, "tp_main", 1).name, name)
            settings.write_json(cfg.out/"calibration.json", {"alpha": .25})
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                settings.round_checkpoint(cfg, "tp_main", 1)
            settings.write_json(cfg.out/"calibration.json", {"alpha": 1.})
            with self.assertRaisesRegex(ValueError, "Invalid"):
                settings.pilot_options(cfg, name)

    def test_geometric_interpolation_with_aggregate_tail_and_fixed_stop(self):
        base = torch.tensor([[.1, .25, .35, .2, .1]]).log()
        ids = torch.tensor([[0, 1, 3]])
        pre, post = torch.tensor([[.2, .45, .1]]), torch.tensor([[.6, .05, .3]])
        event = torch.tensor([0, 1, 2, 3, 3])
        outputs = []
        for alpha in (0., .25, 1.):
            q = dense.tilted(base, ids, pre, post, event, event == 3, 4, 3, alpha=alpha, kd=1.,
                             floor=1e-4, joint=False, stop_anchor=1.).exp()[0]
            torch.testing.assert_close(q.sum(), torch.tensor(1.))
            torch.testing.assert_close(q[3:], base.exp()[0, 3:])
            outputs.append(q[:3])
        mixed = outputs[0]**.75 * outputs[2]**.25
        torch.testing.assert_close(outputs[1], .7*mixed/mixed.sum())


class LabelTest(unittest.TestCase):
    def test_reject_regression_even_if_reward_is_high(self):
        def judgments(reward):
            return [dict(id=str(i), reward=reward, ended=True, tokens=20, chars=90) for i in range(100)]

        def odds(wins):
            return {str(i): 1. if i < wins else -1. for i in range(100)}

        labels = {"sft": dict.fromkeys(odds(0), 0.), "tp_main": odds(55), "tp_kd": odds(80), "tp_span": odds(85)}
        judged = {n: judgments(r) for n, r in zip(labels, (0, 3, 1, 2), strict=True)}
        rule = settings.load("7b1b").selection
        result = choose.choose_final(judged, rule, odds=labels)
        self.assertEqual(result["chosen"], "tp_span")
        self.assertFalse(result["table"]["tp_main"]["passes"])
        self.assertEqual(result["table"]["tp_main"]["labels"]["vs"]["tp_kd"]["gap"], -.25)
        labels["tp_span"] = odds(15)
        self.assertIsNone(choose.choose_final(judged, rule, odds=labels)["chosen"])
        del labels["tp_span"]["1"]
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            choose.choose_final(judged, rule, odds=labels)

    def test_ties_and_empty_splits(self):
        for n in (0, 10, 50):
            scores = {name: dict.fromkeys(range(n), 3.) for name in ("sft", "tp_main", "tp_kd")}
            check = choose.label_checks(scores, ["tp_main"], {})["tp_main"]
            self.assertTrue(check["passes"])
            self.assertEqual(check["active"], n >= 30)
            self.assertEqual(check["agreement"], .5 if n else None)
