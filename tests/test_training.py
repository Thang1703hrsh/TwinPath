"""Span weights, preference losses, teacher readings, the TwinPath target and both trainers, on tiny models."""
import math
import random
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from tests.helpers import CORPUS, config, rows, write_data
from twinpath import config as settings
from twinpath import dense, prefs, read, score, weights
from twinpath.events import event_probs
from twinpath.lm import Updater, frozen, schedule
from twinpath.text import answer_ids, prompt_ids, stop_ids, tokenizer

CPU = torch.device("cpu")


def logps(path, prompt, answer):
    """Log probabilities of the answer tokens, computed directly."""
    model = frozen(path, CPU)
    ids = torch.tensor([prompt+answer])
    out = model(input_ids=ids).logits[0].float().log_softmax(-1)
    return torch.stack([out[len(prompt)-1+k, t] for k, t in enumerate(answer)]).double().numpy()


class TinyRun(unittest.TestCase):
    """A complete run on tiny models, without vLLM: every stage reads the files of the one before."""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.cfg = config(cls.temp.name)
        cls.patched = settings.load
        for module in (score, prefs, weights, read, dense):
            module.load = lambda pair, cfg=cls.cfg: cfg
        write_data(cls.cfg, train=rows(12, 1), cal=rows(2, 2), dev=rows(2, 3), test=rows(2, 4))
        for side in ("teacher", "student"):
            score.main(["--pair", "tiny", "--side", side, "--role", "sft"])
        for job in ("teacher_pos", "teacher_neg", "dpo", "dpo_neg"):
            prefs.main(["--pair", "tiny", "--job", job])
        for side, role in (("teacher", "pos"), ("teacher", "neg"), ("student", "pos"), ("student", "neg")):
            for shard in ("0/2", "1/2"):
                score.main(["--pair", "tiny", "--side", side, "--role", role, "--shard", shard])
        weights.main(["--pair", "tiny"])

    @classmethod
    def tearDownClass(cls):
        for module in (score, prefs, weights, read, dense):
            module.load = cls.patched
        cls.temp.cleanup()

    def test_scores_match_a_direct_pass(self):
        cfg = self.cfg
        data = score.untied(cfg, "train")
        got = score.read_scores(cfg, "student", "pos", "train")
        tok = tokenizer(cfg.student_sft)
        for i in (0, 5):
            answer = answer_ids(tok, data[i]["rejected"])[:cfg.data.max_answer]
            want = logps(cfg.out/"models/dpo", prompt_ids(tok, data[i]["prompt"]), answer)
            np.testing.assert_allclose(got["rejected"][i], want, atol=1e-3)

    def test_weight_variants_match_a_direct_calculation(self):
        cfg, w = self.cfg, self.cfg.weights
        data = score.untied(cfg, "train")
        student, teacher = tokenizer(cfg.student_sft), tokenizer(cfg.teacher)
        events = weights.event_map(cfg)
        lengths = {side: events.byte_lengths(side) for side in ("student", "teacher")}
        lp = {(side, role): score.read_scores(cfg, side, role, "train") for side in ("teacher", "student")
              for role in ("sft", "pos", "neg")}
        pack = {v: np.load(cfg.out/"weights"/f"{v}.npz") for v in weights.VARIANTS}
        at = {v: {"chosen": 0, "rejected": 0} for v in weights.VARIANTS}
        for i, r in enumerate(data):
            for key, sign in (("chosen", 1), ("rejected", -1)):
                s, t = answer_ids(student, r[key]), answer_ids(teacher, r[key])
                # Spans from the definition: cut where both sides have consumed the same number of bytes.
                a, b, spans, used_s, used_t = 0, 0, [], [], []
                i_s = i_t = bytes_s = bytes_t = 0
                while i_s < len(s)-1 or i_t < len(t)-1:
                    if bytes_s <= bytes_t:
                        used_s.append(i_s); bytes_s += lengths["student"][s[i_s]]; i_s += 1
                    else:
                        used_t.append(i_t); bytes_t += lengths["teacher"][t[i_t]]; i_t += 1
                    if bytes_s == bytes_t:
                        spans.append((used_s, used_t)); used_s, used_t = [], []
                spans.append(([len(s)-1], [len(t)-1]))
                limit = cfg.data.max_answer
                kept = []
                for used_s, used_t in spans:
                    if used_s[-1] >= limit or used_t[-1] >= limit:
                        break
                    kept.append((used_s, used_t))
                T = lambda role, idx: sum(float(lp["teacher", role][key][i][k]) for k in idx)
                S = lambda role, idx: sum(float(lp["student", role][key][i][k]) for k in idx)
                clamp = lambda z: w.k*math.exp(sign*w.mu*min(max(z, w.low), w.high))
                span = {"origin": [clamp(T("pos", y)-T("neg", y)) for _, y in kept],
                        "student_est": [clamp(S("pos", x)-S("neg", x)) for x, _ in kept],
                        "teacher_student": [clamp(T("sft", y)-S("sft", x)) for x, y in kept]}
                span["average"] = [v/len(x) for v, (x, _) in zip(span["origin"], kept)]
                span["student_ref"] = span["origin"]
                token = [clamp(float(lp["student", "pos"][key][i][k])-float(lp["student", "neg"][key][i][k]))
                         for x, _ in kept for k in x]
                for v in weights.VARIANTS:
                    n = int(pack[v][f"{key}_n"][i])
                    got = pack[v][f"{key}_w"][at[v][key]:at[v][key]+n]
                    at[v][key] += n
                    ref = float(pack[v][f"{key}_ref"][i])
                    self.assertEqual(n, sum(len(x) for x, _ in kept))
                    if v == "random":
                        self.assertTrue((np.abs(got) < 1).all())
                        continue
                    want = token if v == "tisdpo" else [value for value, (x, _) in zip(span[v], kept) for _ in x]
                    np.testing.assert_allclose(got, want, rtol=1e-4)
                    if v == "tisdpo":
                        expected = sum(value*float(lp["student", "sft"][key][i][k]) for value, k in zip(want, [k for x, _ in kept for k in x]))
                    elif v == "student_ref":
                        expected = sum(value*S("sft", x) for value, (x, _) in zip(span[v], kept))
                    else:
                        expected = sum(value*T("sft", y) for value, (_, y) in zip(span[v], kept))
                    self.assertAlmostEqual(ref, expected, places=2)

    def test_dpo_starts_at_zero_margin_and_follows_the_dpo_gradient(self):
        cfg = self.cfg
        data, side = prefs.examples(cfg, "dpo")
        model = frozen(cfg.student_sft, CPU).requires_grad_(True)
        batch = [data[i] for i in (1, 4, 7)]
        margin, _ = prefs.margins(model, batch, .1)
        self.assertLess(margin.abs().max().item(), 1e-4)
        F.softplus(-margin).sum().backward()
        ours = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        total = 0.0
        for p, c, _, rc, r, _, rr in batch:
            for answer, reference, sign in ((c, rc, 1), (r, rr, -1)):
                out = model(input_ids=torch.tensor([p+answer])).logits[0].float().log_softmax(-1)
                total = total+sign*(sum(out[len(p)-1+k, t] for k, t in enumerate(answer))-reference)
        # At zero margin the DPO gradient is -beta/2 times the gradient of the summed log ratio differences.
        (-.05*total).backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(ours[n], p.grad, atol=1e-3, rtol=1e-2)
        self.assertEqual(side, "student")

    def test_reverse_swaps_the_answers(self):
        a, _ = prefs.examples(self.cfg, "dpo")
        b, _ = prefs.examples(self.cfg, "dpo_neg")
        self.assertEqual([x[1] for x in a], [x[4] for x in b])
        self.assertEqual([x[3] for x in a], [x[6] for x in b])

    def test_trained_models_prefer_the_chosen_answer_more(self):
        cfg = self.cfg
        for side, role, sign in (("teacher", "pos", 1), ("teacher", "neg", -1), ("student", "pos", 1), ("student", "neg", -1)):
            own, base = (score.read_scores(cfg, side, x, "train") for x in (role, "sft"))
            gain = np.mean([sign*((own["chosen"][i].sum()-base["chosen"][i].sum())
                                  -(own["rejected"][i].sum()-base["rejected"][i].sum())) for i in range(len(own["chosen"]))])
            self.assertGreater(gain, 0)

    def test_readings_and_dense_training_learn_the_target(self):
        cfg = self.cfg
        tok = tokenizer(cfg.student_sft)
        random.seed(0)
        train = settings.read_jsonl(cfg.out/"data/train.jsonl")
        order = list(range(len(train)))
        random.Random(cfg.seed).shuffle(order)
        texts = [CORPUS[k % len(CORPUS)] for k in range(40)]
        folder = cfg.out/"paths"
        size = -(-len(train)//(cfg.twinpath.rounds*cfg.twinpath.batch))*cfg.twinpath.batch
        ranges = [order[a:a+size] for a in range(0, len(order), size)]
        sets = {"r1": (ranges[0], 1), "r2": (ranges[1], 1), "pair": (ranges[0][:len(ranges[0])//2], 2)}
        for name, (index, draws) in sets.items():
            lines = [{"id": train[i]["id"], "prompt": train[i]["prompt"],
                      "paths": [answer_ids(tok, texts[(i*draws+k) % 40])[:cfg.twinpath.horizon] for k in range(draws)]}
                     for i in index]
            settings.write_jsonl(folder/f"{name}.jsonl", lines)
        settings.write_jsonl(folder/"cal.jsonl", [{"id": str(i), "prompt": f"Q{i}?", "paths": [answer_ids(tok, CORPUS[i])]}
                                                  for i in range(4)])
        for name in (*sets, "cal"):
            for shard in ("0/2", "1/2"):
                read.main(["--pair", "tiny", "--set", name, "--shard", shard])
        self.check_reading(cfg, "r1")
        cfg.twinpath.epochs = 1
        self.check_gradient(cfg)
        for job in ("tp_a1", "tp_a3_kd"):
            dense.main(["--pair", "tiny", "--job", job])
            learned = settings.read_json(cfg.out/"logs"/f"{job}.summary.json")["unseen"]
            self.assertTrue(math.isfinite(learned["gap"]) and learned["prior"] > 0, job)
        settings.write_json(cfg.out/"select.json", {"chosen": "tp_a1", "alpha": 1.0, "kd": 0.0})
        for job in ("tp_joint", "tp_pair", "tp_main_r1", "tp_main"):
            dense.main(["--pair", "tiny", "--job", job])
        main = settings.read_json(cfg.out/"logs/tp_main.summary.json")
        self.assertEqual((main["set"], main["updates"]), ("r2", len(ranges[1])))
        self.assertTrue((cfg.out/"models/tp_main/model.safetensors").exists())
        scores = settings.read_json(cfg.out/"logs/path_scores.json")
        self.assertEqual(len(scores["raw"]), 4)

    def check_gradient(self, cfg):
        """A small step along the gradient lowers the loss by the predicted amount, so training moves towards q."""
        prompts, data, starts = dense.load_set(cfg, "r1", tokenizer(cfg.student_sft))
        reference, model = frozen(cfg.student_sft, CPU), frozen(cfg.student_sft, CPU).requires_grad_(True)
        for options in ({"alpha": 3.0, "kd": 0.0}, {"alpha": 1.0, "kd": 1.0}):
            options |= {"joint": False, "pair": False, "floor": 1e-4, "beta": .1}
            batch = dense.Batch(model, reference, data, starts, read.event_map(cfg), options, 64)
            items = [x for group in prompts[:4] for x in group]
            mean = lambda: batch(items)[0][0].mean()
            model.zero_grad(set_to_none=True)
            loss = mean()
            self.assertGreater(loss.item(), 0)
            loss.backward()
            params = [p for p in model.parameters() if p.grad is not None]
            squared = sum(p.grad.square().sum() for p in params).item()
            step = .002*loss.item()/squared   # small enough that curvature does not matter
            with torch.no_grad():
                for p in params:
                    p -= step*p.grad
                lowered = loss.item()-mean().item()
                for p in params:
                    p += step*p.grad
            self.assertAlmostEqual(lowered/(.002*loss.item()), 1.0, delta=.2)

    def check_reading(self, cfg, name):
        """Stored teacher probabilities equal those of a direct pass, and the taken and stop events are always stored."""
        rows_ = settings.read_jsonl(cfg.out/"paths"/f"{name}.jsonl")
        data, starts = read.readings(cfg, name, len(rows_))
        events = read.event_map(cfg)
        teacher = tokenizer(cfg.teacher)
        sft, dpo = frozen(cfg.teacher, CPU), frozen(cfg.teacher, CPU, cfg.out/"adapters/teacher_pos")
        for k in (0, len(rows_)-1):
            a, b = starts[k], starts[k+1]
            answer, t, j = events.read(rows_[k]["paths"][0])
            self.assertEqual(data["t"][a:b].tolist(), t)
            prompt = prompt_ids(teacher, rows_[k]["prompt"])
            ids = torch.tensor([prompt+answer])
            with torch.no_grad():
                p0, p1 = (event_probs(m(input_ids=ids).logits[0, [len(prompt)-1+x for x in j]], events.teacher_event,
                                      events.size) for m in (sft, dpo))
            stored = torch.from_numpy(data["ids"][a:b].astype(np.int64))
            for want, got in ((p0, data["p0"][a:b]), (p1, data["p1"][a:b])):
                np.testing.assert_allclose(want.gather(1, stored).numpy(), got.astype(np.float32), atol=2e-3)
            taken = events.student_event[torch.tensor(rows_[k]["paths"][0])[t]]
            self.assertTrue(bool((stored == taken[:, None]).any(1).all() and (stored == events.eos).any(1).all()))
            top = torch.maximum(p0, p1).topk(8, -1).indices
            self.assertTrue(all(set(x.tolist()) <= set(y.tolist()) for x, y in zip(top, stored)))


class TargetTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.size, self.eos = 12, 11
        self.event = torch.tensor([*range(11), 11, 11, 3])   # token 13 shares event 3, tokens 11 and 12 both stop
        self.stop = self.event == self.eos

    def stored(self, p0, p1):
        ids = torch.arange(self.size).expand(len(p0), -1)
        return ids, p0, p1

    def tilt(self, base, p0, p1, **options):
        ids, p0, p1 = self.stored(p0, p1)
        return dense.tilted(base, ids, p0, p1, self.event, self.stop, self.size, self.eos, **options)

    def random(self, n=50):
        base = torch.randn(n, 14).log_softmax(-1)
        p0, p1 = torch.randn(n, 12).mul(1.5).softmax(-1), torch.randn(n, 12).mul(1.5).softmax(-1)
        return base, p0, p1

    def test_joint_target_is_the_normalized_tilt(self):
        base, p0, p1 = self.random()
        for kd in (0.0, 0.7):
            got = self.tilt(base, p0, p1, alpha=2.0, kd=kd, floor=1e-4, joint=True)
            mass = torch.zeros(len(base), 12).index_add_(1, self.event, base.exp())
            tilt = 2*((p1+1e-4)/(p0+1e-4)).log()+kd*((p0+1e-4).log()-(mass+1e-4).log())
            torch.testing.assert_close(got, (base+tilt[:, self.event]).log_softmax(-1), atol=1e-4, rtol=1e-4)

    def test_split_target_keeps_the_teachers_stopping_decision(self):
        base, p0, p1 = self.random()
        got = self.tilt(base, p0, p1, alpha=2.0, kd=0.0, floor=1e-4, joint=False)
        torch.testing.assert_close(got.exp().sum(-1), torch.ones(len(base)), atol=1e-5, rtol=0)
        own, go = base.exp(), ~self.stop
        stop = own[:, self.stop].sum(-1)
        move = 2*(((p1[:, 11]+1e-4)/(p0[:, 11]+1e-4)).log()-((1-p1[:, 11]+1e-4)/(1-p0[:, 11]+1e-4)).log())
        want = torch.sigmoid(torch.logit(stop)+move)
        torch.testing.assert_close(got.exp()[:, self.stop].sum(-1), want, atol=1e-4, rtol=1e-3)
        joint = self.tilt(base, p0, p1, alpha=2.0, kd=0.0, floor=1e-4, joint=True)
        torch.testing.assert_close((got[:, go]-got[:, go].logsumexp(-1, keepdim=True)),
                                   (joint[:, go]-joint[:, go].logsumexp(-1, keepdim=True)), atol=1e-3, rtol=1e-3)

    def test_equal_stopping_is_preserved_where_joint_normalization_shrinks_it(self):
        """The counterexample of the method's review: both teachers stop with probability 0.1."""
        self.event, self.stop = torch.tensor([0, 1, 2]), torch.tensor([True, False, False])
        self.size, self.eos = 3, 0
        base = torch.tensor([[.1, .45, .45]]).log()
        p0, p1 = torch.tensor([[.1, .45, .45]]), torch.tensor([[.1, .81, .09]])
        split = self.tilt(base, p0, p1, alpha=3.0, kd=0.0, floor=1e-9, joint=False).exp()
        joint = self.tilt(base, p0, p1, alpha=3.0, kd=0.0, floor=1e-9, joint=True).exp()
        self.assertAlmostEqual(split[0, 0].item(), .1, places=4)
        self.assertAlmostEqual(joint[0, 0].item(), .1/(.1+.45*1.8**3+.45*.2**3), places=4)
        torch.testing.assert_close(split[0, 1:]/split[0, 1:].sum(), joint[0, 1:]/joint[0, 1:].sum())

    def test_unlisted_events_count_as_unchanged(self):
        base, p0, p1 = self.random(4)
        ids = torch.stack([torch.tensor([11, 0, 1]) for _ in range(4)])
        got = dense.tilted(base, ids, p0.gather(1, ids), p1.gather(1, ids), self.event, self.stop, self.size, self.eos,
                           alpha=1.0, kd=0.0, floor=1e-4, joint=True)
        d = ((p1+1e-4)/(p0+1e-4)).log()
        d[:, 2:11] = 0
        torch.testing.assert_close(got, (base+d[:, self.event]).log_softmax(-1), atol=1e-4, rtol=1e-4)

    def test_pair_loss_is_stationary_at_the_scaled_score(self):
        score_ = torch.tensor([1.0, -.5, .3, .8])
        logp = (2.0*score_).requires_grad_(True)
        zero = torch.zeros(4)
        terms = (zero, zero, zero, logp, zero, score_, zero)
        dense.pair_terms(terms, torch.arange(4), [None]*4, {"alpha": 2.0, "beta": .1}).sum().backward()
        self.assertLess(logp.grad.abs().max().item(), 1e-7)


class UpdaterTest(unittest.TestCase):
    def test_schedule(self):
        self.assertAlmostEqual(schedule(0, 100, .05), .2)
        self.assertAlmostEqual(schedule(4, 100, .05), 1.0)
        self.assertAlmostEqual(schedule(99, 100, .05), .5*(1+math.cos(math.pi*94/95)))

    def test_a_smaller_budget_gives_the_same_update(self):
        values = torch.nn.Linear(3, 1, bias=False)
        from types import SimpleNamespace
        options = SimpleNamespace(optimizer="adamw", lr=.1, weight_decay=0.0, tokens=4096, warmup=0.0, max_grad_norm=1.0)
        data = torch.randn(8, 3)
        results = []
        for fail in (False, True):
            model = torch.nn.Linear(3, 1, bias=False)
            model.load_state_dict(values.state_dict())
            updater = Updater(model, options, 10)
            calls = []

            def loss(group):
                calls.append(len(group))
                if fail and len(group) > 3:   # the full batch does not fit
                    raise torch.cuda.OutOfMemoryError("test")
                return model(data[group]).square().sum()/8, {}
            updater.update(lambda budget: torch.arange(8).split(8 if budget == 4096 else 3), loss)
            results.append(model.weight.detach().clone())
            if fail:
                self.assertEqual(updater.budget, 2048)
        torch.testing.assert_close(*results)


if __name__ == "__main__":
    unittest.main()
