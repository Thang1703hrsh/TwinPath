"""Tiny models with two different byte-level tokenizers, written to disk like Hugging Face checkpoints."""
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from twinpath.config import merge, namespace, read

# The pre-tokenization rule of Qwen2.5, which splits digits one by one, unlike the Llama-like student below.
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CORPUS = ["Hello world, this is a test.", "Numbers 12 and 345 stay  apart!", "It's fine; we'll see.\nNew line here",
          "Café crème brûlée, naïve résumé.", "中文 text mixed in, ok?", "Spaces   between   words.",
          "Emoji 😀 then text; end.", "a-b c_d (e) [f] {g} \"h\" 'i'", "The answer is 42, because 6 times 7 is 42.",
          "Yes. No. Maybe so, if you ask again tomorrow."]
TEMPLATE = ("{% for m in messages %}<u>{{ m['content'] }}{% endfor %}{% if add_generation_prompt %}<a>{% endif %}"
            "{# {{ date_string }} #}")


def byte_bpe(size, split=None):
    backend = Tokenizer(models.BPE())
    level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=split is None)
    backend.pre_tokenizer = (pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(split), "isolated"), level])
                             if split else level)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(CORPUS*4, trainers.BpeTrainer(vocab_size=size, special_tokens=["<eos>", "<stop>", "<u>", "<a>"],
                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>",
                                  additional_special_tokens=["<stop>", "<u>", "<a>"])
    tok.chat_template = TEMPLATE
    return tok


def tiny(vocab, hidden, seed, eos):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=2*hidden,
                                        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                                        max_position_embeddings=512, eos_token_id=eos, initializer_range=.2)).eval()


def checkpoints(root):
    """A student and a teacher checkpoint with different vocabularies, output layers wider than the tokenizers."""
    root = Path(root)
    student, teacher = byte_bpe(310), byte_bpe(360, QWEN_SPLIT)
    stop = student.convert_tokens_to_ids("<stop>")
    for name, tok, hidden, seed in (("student", student, 16, 1), ("teacher", teacher, 24, 2)):
        eos = tok.eos_token_id
        # The student ends answers with either token, as models with several stop tokens do.
        tiny(len(tok)+5, hidden, seed, [eos, stop] if name == "student" else eos).save_pretrained(root/name)
        tok.save_pretrained(root/name)
    return str(root/"student"), str(root/"teacher")


def config(root, **changes):
    """The default settings on the tiny models, with everything small."""
    student, teacher = checkpoints(root)
    small = {"teacher": teacher, "student_base": student, "student_sft": student, "paper": "14b8b", "title": "tiny",
             "data": {"max_prompt": 64, "max_answer": 40, "cal": 2, "dev": 2},
             "score": {"tokens": 400}, "control_lrs": [1e-3, 5e-4],
             "teacher_dpo": {"rank": 4, "lr": 5e-2, "batch": 2, "tokens": 400},
             "student_pref": {"lr": 1e-3, "batch": 2, "tokens": 400},
             "twinpath": {"lr": 2e-3, "tokens": 400, "chunk": 64, "batch": 1, "rounds": 2, "horizon": 24, "top_k": 32}}
    cfg = namespace(merge(merge(read("defaults"), small), changes))
    cfg.pair, cfg.out, cfg.raw = "tiny", Path(root)/"out", {}
    cfg.train_seed, cfg.run_name = cfg.seed, cfg.pair
    return cfg


def rows(count, seed=0):
    """Labelled pairs of plain text, with prompts that never repeat."""
    rng = random.Random(seed)
    out = []
    for i in range(count):
        a, b = rng.sample(CORPUS, 2)
        out.append({"id": str(i), "prompt": f"Question {i}: {rng.choice(CORPUS)}", "chosen": a, "rejected": b, "tie": False})
    return out


def write_data(cfg, **splits):
    for name, part in splits.items():
        path = cfg.out/"data"/f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r)+"\n" for r in part), encoding="utf-8")


def namespace_of(**values):
    return SimpleNamespace(**values)
