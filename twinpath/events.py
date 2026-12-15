"""A common next-token event space for two byte-level BPE tokenizers.

The teacher reads an answer in its own tokens. Wherever a student token and a teacher token start at the same byte of
the answer, both models have seen the same text and predict what comes next. Their vocabularies differ, so the two
distributions are compared on events that both can express.

Every token has a root, a token string that exists in both vocabularies. A shared string is its own root. The root of
a string that only one tokenizer has is found by splitting it with the other tokenizer and taking the first piece,
repeatedly if needed. Each step yields a strictly shorter prefix and all single bytes are shared, so this ends. Tokens
with one root form a group of next-token IDs, the groups partition each vocabulary, and the tokens that end an answer
form one more event. No string match between whole tokens is required.
"""
import json

import numpy as np
import torch


def byte_alphabet():
    """The printable stand-ins that byte-level BPE vocabularies use for the 256 byte values."""
    kept = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {byte: chr(byte) for byte in kept}
    for byte in range(256):
        if byte not in table:
            table[byte] = chr(256+len(table)-len(kept))
    return table


BYTE_OF = {char: byte for byte, char in byte_alphabet().items()}


def byte_tokens(tokenizer):
    """The ordinary vocabulary as {id: string over the byte alphabet}, without special and added tokens."""
    backend = tokenizer.backend_tokenizer
    spec = json.loads(backend.to_str())
    if spec["model"]["type"] != "BPE" or (spec.get("decoder") or {}).get("type") != "ByteLevel":
        raise ValueError("Shared events need byte-level BPE tokenizers on both sides")
    added = set(backend.get_added_tokens_decoder())
    tokens = {i: s for s, i in backend.get_vocab(with_added_tokens=False).items() if i not in added}
    if any(char not in BYTE_OF for s in tokens.values() for char in s):
        raise ValueError("A vocabulary entry lies outside the byte alphabet")
    return tokens


class EventMap:
    """Maps both vocabularies to shared events and finds the positions where both tokenizations can be compared."""

    def __init__(self, student, teacher, *, student_size, teacher_size, student_stops, teacher_stops):
        self.student_tokens, self.teacher_tokens = byte_tokens(student), byte_tokens(teacher)
        shared = sorted(set(self.student_tokens.values()) & set(self.teacher_tokens.values()))
        if len(set(shared) & set(BYTE_OF)) != 256:
            raise ValueError("Both vocabularies must contain every single byte")
        index = {s: k for k, s in enumerate(shared)}
        self.strings = shared
        self.size = len(shared)+1
        self.eos = len(shared)
        models = (student.backend_tokenizer.model, teacher.backend_tokenizer.model)

        def root(string, side):
            while string not in index:
                side = 1-side
                string = models[side].tokenize(string)[0].value
            return index[string]

        def table(tokens, side, size, stops):
            out = torch.full((size,), -1, dtype=torch.long)
            for i, s in tokens.items():
                out[i] = root(s, side)
            for i in stops:
                if not 0 <= i < size or i in tokens:
                    raise ValueError("An end token must lie in the output layer and outside the ordinary vocabulary")
                out[i] = self.eos
            return out

        # Model output layers can be wider than the tokenizer. The extra rows belong to no event.
        self.student_eos, self.teacher_eos = student.eos_token_id, teacher.eos_token_id
        self.student_stops = frozenset(student_stops)
        if self.student_eos not in self.student_stops or self.teacher_eos not in teacher_stops:
            raise ValueError("The end tokens must include the tokenizers' EOS")
        self.student_event = table(self.student_tokens, 0, student_size, student_stops)
        self.teacher_event = table(self.teacher_tokens, 1, teacher_size, teacher_stops)
        self.teacher = teacher

    @staticmethod
    def raw(tokens, ids):
        return b"".join(bytes(BYTE_OF[char] for char in tokens[i]) for i in ids)

    def byte_lengths(self, side):
        """Bytes per token ID of one tokenizer. Control tokens have none."""
        tokens, table = ((self.student_tokens, self.student_event) if side == "student"
                         else (self.teacher_tokens, self.teacher_event))
        out = np.zeros(len(table), dtype=np.int64)
        for i, s in tokens.items():
            out[i] = len(s)
        return out

    def read(self, path):
        """Decode one student path and tokenize its text for the teacher.

        Returns the teacher's answer IDs and the index pairs (t, j) at which student token t and teacher token j
        start at the same byte. An end token of the student becomes the teacher's EOS. A path that stopped at the
        horizon gets none, since its text is not a finished answer. Text after an incomplete UTF-8 character, and text
        that the teacher's normalizer changes, has no pairs. Returns None if nothing can be compared.
        """
        ended = bool(path) and path[-1] in self.student_stops
        body = path[:-1] if ended else path
        if any(i not in self.student_tokens for i in body):
            return None   # a control token inside the answer
        data = self.raw(self.student_tokens, body)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            text, ended = data[:error.start].decode("utf-8"), False
        answer = self.teacher.encode(text, add_special_tokens=False)
        if any(i not in self.teacher_tokens for i in answer):
            return None   # the text spells a control token of the teacher
        seen = self.raw(self.teacher_tokens, answer)
        limit = len(seen)
        if seen != data:
            a, b = np.frombuffer(seen, np.uint8), np.frombuffer(data, np.uint8)
            size = min(len(a), len(b))
            differ = np.flatnonzero(a[:size] != b[:size])
            limit = int(differ[0]) if len(differ) else size
            ended = ended and len(a) == len(b) == limit
        starts = np.cumsum([0]+[len(self.student_tokens[i]) for i in body])
        native = np.cumsum([0]+[len(self.teacher_tokens[i]) for i in answer])
        if ended:
            answer = answer+[self.teacher_eos]
        else:   # the last start is the end of the text, where no next token was observed
            starts, native = starts[:-1], native[:-1]
        common, t, j = np.intersect1d(starts, native, assume_unique=True, return_indices=True)
        keep = common <= limit
        if not answer or not keep.any():
            return None
        return answer, t[keep].tolist(), j[keep].tolist()


def event_probs(logits, event, size):
    """Probability of every event from next-token logits. Output rows without an event are left out."""
    used = event >= 0
    probs = logits.float().masked_fill(~used, -torch.inf).softmax(-1)
    # The unused rows hold zero probability, so the event they are added to does not matter.
    return probs.new_zeros(len(logits), size).index_add_(1, event.clamp_min(0), probs)
