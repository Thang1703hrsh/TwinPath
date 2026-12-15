"""The aligned spans of CTPD (Definition 1 of the paper).

A span is a run of student tokens and a run of teacher tokens that cover exactly the same bytes of the answer. This
module takes the finest such partition: it cuts the answer at every byte where both tokenizations start a token. The
two end-of-answer tokens form the last span. Sums of token log probabilities over a span are then directly
comparable between the two models.
"""
import numpy as np


def align(student, teacher, student_bytes, teacher_bytes, limit):
    """Spans of one answer.

    student and teacher are complete token ID lists of the same text, each ending in its end token. *_bytes give the
    byte length of each ID. limit caps the kept tokens on each side: only spans that end within both caps are kept, so
    the kept tokens are a prefix of both lists, and the end tokens survive only if the whole answer fits.
    Returns the span index of every kept student token, of every kept teacher token, and the number of spans.
    """
    s, t = student[:-1], teacher[:-1]
    a = np.concatenate(([0], np.cumsum(student_bytes[np.asarray(s, dtype=np.int64)]))) if s else np.zeros(1, np.int64)
    b = np.concatenate(([0], np.cumsum(teacher_bytes[np.asarray(t, dtype=np.int64)]))) if t else np.zeros(1, np.int64)
    if a[-1] != b[-1]:
        raise ValueError("The two tokenizations cover different bytes")
    _, i, j = np.intersect1d(a, b, assume_unique=True, return_indices=True)
    # Starts of every span on both sides, then the end: the end token of each side, and one past it.
    i, j = np.append(i, len(s)+1), np.append(j, len(t)+1)
    kept = int(np.count_nonzero((i[1:] <= limit) & (j[1:] <= limit)))
    counts_s, counts_t = np.diff(i)[:kept], np.diff(j)[:kept]
    index = np.arange(kept)
    return np.repeat(index, counts_s), np.repeat(index, counts_t), kept


def totals(values, span, count):
    """Sum of per-token values in every span."""
    return np.bincount(span, weights=np.asarray(values, dtype=np.float64)[:len(span)], minlength=count)


def preference_weights(student, teacher, student_bytes, teacher_bytes, before, after, *,
                       prefix, limit, sign, strength, scale):
    """Redistribute credit within one answer, using the teacher's mean log shift on each aligned span.

    Keep unit weights on a shared prefix, EOS and unaligned tails. Only whole spans beyond the common
    student prefix participate. Center after broadcasting to the student, so the total token weight
    stays equal to the answer length regardless of how either tokenizer segments the text.
    """
    if not (0 <= strength < 0.5 and 0 < scale < np.inf and sign in (-1, 1)):
        raise ValueError("Invalid span strength, scale or preference direction")
    weights = np.ones(min(limit, len(student)), dtype=np.float32)
    if len(before) != min(limit, len(teacher)) or len(after) != len(before):
        raise ValueError("Teacher scores do not match the capped answer")
    if not strength or prefix >= len(weights):
        return weights
    s, t, count = align(student, teacher, student_bytes, teacher_bytes, limit)
    if not count:
        return weights
    # Skip an entire span if the divergence is inside it. The last ID of a complete answer is EOS.
    start = 0 if prefix == 0 else np.searchsorted(s, s[min(prefix, len(s))-1], side="right")
    end = min(len(s), len(student)-1)
    if end-start < 2:
        return weights
    shift = (totals(after, t, count)-totals(before, t, count))/np.bincount(t, minlength=count)
    evidence = sign*np.tanh(shift[s[start:end]]/scale)
    weights[start:end] += strength*(evidence-evidence.mean())
    return weights
