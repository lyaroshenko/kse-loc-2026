import re
import numpy as np
import torch
import wandb
from datasets import Dataset
from transformers import TrainerCallback
from metric import prf

LABEL2ID = {"O": 0, "B-LOC": 1, "I-LOC": 2}


def _strip(text, start, end):
    """Shrink a char span so it has no leading/trailing whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def spans_to_bio(text, spans, tokenizer, max_len):
    """Tokenize text and align character spans to BIO token labels."""
    enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=max_len)
    spans = sorted((int(s), int(e)) for s, e in spans)
    seen = [False] * len(spans)
    labels = []
    for start, end in enc["offset_mapping"]:
        if start == end == 0:
            labels.append(-100)
            continue
        start, end = _strip(text, start, end)
        label = LABEL2ID["O"]
        if start < end:
            for i, (s, e) in enumerate(spans):
                if start < e and end > s:
                    label = LABEL2ID["I-LOC"] if seen[i] else LABEL2ID["B-LOC"]
                    seen[i] = True
                    break
        labels.append(label)
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
            "labels": labels, "offset_mapping": enc["offset_mapping"]}


def tokenize_batch(texts, spans_list, tokenizer, max_len):
    """Apply spans_to_bio to lists and return a Dataset without offset_mapping."""
    cols = {"input_ids": [], "attention_mask": [], "labels": []}
    for text, spans in zip(texts, spans_list):
        enc = spans_to_bio(text, spans, tokenizer, max_len)
        for k in cols:
            cols[k].append(enc[k])
    return Dataset.from_dict(cols)


_WORD_RE = re.compile(r"[\w’'ʼ]")


def _is_word_char(text, i):
    """True if text[i] is a letter/digit/apostrophe or an inner hyphen."""
    c = text[i]
    if _WORD_RE.match(c):
        return True
    return c == "-" and 0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()


def _expand(text, start, end):
    """Expand a span to word boundaries and strip surrounding punctuation."""
    while start > 0 and _is_word_char(text, start - 1):
        start -= 1
    while end < len(text) and _is_word_char(text, end):
        end += 1
    while start < end and not re.match(r"\w", text[start]):
        start += 1
    while end > start and not re.match(r"\w", text[end - 1]):
        end -= 1
    return start, end


def decode(text, offsets, probs, threshold=0.5, strategy="bio"):
    """Convert token probabilities into unique location strings."""
    entities, cur, prev_loc = [], None, False
    for (start, end), p in zip(offsets, probs):
        start, end = int(start), int(end)
        if start == end == 0:
            continue
        start, end = _strip(text, start, end)
        if start >= end:
            continue
        if p[1] + p[2] <= threshold:
            prev_loc = False
            continue
        if not prev_loc or (strategy == "bio" and p[1] > p[2]) or cur is None:
            cur = [start, end]
            entities.append(cur)
        else:
            cur[1] = end
        prev_loc = True
    result, seen = [], set()
    for start, end in entities:
        s, e = _expand(text, start, end)
        span = text[s:e]
        if span and span not in seen:
            seen.add(span)
            result.append(span)
    return result


@torch.no_grad()
def predict_probs(model, tokenizer, texts, max_len=512, stride=128, batch_size=16):
    """Sliding-window inference; returns per-text float16 probs (n_tokens, 3) and offsets."""
    model.eval()
    device = next(model.parameters()).device
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True,
                    return_special_tokens_mask=True)
    sample_map = enc["overflow_to_sample_mapping"]
    order = sorted(range(len(enc["input_ids"])), key=lambda i: len(enc["input_ids"][i]))
    acc = [{} for _ in texts]
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        batch = tokenizer.pad({"input_ids": [enc["input_ids"][i] for i in idx],
                               "attention_mask": [enc["attention_mask"][i] for i in idx]},
                              return_tensors="pt")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(input_ids=batch["input_ids"].to(device),
                           attention_mask=batch["attention_mask"].to(device)).logits
        probs = logits.float().softmax(-1).cpu().numpy()
        for j, i in enumerate(idx):
            store = acc[sample_map[i]]
            for t, ((s, e), special) in enumerate(zip(enc["offset_mapping"][i], enc["special_tokens_mask"][i])):
                if special:
                    continue
                if (s, e) in store:
                    store[(s, e)][0] += probs[j, t]
                    store[(s, e)][1] += 1
                else:
                    store[(s, e)] = [probs[j, t].copy(), 1]
    probs_list, offsets_list = [], []
    for store in acc:
        keys = sorted(store)
        probs_list.append(np.array([store[k][0] / store[k][1] for k in keys], dtype=np.float16).reshape(-1, 3))
        offsets_list.append([tuple(k) for k in keys])
    return probs_list, offsets_list


def _grad_norm(module):
    """L2 norm of all gradients in a module, or None if there are none."""
    norms = [p.grad.detach().float().norm(2) for p in module.parameters() if p.grad is not None]
    return torch.stack(norms).norm(2).item() if norms else None


class GradNormCallback(TrainerCallback):
    """Log gradient L2 norms of embeddings, each encoder layer and the classifier to W&B."""

    def __init__(self, every=50):
        self.every = every

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        if wandb.run is None or model is None or state.global_step % self.every:
            return
        model = getattr(model, "module", model)
        base = model.base_model
        parts = {"grad/embeddings": base.embeddings, "grad/classifier": model.classifier}
        for i, layer in enumerate(base.encoder.layer):
            parts[f"grad/layer_{i:02d}"] = layer
        logs = {k: n for k, m in parts.items() if (n := _grad_norm(m)) is not None}
        if logs:
            wandb.log({**logs, "train/global_step": state.global_step})


def token_probs_to_word_probs(text, offsets, probs):
    """Average token P(LOC) over each \\w+ word; words without tokens get 0."""
    tokens = []
    for (start, end), p in zip(offsets, probs):
        start, end = int(start), int(end)
        if start == end == 0:
            continue
        start, end = _strip(text, start, end)
        if start < end:
            tokens.append((start, end, float(p[1]) + float(p[2])))
    tokens.sort()
    words = [m.span() for m in re.finditer(r"\w+", text)]
    word_probs = np.zeros(len(words), dtype=np.float32)
    j = 0
    for w, (ws, we) in enumerate(words):
        while j < len(tokens) and tokens[j][1] <= ws:
            j += 1
        vals, k = [], j
        while k < len(tokens) and tokens[k][0] < we:
            vals.append(tokens[k][2])
            k += 1
        if vals:
            word_probs[w] = np.mean(vals)
    return words, word_probs


_JOIN_RE = re.compile(r"[ \u00a0\-’'ʼ]+")


def words_to_locations(text, words, word_probs, threshold=0.5):
    """Merge consecutive LOC words joined by spaces/hyphens/apostrophes into unique locations."""
    groups, cur = [], None
    for (ws, we), p in zip(words, word_probs):
        if p <= threshold:
            cur = None
            continue
        if cur is not None and _JOIN_RE.fullmatch(text[cur[1]:ws]):
            cur[1] = we
        else:
            cur = [ws, we]
            groups.append(cur)
    result, seen = [], set()
    for s, e in groups:
        span = text[s:e]
        if span not in seen:
            seen.add(span)
            result.append(span)
    return result


def _softmax(x):
    """Numerically stable softmax over the last axis."""
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def make_compute_metrics(texts, offsets, gold, threshold=0.5, strategy="bio"):
    """Build an HF Trainer compute_metrics that decodes locations and scores them with prf."""
    def compute_metrics(eval_pred):
        logits = eval_pred.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        preds = [decode(t, o, _softmax(logits[i, :len(o)].astype(np.float32)), threshold, strategy)
                 for i, (t, o) in enumerate(zip(texts, offsets))]
        p, r, f = prf(gold, preds)
        return {"precision": p, "recall": r, "f1": f}
    return compute_metrics
