import re, string
from typing import List

def hard_processing(text):
    text = re.sub(r"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r'\d', '', text)
    text = re.sub(r'\b\w\b\s?', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def prf(y_true: List[List[str]], y_pred: List[List[str]]):
    tp = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        t = {hard_processing(s) for s in t}
        p = {hard_processing(s) for s in p}
        tp += len(t & p); fp += len(p - t); fn += len(t - p)
    n_true = tp + fn
    prec = tp / (tp + fp) if tp + fp else float(n_true == 0)
    rec = tp / n_true if n_true else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, round(f1, 8)
