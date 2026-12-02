"""Held-out language-model metrics, identical for every model.

Targets are split into groups of 256 consecutive tokens; every model sees only the tokens
inside its group (context resets at group start), so no model gets a longer context than
the others. Metrics: cross-entropy in bits/token, perplexity, top-1 accuracy (overall and
per voice).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

GROUP = 256


def groups(n):
    """(context_start, last_target_index) for each group of target positions 1..n-1."""
    g = 0
    while 1 + GROUP * g <= n - 1:
        yield GROUP * g, min(n - 1, GROUP * (g + 1))
        g += 1


@torch.no_grad()
def eval_nn(model, seqs):
    model.eval()
    nll = correct = count = 0.0
    v_ok, v_n = np.zeros(4), np.zeros(4)
    for toks, vids in seqs:
        for s, e in groups(len(toks)):
            x = torch.from_numpy(toks[s:e])[None]
            y = torch.from_numpy(toks[s + 1:e + 1])
            vt = torch.from_numpy(vids[s + 1:e + 1])[None]
            logits, _ = model(x, vt)
            logits = logits[0]
            nll += F.cross_entropy(logits, y, reduction="sum").item()
            hit = (logits.argmax(-1) == y).numpy()
            correct += hit.sum()
            count += len(y)
            for v in range(4):
                m = (vt[0].numpy() == v)
                v_ok[v] += hit[m].sum()
                v_n[v] += m.sum()
    return _summ(nll, correct, count, v_ok, v_n)


def eval_ngram(ng, seqs):
    nll = correct = count = 0.0
    v_ok, v_n = np.zeros(4), np.zeros(4)
    for toks, vids in seqs:
        for s, e in groups(len(toks)):
            for j in range(s + 1, e + 1):
                p = ng.dist(toks[s:j], int(vids[j]))
                nll -= math.log(max(p[toks[j]], 1e-12))
                hit = int(p.argmax() == toks[j])
                correct += hit
                count += 1
                if vids[j] < 4:
                    v_ok[vids[j]] += hit
                    v_n[vids[j]] += 1
    return _summ(nll, correct, count, v_ok, v_n)


def _summ(nll, correct, count, v_ok, v_n):
    nats = nll / count
    return {
        "bits_per_token": nats / math.log(2),
        "perplexity": math.exp(nats),
        "top1_acc": correct / count,
        "top1_acc_by_voice": {n: float(v_ok[i] / max(v_n[i], 1)) for i, n in enumerate("SATB")},
        "n_tokens": int(count),
    }
