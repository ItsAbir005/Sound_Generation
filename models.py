"""Three language models over the same token sequences.

All models predict the next token given the previous tokens AND the voice (S/A/T/B)
of the token being predicted, so none of them has to infer the voice from counting.
"""
import math
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn


# ----------------------------------------------------------------------------
# 1. n-gram baseline: interpolated Witten-Bell smoothing, context = last n-1 tokens
# ----------------------------------------------------------------------------
class NGram:
    def __init__(self, vocab_size, order):
        self.V, self.N = vocab_size, order
        self.counts = [defaultdict(Counter) for _ in range(order)]  # k = context length
        self._cache = {}

    def fit(self, seqs):
        """seqs: list of (tokens, voice_ids). Contexts never cross a piece boundary."""
        for toks, vids in seqs:
            for j in range(1, len(toks)):
                for k in range(self.N):
                    if j - k < 0:
                        break
                    key = (int(vids[j]), tuple(toks[j - k:j].tolist()) if k else ())
                    self.counts[k][key][int(toks[j])] += 1
        return self

    def dist(self, hist, voice):
        """Probability vector over the vocabulary. hist = previous tokens (list/array)."""
        p = np.full(self.V, 1.0 / self.V)
        hist = list(hist)
        for k in range(self.N):
            if k > len(hist):
                break
            key = (voice, tuple(hist[len(hist) - k:]) if k else ())
            c = self.counts[k].get(key)
            if c is None:
                break
            ck = self._cache.get((k, key))
            if ck is None:
                vec = np.zeros(self.V)
                for w, n in c.items():
                    vec[w] = n
                ck = (vec, vec.sum(), len(c))
                self._cache[(k, key)] = ck
            vec, total, types = ck
            p = (vec + types * p) / (total + types)
        return p


# ----------------------------------------------------------------------------
# 2. LSTM
# ----------------------------------------------------------------------------
class LSTMLM(nn.Module):
    def __init__(self, vocab_size, d=128, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.voice = nn.Embedding(6, d)
        self.lstm = nn.LSTM(d, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, vt, state=None):
        h, state = self.lstm(self.tok(x) + self.voice(vt), state)
        return self.out(self.drop(h)), state


# ----------------------------------------------------------------------------
# 3. Small causal Transformer
# ----------------------------------------------------------------------------
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d=128, heads=4, layers=3, ff=512, dropout=0.2, max_len=320):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.voice = nn.Embedding(6, d)
        self.pos = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, layers)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, vt, state=None):
        L = x.shape[1]
        pos = torch.arange(L, device=x.device)
        h = self.drop(self.tok(x) + self.voice(vt) + self.pos(pos))
        mask = torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
        h = self.blocks(h, mask=mask, is_causal=True)
        return self.out(self.norm(h)), None


def make_model(name, vocab_size):
    return {"lstm": LSTMLM, "transformer": TransformerLM}[name](vocab_size)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
