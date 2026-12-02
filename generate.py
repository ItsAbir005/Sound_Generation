"""Sample chorales from the trained models and write MIDI."""
import numpy as np
import torch

from data import BOS, MAJ, MIN, REST, N_SPECIAL

GEN_STEPS = 60  # 60 eighth-note steps = 30 beats; 242 tokens, inside the 256-token training window


def allowed_mask(vocab_size):
    m = torch.full((vocab_size,), float("-inf"))
    m[REST] = 0.0
    m[N_SPECIAL:] = 0.0
    return m


def _sample(logits, mask, temp, gen):
    logits = (logits + mask) / temp
    return torch.multinomial(torch.softmax(logits, -1), 1, generator=gen)[:, 0]


@torch.no_grad()
def generate_nn(model, name, vocab, n, temp, seed, steps=GEN_STEPS):
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    mask = allowed_mask(vocab.size)
    modes = torch.randint(0, 2, (n,), generator=gen)  # 0 major / 1 minor, equal mix
    toks = torch.stack([torch.full((n,), BOS), torch.where(modes == 0, MAJ, MIN)], 1)
    vt = torch.tensor([5, 0]).repeat(n, 1)  # voice of the token each position predicts
    state = None
    for t in range(steps * 4):
        if name == "lstm":
            x_in, vt_in = (toks, vt) if state is None else (toks[:, -1:], vt[:, -1:])
            logits, state = model(x_in, vt_in, state)
        else:
            logits, _ = model(toks, vt)
        nxt = _sample(logits[:, -1], mask, temp, gen)
        toks = torch.cat([toks, nxt[:, None]], 1)
        vt = torch.cat([vt, torch.full((n, 1), (t + 1) % 4)], 1)
    grids = [vocab.decode(toks[i, 2:].numpy()) for i in range(n)]
    return grids, ["major" if m == 0 else "minor" for m in modes.tolist()]


def generate_ngram(ng, vocab, n, temp, seed, steps=GEN_STEPS):
    rng = np.random.default_rng(seed)
    allowed = np.zeros(vocab.size, bool)
    allowed[REST] = True
    allowed[N_SPECIAL:] = True
    grids, modes = [], []
    for _ in range(n):
        mode = rng.integers(0, 2)
        toks = [BOS, MAJ if mode == 0 else MIN]
        for t in range(steps * 4):
            p = ng.dist(toks, t % 4) * allowed
            p = p ** (1.0 / temp)
            toks.append(int(rng.choice(vocab.size, p=p / p.sum())))
        grids.append(vocab.decode(toks[2:]))
        modes.append("major" if mode == 0 else "minor")
    return grids, modes


def write_midi(grid, path, step=0.5):
    """Merge repeated pitches into longer notes (articulation is not modelled)."""
    from music21 import instrument, note, stream
    score = stream.Score()
    for v in range(4):
        part = stream.Part()
        part.insert(0, instrument.Piano())
        t, x = 0, grid[v]
        while t < len(x):
            u = t
            while u < len(x) and x[u] == x[t]:
                u += 1
            dur = (u - t) * step
            part.insert(t * step, note.Rest(quarterLength=dur) if x[t] == 0 else
                        note.Note(int(x[t]), quarterLength=dur))
            t = u
        score.insert(0, part)
    score.write("midi", fp=str(path))
