"""Data pipeline: Bach chorales (music21 corpus) -> token sequences.

Representation
  - Each chorale has 4 voices (S, A, T, B), sampled on an eighth-note grid.
  - Each chorale is transposed to C major / A minor (shift of at most 6 semitones).
  - Sequence = [BOS, MODE] + for every grid step: S A T B pitch tokens + [EOS]
  - A pitch token is the MIDI pitch sounding in that voice at that step (REST if silent).
    Repeated notes and held notes look the same (articulation is not modelled).
"""
import json
import random
from pathlib import Path

import numpy as np

STEP = 0.5  # quarter lengths per grid step (an eighth note)
CACHE = Path(__file__).parent / "data" / "chorales.json"

BOS, EOS, MAJ, MIN, REST, UNK = 0, 1, 2, 3, 4, 5
N_SPECIAL = 6
VOICE_NAMES = ["S", "A", "T", "B"]


def _part_grid(part, n_steps):
    grid = np.zeros(n_steps, dtype=np.int16)  # 0 = rest
    for el in part.flatten().notesAndRests:
        if el.isRest or el.quarterLength == 0:
            continue
        start = int(round(el.offset / STEP))
        end = max(int(round((el.offset + el.quarterLength) / STEP)), start + 1)
        pitch = el.pitches[-1].midi if el.isChord else el.pitch.midi  # chord: top note
        grid[start:min(end, n_steps)] = pitch
    return grid


def build_cache():
    from music21 import corpus

    pieces, skipped = [], 0
    for idx, score in enumerate(corpus.chorales.Iterator(returnType="stream")):
        try:
            if len(score.parts) != 4:
                skipped += 1
                continue
            n_steps = int(round(score.highestTime / STEP))
            key = score.analyze("key")
            target = 0 if key.mode == "major" else 9  # C major or A minor
            shift = (target - key.tonic.pitchClass) % 12
            if shift > 6:
                shift -= 12
            grid = np.stack([_part_grid(p, n_steps) for p in score.parts])  # (4, T)
            grid = np.where(grid > 0, grid + shift, 0)
            title = (score.metadata.title if score.metadata else None) or f"chorale_{idx}"
            pieces.append({
                "id": idx, "title": str(title), "mode": key.mode,
                "shift": int(shift), "grid": grid.astype(int).tolist(),
            })
        except Exception as exc:  # a few corpus files fail to parse
            skipped += 1
            print(f"skip {idx}: {exc}")
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(pieces))
    print(f"cached {len(pieces)} chorales, skipped {skipped}")
    return pieces


def load_chorales():
    if not CACHE.exists():
        return build_cache()
    return json.loads(CACHE.read_text())


def split_pieces(pieces, seed=42, frac=(0.8, 0.1, 0.1)):
    """Piece-level split: no chorale appears in more than one split."""
    ids = list(range(len(pieces)))
    random.Random(seed).shuffle(ids)
    n_train = int(frac[0] * len(ids))
    n_val = int(frac[1] * len(ids))
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


class Vocab:
    def __init__(self, train_pieces):
        pitches = sorted({int(p) for pc in train_pieces for v in pc["grid"] for p in v if p > 0})
        self.pitches = pitches
        self.tok_of = {p: i + N_SPECIAL for i, p in enumerate(pitches)}
        self.size = N_SPECIAL + len(pitches)
        self.pitch_of = {t: p for p, t in self.tok_of.items()}

    def encode(self, piece):
        """Returns (tokens, target_voice_ids). Voice id: 0-3 = S/A/T/B, 4 = BOS slot, 5 = MODE slot."""
        grid = np.array(piece["grid"])  # (4, T)
        steps = grid.T.reshape(-1)  # step-major, voice-minor
        toks = [BOS, MAJ if piece["mode"] == "major" else MIN]
        for p in steps:
            if p == 0:
                toks.append(REST)
            else:
                toks.append(self.tok_of.get(int(p), UNK))
        toks.append(EOS)
        return np.array(toks, dtype=np.int64), voice_ids(len(toks))

    def decode(self, tokens):
        """tokens: pitch tokens only (len multiple of 4) -> (4, T) MIDI grid (0 = rest)."""
        t = np.array(tokens).reshape(-1, 4)
        out = np.zeros_like(t)
        for tok, p in self.pitch_of.items():
            out[t == tok] = p
        return out.T


def voice_ids(n):
    """Voice id of the token at each position (what voice a token belongs to)."""
    v = np.empty(n, dtype=np.int64)
    v[0], v[1] = 4, 5
    v[2:] = (np.arange(n - 2)) % 4
    return v


if __name__ == "__main__":
    ps = load_chorales()
    tr, va, te = split_pieces(ps)
    vocab = Vocab([ps[i] for i in tr])
    lens = [len(vocab.encode(p)[0]) for p in ps]
    print("pieces", len(ps), "train/val/test", len(tr), len(va), len(te))
    print("vocab", vocab.size, "pitch range", vocab.pitches[0], vocab.pitches[-1])
    print("tokens total", sum(lens), "median len", int(np.median(lens)), "min", min(lens), "max", max(lens))
