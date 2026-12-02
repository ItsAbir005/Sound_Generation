"""Music-theory metrics for 4-voice grids (S, A, T, B) x time, 0 = rest.

Each metric is computed the same way for generated pieces and for real held-out Bach, so
real Bach is the reference point ("closer to real" is better, not "lower is better").
"""
import math

import numpy as np

C_MAJOR = {0, 2, 4, 5, 7, 9, 11}
A_MINOR = {9, 11, 0, 2, 4, 5, 6, 7, 8}  # natural + harmonic + melodic minor
COPY_K = 16  # a 16-step window = 8 beats = 2 bars of 4/4


def out_of_key_rate(grid, mode):
    scale = C_MAJOR if mode == "major" else A_MINOR
    sound = grid[grid > 0]
    return float(np.mean([p % 12 not in scale for p in sound])) if len(sound) else 0.0


def voice_crossing_rate(grid):
    """Share of steps (all voices sounding) where S>=A>=T>=B is violated."""
    m = (grid > 0).all(0)
    g = grid[:, m]
    if g.shape[1] == 0:
        return 0.0
    ok = (g[0] >= g[1]) & (g[1] >= g[2]) & (g[2] >= g[3])
    return float(1 - ok.mean())


def parallel_per_100_steps(grid):
    """Parallel perfect fifths / octaves per 100 steps: two voices move in the same direction
    and keep the same perfect interval (fifth or octave/unison) between consecutive steps."""
    T = grid.shape[1]
    hits = 0
    for i in range(4):
        for j in range(i + 1, 4):
            a, b = grid[i], grid[j]
            for t in range(1, T):
                if min(a[t], a[t - 1], b[t], b[t - 1]) == 0:
                    continue
                da, db = a[t] - a[t - 1], b[t] - b[t - 1]
                if da == 0 or db == 0 or np.sign(da) != np.sign(db):
                    continue
                ic0, ic1 = (a[t - 1] - b[t - 1]) % 12, (a[t] - b[t]) % 12
                if ic0 == ic1 and ic0 in (0, 7):
                    hits += 1
    return 100.0 * hits / max(T - 1, 1)


def big_leap_rate(grid):
    """Share of melodic moves (pitch changes inside a voice) larger than an octave."""
    moves = big = 0
    for v in range(4):
        x = grid[v]
        for t in range(1, len(x)):
            if x[t] > 0 and x[t - 1] > 0 and x[t] != x[t - 1]:
                moves += 1
                big += abs(int(x[t]) - int(x[t - 1])) > 12
    return big / moves if moves else 0.0


def pc_hist(grids):
    h = np.zeros(12)
    for g in grids:
        for p in g[g > 0]:
            h[p % 12] += 1
    return h / h.sum()


def js_divergence_bits(p, q):
    m = 0.5 * (p + q)
    kl = lambda a, b: sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def windows_set(train_grids, k=COPY_K):
    s = set()
    for g in train_grids:
        for t in range(0, g.shape[1] - k + 1):
            s.add(g[:, t:t + k].tobytes())
    return s


def has_copy(grid, wset, k=COPY_K):
    """True if any k-step window of the piece appears exactly in the training set."""
    for t in range(0, grid.shape[1] - k + 1):
        if np.ascontiguousarray(grid[:, t:t + k]).tobytes() in wset:
            return True
    return False


def summarize(grids, modes, train_hist, wset):
    n = len(grids)
    return {
        "n_pieces": n,
        "out_of_key_rate": float(np.mean([out_of_key_rate(g, m) for g, m in zip(grids, modes)])),
        "voice_crossing_rate": float(np.mean([voice_crossing_rate(g) for g in grids])),
        "parallel_5ths_8ves_per_100_steps": float(np.mean([parallel_per_100_steps(g) for g in grids])),
        "big_leap_rate": float(np.mean([big_leap_rate(g) for g in grids])),
        "pitch_class_js_bits": float(js_divergence_bits(pc_hist(grids), train_hist)),
        "copy_16step_rate": float(np.mean([has_copy(g, wset) for g in grids])),
    }
