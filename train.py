"""Train an LSTM or Transformer LM (or fit the n-gram baselines) and save metrics.

usage: python train.py lstm --seed 0
       python train.py transformer --seed 0
       python train.py ngram
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import Vocab, load_chorales, split_pieces
from evaluate_lm import eval_ngram, eval_nn
from models import NGram, make_model, n_params

WINDOW, BATCH = 256, 16


def prepare(seed_split=42):
    pieces = load_chorales()
    tr, va, te = split_pieces(pieces, seed=seed_split)
    vocab = Vocab([pieces[i] for i in tr])
    enc = lambda ids: [vocab.encode(pieces[i]) for i in ids]
    return pieces, vocab, enc(tr), enc(va), enc(te), (tr, va, te)


def get_batch(train, rng):
    xs, ys, vs = [], [], []
    usable = [t for t in train if len(t[0]) >= WINDOW + 1]
    weights = [len(t[0]) - WINDOW for t in usable]
    for _ in range(BATCH):
        toks, vids = rng.choices(usable, weights=weights)[0]
        s = rng.randrange(0, len(toks) - WINDOW)
        xs.append(toks[s:s + WINDOW]); ys.append(toks[s + 1:s + WINDOW + 1]); vs.append(vids[s + 1:s + WINDOW + 1])
    f = lambda a: torch.from_numpy(np.stack(a))
    return f(xs), f(ys), f(vs)


def run_nn(name, seed, max_steps, out, lr=None):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    rng = random.Random(seed)
    pieces, vocab, train, val, test, _ = prepare()
    model = make_model(name, vocab.size)
    lr = lr or (2e-3 if name == "lstm" else 1e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warm = 100
    sched = lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / max_steps)))
    best, best_state, bad, hist, t0 = 1e9, None, 0, [], time.time()
    print(f"{name} seed={seed} params={n_params(model):,} train_pieces={len(train)}", flush=True)
    for step in range(1, max_steps + 1):
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr * sched(step)
        x, y, vt = get_batch(train, rng)
        logits, _ = model(x, vt)
        loss = F.cross_entropy(logits.reshape(-1, vocab.size), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 100 == 0:
            v = eval_nn(model, val)
            hist.append({"step": step, "train_loss": loss.item(), "val_bits": v["bits_per_token"], "val_acc": v["top1_acc"]})
            print(f"step {step:5d} train {loss.item():.3f} val_bits {v['bits_per_token']:.3f} "
                  f"val_acc {v['top1_acc']:.3f}  {time.time() - t0:.0f}s", flush=True)
            if v["bits_per_token"] < best - 1e-4:
                best, bad = v["bits_per_token"], 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 6:  # early stopping
                    break
    model.load_state_dict(best_state)
    res = {"model": name, "seed": seed, "params": n_params(model), "steps_run": step,
           "train_seconds": time.time() - t0, "val": eval_nn(model, val), "test": eval_nn(model, test),
           "history": hist}
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "vocab_size": vocab.size}, out / "best.pt")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"DONE {name} seed={seed}: val_bits {res['val']['bits_per_token']:.3f} "
          f"test_bits {res['test']['bits_per_token']:.3f} test_ppl {res['test']['perplexity']:.2f} "
          f"test_acc {res['test']['top1_acc']:.3f}", flush=True)


def run_ngram(out):
    pieces, vocab, train, val, test, _ = prepare()
    rows, best = [], None
    for order in [2, 3, 4, 6, 8, 12]:
        ng = NGram(vocab.size, order).fit(train)
        v = eval_ngram(ng, val)
        rows.append({"order": order, "val_bits": v["bits_per_token"], "val_acc": v["top1_acc"]})
        print(f"order {order:2d} val_bits {v['bits_per_token']:.3f} val_acc {v['top1_acc']:.3f}", flush=True)
        if best is None or v["bits_per_token"] < best[0]:
            best = (v["bits_per_token"], order)
    order = best[1]  # chosen on validation only
    ng = NGram(vocab.size, order).fit(train)
    res = {"model": "ngram", "order": order, "val_sweep": rows, "val": eval_ngram(ng, val), "test": eval_ngram(ng, test)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(f"DONE ngram order={order}: test_bits {res['test']['bits_per_token']:.3f} "
          f"test_ppl {res['test']['perplexity']:.2f} test_acc {res['test']['top1_acc']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["lstm", "transformer", "ngram"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = Path(__file__).parent / "runs"
    if a.model == "ngram":
        run_ngram(root / "ngram")
    else:
        run_nn(a.model, a.seed, a.max_steps, root / f"{a.model}{a.tag}_s{a.seed}", a.lr)
