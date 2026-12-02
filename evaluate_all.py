"""Aggregate LM metrics, generate chorales from every model/seed, score them, save tables + figures + MIDI.

Run after train.py has produced runs/*/results.json and runs/*_s*/best.pt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from generate import GEN_STEPS, generate_ngram, generate_nn, write_midi
from models import NGram, make_model
from music_metrics import pc_hist, summarize, windows_set
from train import prepare

ROOT = Path(__file__).parent
RUNS, OUT = ROOT / "runs", ROOT / "results"
SEEDS = [0, 1, 2]
N_SAMPLES = 100  # chorales sampled per model per seed
TEMP = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0  # sampling temperature
TAG = "" if TEMP == 1.0 else f"_T{TEMP}"
METRICS = ["out_of_key_rate", "voice_crossing_rate", "parallel_5ths_8ves_per_100_steps",
           "big_leap_rate", "pitch_class_js_bits", "copy_16step_rate"]


def mean_std(rows, key):
    v = np.array([r[key] for r in rows], float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "samples").mkdir(exist_ok=True)
    pieces, vocab, train, val, test, (tr, va, te) = prepare()
    grids = lambda ids: [np.array(pieces[i]["grid"]) for i in ids]
    train_grids = grids(tr)
    wset, train_hist = windows_set(train_grids), pc_hist(train_grids)

    # ---- language-model metrics (held-out test pieces) ----
    lm = {}
    ng_res = json.loads((RUNS / "ngram" / "results.json").read_text())
    lm["ngram"] = {"order": ng_res["order"], "test": ng_res["test"], "val": ng_res["val"], "val_sweep": ng_res["val_sweep"]}
    for name in ["lstm", "transformer"]:
        runs = [json.loads((RUNS / f"{name}_s{s}" / "results.json").read_text()) for s in SEEDS]
        lm[name] = {
            "params": runs[0]["params"],
            "steps_run": [r["steps_run"] for r in runs],
            "train_seconds": [round(r["train_seconds"]) for r in runs],
            "test_bits": mean_std([r["test"] for r in runs], "bits_per_token"),
            "test_ppl": mean_std([r["test"] for r in runs], "perplexity"),
            "test_acc": mean_std([r["test"] for r in runs], "top1_acc"),
            "val_bits": mean_std([r["val"] for r in runs], "bits_per_token"),
            "test_acc_by_voice": {v: float(np.mean([r["test"]["top1_acc_by_voice"][v] for r in runs])) for v in "SATB"},
            "history": [r["history"] for r in runs],
        }

    # ---- real held-out reference: non-overlapping 60-step windows of test chorales ----
    real, real_modes = [], []
    for i in te:
        g = np.array(pieces[i]["grid"])
        for s in range(0, g.shape[1] - GEN_STEPS + 1, GEN_STEPS):
            real.append(g[:, s:s + GEN_STEPS])
            real_modes.append(pieces[i]["mode"])
    gen = {"real_test": summarize(real, real_modes, train_hist, wset)}
    for i in range(3):
        write_midi(real[i * 7], OUT / "samples" / f"real_test_{i}.mid") if not TAG else None

    # ---- generated pieces ----
    per_model = {"random_voice_marginals": [], "ngram": [], "lstm": [], "transformer": []}
    uni = NGram(vocab.size, 1).fit(train)  # per-voice marginal only: a "no musical structure" control
    ng = NGram(vocab.size, ng_res["order"]).fit(train)
    for s in SEEDS:
        for name, make in [("random_voice_marginals", lambda: generate_ngram(uni, vocab, N_SAMPLES, TEMP, 100 + s)),
                           ("ngram", lambda: generate_ngram(ng, vocab, N_SAMPLES, TEMP, 200 + s))]:
            g, m = make()
            per_model[name].append(summarize(g, m, train_hist, wset))
            if s == 0 and not TAG:
                for i in range(3):
                    write_midi(g[i], OUT / "samples" / f"{name}_{i}.mid")
        for name in ["lstm", "transformer"]:
            model = make_model(name, vocab.size)
            model.load_state_dict(torch.load(RUNS / f"{name}_s{s}" / "best.pt")["state"])
            g, m = generate_nn(model, name, vocab, N_SAMPLES, TEMP, 300 + s)
            per_model[name].append(summarize(g, m, train_hist, wset))
            if s == 0 and not TAG:
                for i in range(3):
                    write_midi(g[i], OUT / "samples" / f"{name}_{i}.mid")
        print("generated seed", s, flush=True)
    for name, rows in per_model.items():
        gen[name] = {k: mean_std(rows, k) for k in METRICS}
        gen[name]["n_pieces_per_seed"] = N_SAMPLES
    json.dump({"lm": lm, "generation": gen, "settings": {"temp": TEMP, "gen_steps": GEN_STEPS, "samples_per_seed": N_SAMPLES, "seeds": SEEDS}},
              open(OUT / f"all_results{TAG}.json", "w"), indent=1)
    print(f"saved results/all_results{TAG}.json")


if __name__ == "__main__":
    main()
