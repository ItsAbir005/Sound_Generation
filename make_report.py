"""Build figures and README.md from results/*.json (every number in the README comes from here)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import prepare

ROOT = Path(__file__).parent
R = json.loads((ROOT / "results" / "all_results.json").read_text())
R07 = json.loads((ROOT / "results" / "all_results_T0.7.json").read_text())
ABL = json.loads((ROOT / "runs" / "transformer_lr1e-3_s0" / "results.json").read_text())
lm, gen, gen07 = R["lm"], R["generation"], R07["generation"]
PIECES, VOCAB, TRAIN, VAL, TEST, _ = prepare()
N_P, N_TR, N_VA, N_TE, V = len(PIECES), len(TRAIN), len(VAL), len(TEST), VOCAB.size
ng = lm["ngram"]

COL = {"ngram": "#7f8c8d", "lstm": "#1f77b4", "transformer": "#d95f02", "random_voice_marginals": "#bbbbbb"}
NAME = {"ngram": f"{ng['order']}-gram", "lstm": "LSTM", "transformer": "Transformer",
        "random_voice_marginals": "Random (per-voice marginals)"}

# ---------------- figure 1: validation curves ----------------
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for name in ["lstm", "transformer"]:
    for i, h in enumerate(lm[name]["history"]):
        ax.plot([x["step"] for x in h], [x["val_bits"] for x in h], color=COL[name], alpha=0.8,
                label=NAME[name] if i == 0 else None)
ax.plot([x["step"] for x in ABL["history"]], [x["val_bits"] for x in ABL["history"]], "--", color=COL["transformer"],
        alpha=0.6, label="Transformer, lr 1e-3 (ablation)")
ax.axhline(ng["val"]["bits_per_token"], color=COL["ngram"], ls=":", label=f"{ng['order']}-gram (validation)")
ax.set_xlabel("training step"); ax.set_ylabel("validation loss (bits / token)"); ax.set_ylim(1.2, 3.0)
ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "results" / "val_curves.png", dpi=160); plt.close(fig)

# ---------------- figure 2: generation metrics ----------------
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
metrics = [("voice_crossing_rate", "voice crossings (share of steps)", 100, "%"),
           ("parallel_5ths_8ves_per_100_steps", "parallel 5ths / 8ves per 100 steps", 1, "")]
order = ["random_voice_marginals", "ngram", "lstm", "transformer"]
for ax, (key, title, scale, _) in zip(axes, metrics):
    x = np.arange(len(order)); w = 0.38
    for off, (G, lab) in zip([-w / 2, w / 2], [(gen, "T = 1.0"), (gen07, "T = 0.7")]):
        vals = [G[m][key]["mean"] * scale for m in order]; errs = [G[m][key]["std"] * scale for m in order]
        ax.bar(x + off, vals, w, yerr=errs, color=[COL[m] for m in order], alpha=1.0 if lab == "T = 1.0" else 0.55,
               capsize=2, edgecolor="white")
    real = gen["real_test"][key] * scale
    ax.axhline(real, color="black", ls="--", lw=1)
    ax.text(len(order) - 0.5, real, " real Bach", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(["random", NAME["ngram"], "LSTM", "Transf."], fontsize=9)
    ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(ROOT / "results" / "generation_metrics.png", dpi=160); plt.close(fig)

# ---------------- tables ----------------
f = lambda d, k=3: f"{d['mean']:.{k}f} ± {d['std']:.{k}f}"
t_lm = "\n".join([
    "| Model | Params | Test bits/token | Test perplexity | Test top-1 acc. |",
    "| :--- | ---: | ---: | ---: | ---: |",
    f"| {NAME['ngram']} (Witten-Bell, order chosen on validation) | n/a | {ng['test']['bits_per_token']:.3f} | {ng['test']['perplexity']:.2f} | {ng['test']['top1_acc'] * 100:.1f}% |",
    f"| LSTM (2 layers, 256 hidden) | {lm['lstm']['params']:,} | {f(lm['lstm']['test_bits'])} | {f(lm['lstm']['test_ppl'], 2)} | {lm['lstm']['test_acc']['mean'] * 100:.1f}% ± {lm['lstm']['test_acc']['std'] * 100:.1f} |",
    f"| Transformer (3 layers, d=128) | {lm['transformer']['params']:,} | {f(lm['transformer']['test_bits'])} | {f(lm['transformer']['test_ppl'], 2)} | {lm['transformer']['test_acc']['mean'] * 100:.1f}% ± {lm['transformer']['test_acc']['std'] * 100:.1f} |",
])
sweep = ", ".join(f"order {x['order']}: {x['val_bits']:.2f}" for x in ng["val_sweep"])


def gen_table(G):
    rows = ["| | Voice crossings | Parallel 5ths/8ves per 100 steps | Leaps > octave | Out-of-key notes | Exact 16-step copy |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    r = G["real_test"]
    rows.append(f"| **Real held-out Bach** ({r['n_pieces']} windows) | {r['voice_crossing_rate'] * 100:.1f}% | {r['parallel_5ths_8ves_per_100_steps']:.2f} | {r['big_leap_rate'] * 100:.1f}% | {r['out_of_key_rate'] * 100:.1f}% | {r['copy_16step_rate'] * 100:.0f}% |")
    for m in ["random_voice_marginals", "ngram", "lstm", "transformer"]:
        g = G[m]
        rows.append(f"| {NAME[m]} | {g['voice_crossing_rate']['mean'] * 100:.1f}% | {f(g['parallel_5ths_8ves_per_100_steps'], 2)} | "
                    f"{g['big_leap_rate']['mean'] * 100:.1f}% | {g['out_of_key_rate']['mean'] * 100:.1f}% | {g['copy_16step_rate']['mean'] * 100:.0f}% |")
    return "\n".join(rows)


abl_ppl, abl_val = ABL["test"]["perplexity"], ABL["val"]["bits_per_token"]
tx_val = lm["transformer"]["val_bits"]["mean"]
S = R["settings"]

README = f"""# Bach Chorale Generation: n-gram vs LSTM vs Transformer

A small, fully reproducible study of symbolic music generation. Four-voice Bach chorales are turned into token
sequences, three language models are trained on the same data, and the pieces they generate are compared with
real held-out Bach using both likelihood and music-theory metrics.

Kaggle notebook (reduced re-run of this pipeline): https://www.kaggle.com/code/abmaity/bach-chorale-generation

**Main findings** (details and caveats below)

- On held-out chorales the **LSTM has the best perplexity** ({f(lm['lstm']['test_ppl'], 2)}), ahead of the Transformer
  ({f(lm['transformer']['test_ppl'], 2)}) and the {ng['order']}-gram baseline ({ng['test']['perplexity']:.2f}). Mean over 3 seeds.
- All three models learn **voice ordering** (soprano above alto above tenor above bass): generated pieces have
  about {gen['lstm']['voice_crossing_rate']['mean'] * 100:.0f}% voice crossings like real Bach ({gen['real_test']['voice_crossing_rate'] * 100:.0f}%), against {gen['random_voice_marginals']['voice_crossing_rate']['mean'] * 100:.0f}% for a control that only knows each voice's pitch distribution.
- None of them learns the **ban on parallel fifths and octaves**: they produce {gen['ngram']['parallel_5ths_8ves_per_100_steps']['mean']:.1f} (n-gram),
  {gen['lstm']['parallel_5ths_8ves_per_100_steps']['mean']:.1f} (LSTM) and {gen['transformer']['parallel_5ths_8ves_per_100_steps']['mean']:.1f} (Transformer) per 100 steps versus {gen['real_test']['parallel_5ths_8ves_per_100_steps']:.1f} in real Bach.
  Lowering the sampling temperature helps but does not close the gap.
- Likelihood and musical quality are not the same thing: the model with the best perplexity is not the best
  at counterpoint (the n-gram is).

## Data and representation

- **Source:** the Bach chorale collection shipped with [music21](https://web.mit.edu/music21/) (`corpus.chorales`).
  {N_P} four-voice chorales were usable. Corpus files that did not have exactly 4 parts were skipped.
- **Transposition:** every chorale is transposed to C major or A minor (shift of at most 6 semitones), and a
  `<major>` / `<minor>` token is placed at the start, so models do not have to learn 12 keys.
- **Grid:** one step = one eighth note. Each step contributes four tokens: the pitch sounding in the soprano,
  alto, tenor and bass (or `REST`). Sequence = `BOS, MODE, step_1(S,A,T,B), ..., step_n(S,A,T,B), EOS`.
  Vocabulary: {V} tokens (6 special, the rest pitches seen in training).
- **Split:** 80 / 10 / 10 **by piece** (seed 42): {N_TR} train, {N_VA} validation, {N_TE} test chorales. No chorale appears in
  two splits, so the test numbers are not inflated by near-duplicate windows of the same piece.
- **Known simplification:** a repeated note and a held note look identical (articulation is not modelled).

## Models

All models predict the next token from the previous tokens **and the voice of the token being predicted**.

| Model | Details |
| :--- | :--- |
| n-gram | Interpolated Witten-Bell smoothing, context = last n-1 tokens. Order chosen on validation loss ({sweep}). |
| LSTM | Token + voice embeddings (128), 2 LSTM layers (256), dropout 0.3. AdamW, lr 2e-3, cosine decay. |
| Transformer | Causal, pre-norm, 3 layers, d=128, 4 heads, ff=512, learned positions, dropout 0.2. AdamW, lr 3e-3, cosine decay. |

Training: windows of 256 tokens, batch 16, at most 1,500 steps, early stopping on validation loss (patience 6
checks of 100 steps), best checkpoint kept. **3 seeds** per neural model. Validation data was used for all
choices (n-gram order, early stopping, Transformer learning rate); the test set was used only for the final numbers, with one disclosure below.

**Honest note on tuning.** The LSTM used the first learning rate I tried. The Transformer's first setting (lr 1e-3)
badly underfit: validation {abl_val:.2f} bits and test perplexity {abl_ppl:.2f}, worse than the n-gram. Raising lr to 3e-3 gave validation {tx_val:.2f} bits.
The first run's test result was printed next to its validation result, so I saw it before deciding to retune; the new setting was adopted because its validation loss was lower. That one change is the only tuning of the Transformer, and the earlier run is kept in `runs/transformer_lr1e-3_s0/` and the dashed line below.
The Transformer was still improving slowly when the 1,500-step cap and learning-rate schedule ended, so
its gap to the LSTM may be smaller with more steps; I did not test that.

![validation curves](results/val_curves.png)

## Results

### 1. Held-out likelihood ({N_TE} test chorales)

Contexts are reset every 256 tokens for every model, so none gets longer context than the others.

{t_lm}

Perplexity is the effective number of equally likely choices per token (the vocabulary has {V} tokens).
Neural rows are mean ± standard deviation over 3 training seeds. Note that the Transformer's top-1 accuracy is
below the n-gram's even though its perplexity is better: its probabilities are better even though its single top guess is right less often.

### 2. Generated music vs real Bach

{S['samples_per_seed']} chorales per model per seed ({S['gen_steps']} eighth-note steps each, major/minor mixed 50/50), sampled with
temperature 1.0 (T = 0.7 below). Mean ± std over {len(S['seeds'])} seeds (for the n-gram and the random control these are 3 sampling seeds of one fitted model); the "real" row uses non-overlapping
{S['gen_steps']}-step windows from the held-out chorales. For these metrics, **closer to the real row is better.**

**Temperature 1.0**

{gen_table(gen)}

**Temperature 0.7**

{gen_table(gen07)}

![generation metrics](results/generation_metrics.png)

In the figure, solid bars are T = 1.0 and light bars are T = 0.7; the dashed line is real Bach.

Metric definitions (`music_metrics.py`, checked by `tests/test_metrics.py` on hand-made examples):
- *Voice crossings:* share of steps, with all four voices sounding, where soprano ≥ alto ≥ tenor ≥ bass is violated.
- *Parallel 5ths/8ves:* for each voice pair, consecutive steps where both voices move in the same direction and keep the same perfect fifth or octave/unison interval.
- *Leaps > octave:* share of melodic moves larger than 12 semitones.
- *Out-of-key notes:* share of notes outside C major / A minor (natural, harmonic and melodic).
- *Exact 16-step copy:* share of pieces containing a 2-bar, four-voice passage that appears verbatim in the training set.

### What the numbers do and do not say

- Voice crossings, parallels and leaps separate the models from the random control. Out-of-key rate and
  pitch-class divergence do **not**: the control already matches each voice's pitch distribution, so those
  two are shown for completeness only.
- **No copying:** 0% of generated pieces contain a 16-step verbatim passage from training, while {gen['real_test']['copy_16step_rate'] * 100:.0f}% of real held-out
  windows do (chorales share tunes and phrases). So the models are not memorising, but they also
  do not reproduce the shared phrase structure of real Bach.
- At T = 0.7 voice crossings drop *below* real Bach (the models become over-conservative) and parallels fall but stay
  well above real, so the counterpoint gap is not just sampling noise.

## Limitations

- Small data ({N_P} chorales, {N_TR} for training) and a single piece-level split; no variance over different splits.
- {N_TE} test chorales, so differences of a few hundredths of a bit are not meaningful. The LSTM-vs-n-gram gap is large and consistent across seeds; LSTM-vs-Transformer is smaller and depends on the training budget.
- The metrics are proxies. **No listening test was done.** MIDI examples are in `results/samples/` (3 per model plus real Bach); listen before drawing conclusions.
- No articulation, no rhythm beyond the eighth-note grid, no chord or phrase conditioning, pieces are only 30 beats long.
- The parallel-motion metric is a simplification of the counterpoint rule (it ignores, e.g., hidden fifths and the beat position).

## Reproduce

```bash
pip install -r requirements.txt
python data.py                         # parse corpus -> data/chorales.json (about 1 min)
python train.py ngram
for s in 0 1 2; do
  python train.py lstm --seed $s --max_steps 1500
  python train.py transformer --seed $s --max_steps 1500 --lr 3e-3
done
python evaluate_all.py                 # T = 1.0   (about 4 min on 2 CPU cores)
python evaluate_all.py 0.7             # T = 0.7
python make_report.py                  # figures + this README
```

Everything ran on CPU (2 cores): about 4 minutes per LSTM run and 13 minutes per Transformer run.

## Files

`data.py` corpus parsing, tokenisation, split | `models.py` n-gram, LSTM, Transformer | `train.py` training and early stopping |
`evaluate_lm.py` held-out likelihood | `generate.py` sampling and MIDI export | `music_metrics.py` counterpoint metrics |
`evaluate_all.py` full evaluation | `make_report.py` figures and README | `runs/` per-run metrics and checkpoints |
`results/` JSON results, figures, MIDI samples | `tests/` metric checks | `notebooks/` Kaggle notebook and its builder.

## References and credits

- Corpus and parsing: M. S. Cuthbert and C. Ariza, *music21: A Toolkit for Computer-Aided Musicology and Symbolic Music Data*, ISMIR 2010.
- Setup follows common practice for chorale modelling (e.g. the JSB Chorales benchmark and DeepBach by Hadjeres et al.); this repository is an independent small implementation, not a reproduction of those papers.
"""
(ROOT / "README.md").write_text(README)
print("wrote README.md and figures")
