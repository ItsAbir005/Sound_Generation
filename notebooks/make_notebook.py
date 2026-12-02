"""Build notebooks/bach_chorale_generation.ipynb: the README as the article, then runnable code cells.
Run from the project root: python notebooks/make_notebook.py"""
import base64, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ["data.py", "models.py", "evaluate_lm.py", "generate.py", "music_metrics.py", "train.py"]
GITHUB = "https://github.com/ItsAbir005/Sound_Generation"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.splitlines(True)}


def link_images(text):
    """Point figures at the repo's raw files (keeps the notebook source tiny; Kaggle limits it to 1 MB)."""
    raw = "https://raw.githubusercontent.com/ItsAbir005/Sound_Generation/main/"
    return re.sub(r"!\[([^\]]*)\]\(([^)]+\.png)\)", lambda m: f"![{m.group(1)}]({raw}{m.group(2)})", text)


readme = link_images((ROOT / "README.md").read_text())
cells = [md(f"> Code, results and MIDI samples: [{GITHUB}]({GITHUB}). The text below is the project README; "
            "the code cells at the end of this notebook re-run a reduced version of the pipeline "
            "(n-gram + one LSTM seed, about 7 minutes on CPU).\n"), md(readme)]

cells.append(md("## Run it yourself (reduced run)\n\nThe full study (3 seeds for each neural model, Transformer, "
                "both temperatures) takes about 70 minutes on 2 CPU cores, so this notebook runs the n-gram baseline "
                "and **one** LSTM seed, then generates and scores 100 chorales. Numbers will be close to, not identical "
                "to, the table above (different seed set, one run). If `import music21` fails, turn on Internet in the "
                "notebook settings and run `pip install music21`."))

writer = ["from pathlib import Path", "WORK = Path('bach_demo').resolve(); WORK.mkdir(exist_ok=True)", "(WORK / 'data').mkdir(exist_ok=True)"]
for name in SRC:
    body = (ROOT / name).read_text()
    assert "'''" not in body, name
    writer.append(f"(WORK / {name!r}).write_text(r'''{body}''')")
writer.append("print('wrote', sorted(p.name for p in WORK.glob('*.py')))")
cells.append(code("\n".join(writer)))

cells.append(code('''import subprocess, sys
try:
    import music21
except ImportError:  # fresh Kaggle image: needs Internet ON in notebook settings
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "music21"])
    import music21
import torch
print("music21", music21.__version__, "| torch", torch.__version__, "| python", sys.version.split()[0])

def run(*args):
    """Run a script in the demo folder and stream its output into the cell."""
    p = subprocess.Popen([sys.executable, "-W", "ignore", *args], cwd=WORK, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    assert p.wait() == 0, "command failed"

run("data.py")          # parse the corpus, build tokens, split by piece (about 1 min)'''))
cells.append(code('''run("train.py", "ngram")                                   # picks the order on validation data
run("train.py", "lstm", "--seed", "0", "--max_steps", "1500")   # about 4 min on CPU'''))
cells.append(code('''import sys, numpy as np, torch
sys.path.insert(0, str(WORK))
from train import prepare
from models import make_model, NGram
from generate import generate_nn, generate_ngram, write_midi, GEN_STEPS
from music_metrics import pc_hist, summarize, windows_set
import json, os
os.chdir(WORK)

pieces, vocab, train, val, test, (tr, va, te) = prepare()
train_grids = [np.array(pieces[i]["grid"]) for i in tr]
wset, train_hist = windows_set(train_grids), pc_hist(train_grids)

# real held-out reference: non-overlapping 60-step windows of the test chorales
real, real_modes = [], []
for i in te:
    g = np.array(pieces[i]["grid"])
    for s in range(0, g.shape[1] - GEN_STEPS + 1, GEN_STEPS):
        real.append(g[:, s:s + GEN_STEPS]); real_modes.append(pieces[i]["mode"])

model = make_model("lstm", vocab.size)
model.load_state_dict(torch.load("runs/lstm_s0/best.pt")["state"])
order = json.load(open("runs/ngram/results.json"))["order"]
ng = NGram(vocab.size, order).fit(train)
uni = NGram(vocab.size, 1).fit(train)

rows = {"real held-out Bach": summarize(real, real_modes, train_hist, wset)}
g, m = generate_ngram(uni, vocab, 100, 1.0, 1); rows["random (per-voice marginals)"] = summarize(g, m, train_hist, wset)
g, m = generate_ngram(ng, vocab, 100, 1.0, 2); rows[f"{order}-gram"] = summarize(g, m, train_hist, wset)
g, m = generate_nn(model, "lstm", vocab, 100, 1.0, 3); rows["LSTM (seed 0)"] = summarize(g, m, train_hist, wset)
for i in range(3):
    write_midi(g[i], f"lstm_demo_{i}.mid")

import pandas as pd
cols = ["voice_crossing_rate", "parallel_5ths_8ves_per_100_steps", "big_leap_rate", "out_of_key_rate", "copy_16step_rate"]
pd.DataFrame(rows).T[cols].round(3)'''))
cells.append(md("The three `lstm_demo_*.mid` files written above are samples from the model you just trained (open them in "
                "any MIDI player). Real-Bach and other model samples from the full study are in the GitHub repository under "
                "`results/samples/`."))

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "bach_chorale_generation.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, f"{out.stat().st_size / 1e3:.0f} KB")
