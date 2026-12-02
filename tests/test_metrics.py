"""Hand-made checks for the counterpoint metrics. Run: python tests/test_metrics.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from music_metrics import big_leap_rate, out_of_key_rate, parallel_per_100_steps, voice_crossing_rate


def test_parallel_fifths():
    # soprano G4->A4 over alto C4->D4 keeps a perfect fifth: 1 hit in 2 transitions
    g = np.zeros((4, 3), int)
    g[0], g[1], g[2], g[3] = [67, 69, 69], [60, 62, 62], [55, 55, 55], [48, 48, 48]
    assert parallel_per_100_steps(g) == 50.0


def test_no_parallels_in_contrary_motion():
    g = np.array([[67, 69], [60, 55], [52, 52], [48, 48]])  # soprano up, alto down
    assert parallel_per_100_steps(g) == 0.0


def test_voice_crossing():
    g = np.array([[67, 60], [60, 64], [55, 55], [48, 48]])  # alto above soprano in step 2
    assert voice_crossing_rate(g) == 0.5


def test_out_of_key():
    g = np.array([[60, 61, 62, 64], [0] * 4, [0] * 4, [0] * 4])  # C# is outside C major
    assert out_of_key_rate(g, "major") == 0.25


def test_big_leap():
    assert big_leap_rate(np.array([[48, 62], [0, 0], [0, 0], [0, 0]])) == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
