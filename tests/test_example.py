import csv
import runpy
import sys
from pathlib import Path

import numpy as np
from conftest import RATE, read_wav

SCRIPT = Path(__file__).parents[1] / "examples" / "rainy_night.py"


def test_demo_scene_builds(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path / "scene")])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    scene = tmp_path / "scene" / "Rainy night v01"
    with open(scene / "cue list.csv", encoding="utf-8-sig", newline="") as file:
        assert len(list(csv.reader(file))) == 7  # a heading and six cues
    mix = sum(read_wav(path)[0] for path in (scene / "Stems").glob("*.wav"))
    assert mix.shape == (2, 32 * RATE)
    assert 0.5 < np.abs(mix).max() < 1
    loudest = np.abs(mix).max(axis=0).argmax() / RATE
    assert abs(loudest - 25.5) < 0.1
