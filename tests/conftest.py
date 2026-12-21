import struct
from pathlib import Path

import numpy as np
import pytest
from pedalboard.io import AudioFile

RATE = 48000


def tone(seconds=1.0, frequency=440.0, level=0.25, channels=2):
    time = np.arange(round(seconds * RATE)) / RATE
    return np.tile((level * np.sin(2 * np.pi * frequency * time)).astype(np.float32), (channels, 1))


def write_wav(path: Path, audio=None, **tags):
    """Write a synthetic WAV with an iXML block laid out the way Soundminer embeds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = tone() if audio is None else audio
    with AudioFile(str(path), "w", RATE, audio.shape[0], bit_depth=24) as file:
        file.write(audio)
    if tags:
        body = "".join(f"<{key.upper()}>{value}</{key.upper()}>" for key, value in tags.items())
        raw = f"<BWFXML><USER>{body}</USER></BWFXML>".encode()
        with open(path, "r+b") as file:
            file.seek(0, 2)
            file.write(struct.pack("<4sI", b"iXML", len(raw)) + raw + b"\0" * (len(raw) & 1))
            size = file.tell() - 8
            file.seek(4)
            file.write(struct.pack("<I", size))
    return path


def read_wav(path):
    with AudioFile(str(path)) as file:
        return file.read(file.frames), int(file.samplerate)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Keep every test away from the real index, exports and Telescope settings."""
    monkeypatch.setenv("TELESCOPE_MCP_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TELESCOPE_MCP_EXPORT_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("TELESCOPE_APP_DATA", str(tmp_path / "appdata"))


@pytest.fixture
def sounds(tmp_path):
    from telescope_mcp import library

    root = (tmp_path / "Sounds").resolve()
    boom = "DSGNBoom_BOOM-Abyss_Maker_Base.wav"
    write_wav(
        root / "Base" / "Booms" / boom,
        tracktitle="Abyss", keywords="Deep, Boom, Impact, Sub", library="Base",
        category="DESIGNED", subcategory="BOOM", catid="DSGNBoom", vendorcategory="BOOM",
    )  # fmt: skip
    for number in (1, 2, 3):
        write_wav(
            root / "Steps" / "High Heels" / f"FOOTHmn_HEELS-Walk Wood 0{number}_Maker_Steps.wav",
            tone(0.3),
            tracktitle=f"Walk Wood 0{number}", keywords="Footstep, Walking, Wood", library="Steps",
            category="FOOTSTEPS", vendorcategory="HEELS",
        )  # fmt: skip
    write_wav(root / "Steps" / "AMBForst_FOREST-Deep Woods_Maker_Steps.wav", tone(3))
    library.index_library(str(root))
    return root
