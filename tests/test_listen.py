import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import tone, write_wav

from telescope_mcp import TelescopeError, library, tools_listen

ASK = """
import json, sys, anyio
from mcp import Client
from telescope_mcp.server import mcp

async def go():
    async with Client(mcp) as client:
        names = [t.name for t in (await client.list_tools()).tools]
        reply = []
        if "listen_to_sound" in names:
            reply = [c.model_dump() for c in
                     (await client.call_tool("listen_to_sound", {"sound": 1})).content]
        print(json.dumps([names, mcp.instructions, reply]))

anyio.run(go)
"""


def ask(setting):
    env = {**os.environ, "TELESCOPE_MCP_LISTEN": setting}
    run = subprocess.run(
        [sys.executable, "-c", ASK], check=False, env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def test_listening_is_on_unless_it_is_turned_off(sounds, tmp_path):
    names, instructions, _ = ask("off")
    assert "listen_to_sound" not in names
    assert "can't hear audio" in instructions and "@" not in instructions
    names, instructions, (clip, about) = ask("")
    assert "listen_to_sound" in names
    assert "can't hear audio" not in instructions and "listen_to_sound" in instructions
    about = json.loads(about["text"])
    assert about["file"].endswith(".wav")
    assert clip["type"] == "audio" and clip["mime_type"] == "audio/wav"
    heard = base64.b64decode(clip["data"])
    assert heard[:4] == b"RIFF"
    assert Path(about["clip_path"]).read_bytes() == heard
    assert Path(about["clip_path"]).is_relative_to(tmp_path)


def test_clip_is_the_right_part_at_the_same_pitch(tmp_path):
    root = tmp_path / "More"
    sound = np.concatenate([tone(1, 300), tone(1, 1000)], axis=1)
    path = write_wav(root / "two.wav", sound)
    before = path.read_bytes()
    library.index_library(str(root))
    data, about = tools_listen.clip(str(path), start=1, seconds=5)
    audio, rate = soundfile.read(io.BytesIO(data), always_2d=True)
    assert rate == 24000 and audio.shape == (24000, 2) and about["seconds"] == 1
    peak = np.abs(np.fft.rfft(audio[:, 0])).argmax() * rate / len(audio)
    assert peak == pytest.approx(1000, abs=2)
    assert np.abs(audio[2000:-2000]).max() == pytest.approx(0.25, abs=0.01)
    assert path.read_bytes() == before
    with pytest.raises(TelescopeError, match="only 2.00 s"):
        tools_listen.clip(str(path), start=3)
