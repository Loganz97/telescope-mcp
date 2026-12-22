"""The tool that sends a sound itself to the model, for models that take audio.

Every other tool sends text. The user can turn this one off with TELESCOPE_MCP_LISTEN=off.
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import soundfile
from mcp.types import AudioContent, TextContent, ToolAnnotations
from pydantic import Field

from . import TelescopeError, audio, config, dsp, heard, library
from .app import READ, Sound, tool

RATE = 24000  # keeps everything below 12 kHz, more than current models use
MAX_SECONDS = 30.0
SAVE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)
KEEP_SECONDS = 24 * 3600  # how long the copies stay on disk


def clip(sound: int | str, start: float = 0, seconds: float = 15) -> tuple[bytes, dict]:
    """A short 16-bit WAV of the sound, small enough to send to a model."""
    path = library.resolve(sound)
    with audio.open_audio(path) as file:
        rate, total = file.samplerate, file.frames / file.samplerate
        if start >= total:
            raise TelescopeError(f"The sound is only {total:.2f} s long.")
        if file.channels > 2:
            raise TelescopeError("Only mono and stereo sounds can be sent.")
        file.seek(round(start * rate))
        data = audio.read_frames(file, round(seconds * rate))
    data = np.concatenate(list(dsp.convert_rate([data], rate, RATE)), axis=1)
    peak = audio._peak(data)
    if peak > 1:
        data = data / peak
    out = io.BytesIO()
    soundfile.write(out, data.T, RATE, "PCM_16", format="WAV")
    return out.getvalue(), {
        "file": path.name,
        "start": start,
        "seconds": round(data.shape[1] / RATE, 2),
        "of_seconds": round(total, 2),
        "peak_db": audio.to_db(peak),
    }


def _keep(data: bytes, name: str) -> Path:
    """Save the clip for apps that drop audio from tools but can open a file."""
    folder = config.data_dir() / "clips"
    folder.mkdir(parents=True, exist_ok=True)
    now = time.time()
    for old in folder.glob("*.wav"):
        try:
            if now - old.stat().st_mtime > KEEP_SECONDS:
                old.unlink()
        except OSError:
            continue
    path = folder / f"{audio.clean_name(name)[:80]} {time.time_ns()}.wav"
    path.write_bytes(data)
    return path


def listen_to_sound(
    sound: Sound,
    start: Annotated[float, Field(ge=0, description="Where to begin, in seconds.")] = 0,
    seconds: Annotated[float, Field(gt=0, le=MAX_SECONDS)] = 15,
) -> list[TextContent | AudioContent]:
    """Hear a sound yourself. Only for models that take audio input.

    Use it on your last few candidates, and on everything you make, to check it against what the
    user asked for. Long sounds need several calls with a later start. If no audio reaches you,
    open clip_path with your own file reader if it takes audio. If that fails too, use
    analyze_sound and say you haven't heard it. Never describe a sound as if you heard it when you
    didn't. When you've heard a library sound, save what you heard with save_listening_notes.
    """
    data, about = clip(sound, start, seconds)
    heard.mark_listened(library.resolve(sound))
    about["clip_path"] = str(_keep(data, Path(about["file"]).stem))
    # The audio comes first because Codex's instructions show models how to pass on content[0].
    return [
        AudioContent(
            type="audio", data=base64.b64encode(data).decode("ascii"), mime_type="audio/wav"
        ),
        TextContent(type="text", text=json.dumps(about)),
    ]


def save_listening_notes(
    notes: Annotated[list[heard.Note], Field(min_length=1, max_length=50)],
) -> dict[str, Any]:
    """Save what you heard in library sounds, so later searches and similarity can use it.

    Only for sounds whose audio reached you from listen_to_sound. Describe what you heard, never
    what the file name or keywords say, because a note copied from the tags adds nothing and a
    guess misleads later searches. Saving again replaces the note. The sound files aren't changed.
    """
    return heard.save(notes)


def sounds_without_notes(
    library_name: Annotated[str | None, Field(description='Such as "Foundation".')] = None,
    folder: Annotated[str | None, Field(description="Part of a folder path.")] = None,
    category: Annotated[
        str | None, Field(description="UCS category, CatID or vendor category.")
    ] = None,
    limit: Annotated[int, Field(ge=1, le=50)] = 10,
) -> dict[str, Any]:
    """List the next library sounds nobody has described yet, one per group of numbered takes.

    Use it when the user asks you to listen through a library or folder. Before you start, tell
    them how many sounds and minutes are left and that each clip goes to your provider, and get a
    yes. Then repeat: take the next few, hear each with listen_to_sound, and save them with
    save_listening_notes. Progress is kept, so the work can stop and continue in another chat.
    """
    return heard.undescribed(library_name, folder, category, limit)


if config.listening():
    tool(READ)(listen_to_sound)
    tool(SAVE)(save_listening_notes)
    tool(READ)(sounds_without_notes)
