"""An optional tool that sends a sound itself to the model, for models that take audio.

It's registered only when TELESCOPE_MCP_LISTEN is on. Every other tool sends text, so turning this
on is the user's choice to share audio with their assistant's provider. Some apps also fail when a
tool returns audio to a model that can't take it.
"""

from __future__ import annotations

import base64
import io
import json
from typing import Annotated

import numpy as np
import soundfile
from mcp.types import AudioContent, TextContent
from pydantic import Field

from . import TelescopeError, audio, config, dsp, library
from .app import READ, Sound, tool

RATE = 24000  # keeps everything below 12 kHz, more than current models use
MAX_SECONDS = 30.0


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


def listen_to_sound(
    sound: Sound,
    start: Annotated[float, Field(ge=0, description="Where to begin, in seconds.")] = 0,
    seconds: Annotated[float, Field(gt=0, le=MAX_SECONDS)] = 15,
) -> list[TextContent | AudioContent]:
    """Hear a sound yourself. Only for models that take audio input.

    The audio goes to your provider, so send only what you need: a few candidates, or a result you
    want to check. If you receive no audio, say so and use analyze_sound. Never describe a sound as
    if you heard it when you didn't.
    """
    data, about = clip(sound, start, seconds)
    return [
        TextContent(type="text", text=json.dumps(about)),
        AudioContent(
            type="audio", data=base64.b64encode(data).decode("ascii"), mime_type="audio/wav"
        ),
    ]


if config.listening():
    tool(READ)(listen_to_sound)
