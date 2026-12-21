"""Editing and analysis. Source files are only ever opened for reading.

The tools mirror the ones in Telescope's edit bar. Telescope can't be driven from outside its own
window, so these are separate implementations. Reverb and time stretching come from pedalboard,
which wraps the JUCE reverb and the Rubber Band stretcher.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pedalboard import (
    HighpassFilter,
    HighShelfFilter,
    LowpassFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
    Reverb,
    time_stretch,
)
from pedalboard.io import AudioFile
from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, config, library
from .metadata import copy_metadata

MAX_EDIT_SECONDS = 900
MAX_VARIATION_SECONDS = 60
CLICK_GUARD_SECONDS = 0.002
SILENCE_DB = -120.0

Seconds = Annotated[float, Field(ge=0)]


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Region(Step):
    start: Seconds = Field(0, description="Where the region begins, in seconds.")
    end: Seconds | None = Field(None, description="Where it ends. Leave out for the end of file.")


class Trim(Region):
    """Keep only this region."""

    type: Literal["trim"]


class FadeIn(Step):
    """Fade up from silence over the first seconds of the sound."""

    type: Literal["fade_in"]
    seconds: float = Field(gt=0)


class FadeOut(Step):
    """Fade to silence over the last seconds of the sound."""

    type: Literal["fade_out"]
    seconds: float = Field(gt=0)


class Reverse(Region):
    """Play the region, or the whole sound, backward."""

    type: Literal["reverse"]


class Normalize(Region):
    """Scale the region, or the whole sound, so its peak reaches peak_db."""

    type: Literal["normalize"]
    peak_db: float = Field(-0.5, le=0, ge=-60)


class Speed(Step):
    """Change speed and pitch together, like a tape machine. 12 semitones is twice as fast."""

    type: Literal["speed"]
    semitones: float = Field(ge=-24, le=24)


class Distance(Step):
    """Place the sound in a space: farther away, to one side, with or without a room."""

    type: Literal["distance"]
    distance: float = Field(ge=0, le=1, description="0 is right here, 1 is far away.")
    pan: float = Field(0, ge=-1, le=1, description="-1 is hard left, 1 is hard right.")
    reverb: bool = Field(True, description="Add room reverb.")
    room_size: float = Field(0.5, ge=0, le=1)


Operation = Annotated[
    Trim | FadeIn | FadeOut | Reverse | Normalize | Speed | Distance, Field(discriminator="type")
]


# Reading and writing


def _peak(audio: np.ndarray) -> float:
    """The largest sample, found without making a copy of what may be a very long file."""
    return max(float(audio.max(initial=0)), -float(audio.min(initial=0)))


def _db(value: float) -> float:
    return round(max(SILENCE_DB, 20 * float(np.log10(max(value, 1e-6)))), 1)


def _load(path: Path, start: float, end: float | None, limit: float) -> tuple[np.ndarray, int]:
    with AudioFile(str(path)) as file:
        rate = int(file.samplerate)
        length = file.frames / rate
        end = length if end is None else min(end, length)
        if start >= end:
            raise TelescopeError(
                f"The region {start:g} to {end:g} s is empty. The sound is {length:.3f} s long."
            )
        if end - start > limit:
            raise TelescopeError(
                f"That's {end - start:.0f} s of audio, and this tool handles up to {limit:g} s. "
                "Use start and end to pick a shorter region."
            )
        first = round(start * rate)
        file.seek(first)
        audio = file.read(max(1, round(end * rate) - first))
    # Cutting mid-wave clicks, so soften the edges that aren't the file's own.
    guard = min(round(CLICK_GUARD_SECONDS * rate), audio.shape[1] // 2)
    if guard and start > 0:
        audio[:, :guard] *= np.linspace(0, 1, guard, dtype=np.float32)
    if guard and end < length:
        audio[:, -guard:] *= np.linspace(1, 0, guard, dtype=np.float32)
    return audio, rate


def _clean_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if name.lower().endswith((".wav", ".wave")):
        name = name.rsplit(".", 1)[0].rstrip(" .")
    if not name or re.fullmatch(r"(?i)con|prn|aux|nul|com\d|lpt\d", name.split(".")[0]):
        raise TelescopeError("That file name can't be used. Pick another output_name.")
    return name[:180]


def _output_folder(output_folder: str | None) -> Path:
    if output_folder is None:
        folder = config.export_dir()
        folder.mkdir(parents=True, exist_ok=True)
    else:
        folder = Path(output_folder).expanduser()
        if not folder.is_absolute() or not folder.is_dir():
            raise TelescopeError(f"{output_folder} must be the full path of an existing folder.")
    return folder.resolve()


def _save(audio: np.ndarray, rate: int, source: Path, folder: Path, name: str) -> dict[str, Any]:
    """Write a new 24-bit WAV. An existing file is never replaced."""
    peak = _peak(audio)
    lowered = peak > 1
    if lowered:
        audio = audio * (10 ** (-0.1 / 20) / peak)
    part = folder / f".{uuid.uuid4().hex}.wav"
    try:
        with AudioFile(str(part), "w", rate, audio.shape[0], bit_depth=24) as file:
            file.write(audio.astype(np.float32, copy=False))
        copy_metadata(source, part)
        number = 1
        while True:
            target = folder / (f"{name}.wav" if number == 1 else f"{name} ({number}).wav")
            try:
                os.close(os.open(target, os.O_CREAT | os.O_EXCL))  # claim the name
                break
            except FileExistsError:
                number += 1
        os.replace(part, target)
    except OSError as error:
        raise TelescopeError(f"Couldn't write to {folder}: {error.strerror or error}") from error
    finally:
        part.unlink(missing_ok=True)
    library.record_export(target)
    result = {
        "path": str(target),
        "seconds": round(audio.shape[1] / rate, 3),
        "peak_db": _db(_peak(audio)),
    }
    if lowered:
        result["note"] = "The result was too loud for the file, so it was turned down to -0.1 dB."
    return result


# Edits


def _slice(step: Region, audio: np.ndarray, rate: int) -> slice:
    total = audio.shape[1]
    start = round(step.start * rate)
    end = total if step.end is None else min(total, round(step.end * rate))
    if start >= end:
        raise TelescopeError(
            f"The {step.type} region is empty. The sound is {total / rate:.3f} s long at that step."
        )
    return slice(start, end)


def _fade(length: int) -> np.ndarray:
    """An equal-power curve, which sounds even from start to finish."""
    return np.sin(np.linspace(0, np.pi / 2, length, dtype=np.float32))


def _resample(audio: np.ndarray, factor: float) -> np.ndarray:
    """Play faster (factor > 1) or slower by band-limited resampling."""
    from pedalboard.io import StreamResampler

    base = 48000.0
    resampler = StreamResampler(base * factor, base, audio.shape[0])
    return np.concatenate([resampler.process(audio), resampler.process(None)], axis=1)


def _as_stereo(audio: np.ndarray) -> np.ndarray:
    return np.repeat(audio, 2, axis=0) if audio.shape[0] == 1 else audio.copy()


def _pan(audio: np.ndarray, pan: float) -> np.ndarray:
    """Balance control: the far side drops away and the near side keeps its level."""
    if audio.shape[0] != 2 or not pan:
        return audio
    gains = np.array([[min(1.0, 1 - pan)], [min(1.0, 1 + pan)]], dtype=np.float32)
    return audio * np.sin(gains * np.pi / 2)


def _distance(audio: np.ndarray, rate: int, step: Distance) -> np.ndarray:
    if audio.shape[0] > 2:
        raise TelescopeError("Distance works on mono and stereo sounds only.")
    audio = _as_stereo(audio)
    d = step.distance
    if d:
        # Air absorbs highs, close-up bass thins out, and the stereo image narrows with distance.
        cutoff = min(20000 * (2500 / 20000) ** d, rate * 0.45)
        audio = Pedalboard([LowpassFilter(cutoff), HighpassFilter(20 + 100 * d)])(audio, rate)
        middle = audio.mean(axis=0, keepdims=True)
        audio = middle + (audio - middle) * (1 - 0.8 * d)
    audio = _pan(audio, step.pan)
    direct = 10 ** (-24 * d / 20)
    if not step.reverb:
        return audio * direct
    tail = np.zeros((2, round((0.5 + 3.5 * step.room_size) * rate)), dtype=np.float32)
    padded = np.concatenate([audio, tail], axis=1)
    room = Reverb(room_size=step.room_size, damping=0.5, wet_level=1 / 3, dry_level=0, width=1)
    # The room fades more slowly than the direct sound, which is what makes it seem far away.
    wet = room(padded, rate) * (0.15 + 0.35 * d) * 10 ** (-10 * d / 20)
    mixed = padded * direct + wet
    loud = np.flatnonzero(np.max(np.abs(mixed), axis=0) > 10 ** (-80 / 20))
    end = max(audio.shape[1], int(loud[-1]) + 1 if loud.size else 0)
    mixed = mixed[:, :end]
    guard = min(round(0.02 * rate), end)
    mixed[:, -guard:] *= np.linspace(1, 0, guard, dtype=np.float32)
    return mixed


def _apply(audio: np.ndarray, rate: int, step: Step) -> np.ndarray:
    if isinstance(step, (FadeIn, FadeOut)):
        length = min(audio.shape[1], max(1, round(step.seconds * rate)))
        if isinstance(step, FadeIn):
            audio[:, :length] *= _fade(length)
        else:
            audio[:, -length:] *= _fade(length)[::-1]
    elif isinstance(step, Trim):
        region = _slice(step, audio, rate)
        total = audio.shape[1]
        audio = audio[:, region].copy()
        guard = min(round(CLICK_GUARD_SECONDS * rate), audio.shape[1] // 2)
        if guard and region.start > 0:
            audio[:, :guard] *= np.linspace(0, 1, guard, dtype=np.float32)
        if guard and region.stop < total:
            audio[:, -guard:] *= np.linspace(1, 0, guard, dtype=np.float32)
    elif isinstance(step, Reverse):
        region = _slice(step, audio, rate)
        audio[:, region] = audio[:, region][:, ::-1].copy()
    elif isinstance(step, Normalize):
        region = _slice(step, audio, rate)
        peak = _peak(audio[:, region])
        if peak < 1e-6:
            raise TelescopeError("There's only silence in the region to normalize.")
        audio[:, region] *= 10 ** (step.peak_db / 20) / peak
    elif isinstance(step, Speed):
        audio = _resample(audio, 2 ** (step.semitones / 12))
    elif isinstance(step, Distance):
        audio = _distance(audio, rate, step)
    return audio


def edit(
    sound: int | str,
    operations: list[Operation],
    output_name: str | None = None,
    output_folder: str | None = None,
) -> dict[str, Any]:
    if not operations:
        raise TelescopeError("List at least one operation.")
    source = library.resolve(sound)
    name = _clean_name(output_name or f"{source.stem}_edited")
    folder = _output_folder(output_folder)
    steps = list(operations)
    start, end = 0.0, None
    if isinstance(steps[0], Trim):  # read only the part that's kept
        first = steps.pop(0)
        start, end = first.start, first.end
    audio, rate = _load(source, start, end, MAX_EDIT_SECONDS)
    for step in steps:
        audio = _apply(audio, rate, step)
        if audio.shape[1] > MAX_EDIT_SECONDS * rate:
            raise TelescopeError(f"The result would be longer than {MAX_EDIT_SECONDS} s.")
    return {"source": str(source), **_save(audio, rate, source, folder, name)}


# Variations

STRENGTHS = {
    # pitch (semitones), volume (dB), pan, EQ (dB), stretch (share of length), envelope (dB)
    "subtle": (0.5, 1.0, 0.05, 1.0, 0.02, 0.5),
    "medium": (1.5, 2.5, 0.15, 2.5, 0.06, 1.5),
    "strong": (4.0, 5.0, 0.35, 5.0, 0.15, 3.0),
}


def make_variations(
    sound: int | str,
    count: int = 4,
    strength: Literal["subtle", "medium", "strong"] = "subtle",
    *,
    pitch_semitones: float | None = None,
    volume_db: float | None = None,
    pan: float | None = None,
    eq_db: float | None = None,
    stretch_percent: float | None = None,
    link_pitch_and_volume: bool = False,
    preserve_length: bool = False,
    preserve_formants: bool = False,
    start: float = 0,
    end: float | None = None,
    seed: int | None = None,
    output_name: str | None = None,
    output_folder: str | None = None,
) -> dict[str, Any]:
    source = library.resolve(sound)
    name = _clean_name(output_name or f"{source.stem}_variation")
    folder = _output_folder(output_folder)
    audio, rate = _load(source, start, end, MAX_VARIATION_SECONDS)
    base = STRENGTHS[strength]
    max_pitch = base[0] if pitch_semitones is None else pitch_semitones
    max_volume = base[1] if volume_db is None else volume_db
    max_pan = base[2] if pan is None else pan
    max_eq = base[3] if eq_db is None else eq_db
    max_stretch = base[4] if stretch_percent is None else stretch_percent / 100
    max_envelope = base[5]
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    random = np.random.default_rng(seed)
    source_length = audio.shape[1]
    made = []
    for number in range(1, count + 1):
        # Spread the main draw across the range, so no two variations land on nearly the same spot.
        slot = -1 + 2 * (((number - 1) * 0.618034 + 0.5 * random.random()) % 1)
        pitch = slot * max_pitch
        volume = (slot if link_pitch_and_volume else random.uniform(-1, 1)) * max_volume
        position = random.uniform(-1, 1) * max_pan
        speed = 1 + random.uniform(-1, 1) * max_stretch
        low, mid, high = random.uniform(-1, 1, 3) * max_eq
        out = time_stretch(
            audio,
            rate,
            stretch_factor=speed,
            pitch_shift_in_semitones=pitch,
            preserve_formants=preserve_formants,
        )
        eq = [LowShelfFilter(200, low), PeakFilter(1200, mid), HighShelfFilter(5000, high)]
        out = _pan(Pedalboard(eq)(out, rate), position)
        points = np.linspace(0, out.shape[1], 6)
        curve = np.interp(
            np.arange(out.shape[1]), points, random.uniform(-1, 1, points.size) * max_envelope
        )
        out = out * (10 ** ((volume + curve) / 20)).astype(np.float32)
        if preserve_length and out.shape[1] != source_length:
            guard = min(round(0.005 * rate), source_length)
            if out.shape[1] > source_length:
                out = out[:, :source_length].copy()
                out[:, -guard:] *= np.linspace(1, 0, guard, dtype=np.float32)
            else:
                out = np.pad(out, ((0, 0), (0, source_length - out.shape[1])))
        saved = _save(out, rate, source, folder, f"{name} {number:02d}")
        saved["changes"] = {
            "pitch_semitones": round(pitch, 2),
            "volume_db": round(volume, 2),
            "pan": round(position, 2),
            "length_percent": round(100 / speed, 1),
            "eq_low_mid_high_db": [round(float(value), 1) for value in (low, mid, high)],
        }
        made.append(saved)
    return {"source": str(source), "seed": seed, "variations": made}


# Analysis

BANDS = {"low": (20, 250), "mid": (250, 2000), "high": (2000, 8000), "air": (8000, 20000)}


def analyze(sound: int | str, start: float = 0, end: float | None = None) -> dict[str, Any]:
    source = library.resolve(sound)
    with AudioFile(str(source)) as file:
        rate = int(file.samplerate)
        length = file.frames / rate
        end = length if end is None else min(end, length)
        if start >= end:
            raise TelescopeError(f"That region is empty. The sound is {length:.3f} s long.")
        hop = max(1, rate // 100)
        size = 4096
        window = np.hanning(size).astype(np.float32)
        file.seek(round(start * rate))
        left = round((end - start) * rate)
        levels: list[np.ndarray] = []
        spectrum = np.zeros(size // 2 + 1)
        peak = energy = side = 0.0
        count = 0
        while left > 0:
            block = file.read(min(left, hop * 1000))
            if not block.shape[1]:
                break
            left -= block.shape[1]
            count += block.shape[1]
            peak = max(peak, _peak(block))
            power = np.mean(block**2, axis=0)
            energy += float(power.sum())
            mono = block.mean(axis=0)
            side += float((power - mono**2).sum())
            pad = -power.size % hop
            levels.append(np.sqrt(np.pad(power, (0, pad)).reshape(-1, hop).mean(axis=1)))
            mono = np.pad(mono, (0, max(0, size - mono.size)))
            frames = mono[: mono.size // size * size].reshape(-1, size)
            spectrum += (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).sum(axis=0)
    envelope = np.concatenate(levels)
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    total = spectrum.sum() or 1.0
    bands = {
        name: round(float(spectrum[(frequencies >= a) & (frequencies < b)].sum() / total) * 100)
        for name, (a, b) in BANDS.items()
    }
    events = _events(envelope, start)
    buckets = np.array_split(envelope, min(40, envelope.size))
    return {
        "source": str(source),
        "file_seconds": round(length, 3),
        "analyzed_region": [round(start, 3), round(end, 3)],
        "peak_db": _db(peak),
        "average_db": _db((energy / max(1, count)) ** 0.5),
        "loudest_at": round(start + float(np.argmax(envelope)) / 100, 2),
        "stereo_width": round(side / energy, 2) if energy else 0.0,
        "band_share_percent": bands,
        "brightness_hz": round(float((frequencies * spectrum).sum() / total)),
        "events": events[:60],
        "event_count": len(events),
        "level_over_time_db": [_db(float(bucket.max())) for bucket in buckets],
    }


def _events(envelope: np.ndarray, offset: float) -> list[dict[str, float]]:
    """Separate hits or passages: stretches within 35 dB of the loudest moment.

    Gaps shorter than 80 ms don't split an event.
    """
    top = float(envelope.max(initial=0))
    if top < 1e-5:
        return []
    active = np.flatnonzero(envelope > top * 10 ** (-35 / 20))
    pieces = np.split(active, np.flatnonzero(np.diff(active) > 8) + 1)
    return [
        {
            "start": round(offset + int(piece[0]) / 100, 2),
            "end": round(offset + (int(piece[-1]) + 1) / 100, 2),
            "peak_level_db": _db(float(envelope[piece[0] : piece[-1] + 1].max())),
        }
        for piece in pieces
    ]
