"""Make a new sound out of existing ones: layers, sequences of hits, and fitting to a length."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.ndimage import uniform_filter1d

from . import TelescopeError, audio, dsp, library, looping

MAX_LAYERS = 12
MAX_POOL = 100
MAX_HITS = 500
MAX_POOL_SECONDS = 600
MAX_STRETCH = 2.0
MAX_STRETCH_SECONDS = 60  # longer takes more than a minute to work out
MAX_LAYER_SECONDS = 1800  # all layers added together, for the same reason
MAX_VARIED_SECONDS = 150  # audio made by vary, for the same reason
LAYER_CACHE_BYTES = 300_000_000
ATTACK_SHARE = 0.25  # an attack is where the level first reaches a quarter of its highest (-12 dB)
MAX_LEAD_SECONDS = 0.2


class Layer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sound: int | str = Field(description="A sound id, or the path of a file this server made.")
    at: float = Field(
        0, ge=0, le=audio.MAX_EDIT_SECONDS, description="Time in the result, in seconds."
    )
    align: Literal["start", "peak", "end"] = Field(
        "start",
        description="Which point of the layer lands on 'at': its start, its loudest moment or its "
        "end. Use peak to line a hit up with another hit.",
    )
    gain_db: float = Field(0, ge=-60, le=24)
    pan: float = Field(0, ge=-1, le=1, description="-1 is hard left, 1 is hard right.")
    operations: list[audio.Operation] = Field(
        default_factory=list, description="Edits to this layer first, as in edit_sound."
    )


def _file_info(path: Path) -> tuple[int, int, float]:
    with audio.open_audio(path) as file:
        if file.channels > 2:
            raise TelescopeError("Only mono and stereo sounds can be combined.")
        return file.samplerate, file.channels, file.frames / file.samplerate


def _convert(data: np.ndarray, rate: int, target: int, channels: int) -> np.ndarray:
    if rate != target:
        data = dsp.resample(data, rate / target)
    if channels == 2 and data.shape[0] == 1:
        data = audio._as_stereo(data)
    return data


def _power(data: np.ndarray, rate: int, seconds: float) -> np.ndarray:
    """Mean square level around every sample, over a short window."""
    power = np.zeros(data.shape[1], dtype=np.float32)
    for channel in data:
        power += channel * channel
    power /= data.shape[0]
    return uniform_filter1d(power, max(1, round(seconds * rate)), mode="constant", output=power)


def loudest_sample(data: np.ndarray, rate: int) -> int:
    """The middle of the loudest 10 ms."""
    return int(np.argmax(_power(data, rate, 0.01)))


def attack_sample(data: np.ndarray, rate: int) -> int:
    level = _power(data, rate, 0.001)
    return int(np.argmax(level >= level.max() * ATTACK_SHARE**2))


def _lower_if_too_loud(mix: np.ndarray) -> dict[str, Any]:
    """Turn the whole mix down together, so the balance between its parts stays."""
    peak = audio._peak(mix)
    if peak <= 1:
        return {}
    factor = 10 ** (-0.1 / 20) / peak
    mix *= np.float32(factor)
    return {
        "lowered_by_db": round(-20 * float(np.log10(factor)), 2),
        "note": "The sum was too loud, so the whole mix was turned down together.",
    }


# Layers


def layer_sounds(
    layers: list[Layer], output_name: str | None = None, output_folder: str | None = None
) -> dict[str, Any]:
    if not 2 <= len(layers) <= MAX_LAYERS:
        raise TelescopeError(f"List 2 to {MAX_LAYERS} layers.")

    def named(number: int, error: TelescopeError) -> TelescopeError:
        return TelescopeError(f"Layer {number} ({layers[number - 1].sound}): {error}")

    sources, rates, channels, read = [], [], 1, 0.0
    for number, layer in enumerate(layers, 1):
        try:
            sources.append(library.resolve(layer.sound))
            rate, count, length = _file_info(sources[-1])
            first = layer.operations[0] if layer.operations else None
            if isinstance(first, audio.Trim):  # only the kept part is read
                length = max(0, min(length, first.end or length) - first.start)
            read += length
        except TelescopeError as error:
            raise named(number, error) from error
        rates.append(rate)
        distance = any(isinstance(step, audio.Distance) for step in layer.operations)
        channels = max(channels, count, 2 if layer.pan or distance else 1)
    if read > MAX_LAYER_SECONDS:
        raise TelescopeError(
            f"The layers add up to {read:.0f} s, and the most is {MAX_LAYER_SECONDS} s. "
            "Trim the long ones with a trim operation."
        )
    rate = max(rates)
    folder = audio.resolve_output_folder(output_folder)
    name = audio.clean_name(output_name or f"{sources[0].stem}_layered")

    def build(index: int) -> np.ndarray:
        layer = layers[index]
        try:
            data, native = audio.load_edited(sources[index], layer.operations)
        except TelescopeError as error:
            raise named(index + 1, error) from error
        data = audio._pan(_convert(data, native, rate, channels), layer.pan)
        if layer.gain_db:
            data *= np.float32(10 ** (layer.gain_db / 20))
        return data

    # First find where everything goes. Short layers are kept, long ones are read again later.
    cache: dict[int, np.ndarray] = {}
    places = []
    for index, layer in enumerate(layers):
        data = build(index)
        loudest = loudest_sample(data, rate)
        anchor = {"start": 0, "peak": loudest, "end": data.shape[1]}[layer.align]
        places.append((round(layer.at * rate) - anchor, data.shape[1], loudest, audio._peak(data)))
        if sum(kept.nbytes for kept in cache.values()) + data.nbytes <= LAYER_CACHE_BYTES:
            cache[index] = data
        del data
    shift = max(0, -min(start for start, *_ in places))
    total = shift + max(start + length for start, length, *_ in places)
    if total > audio.MAX_EDIT_SECONDS * rate:
        raise TelescopeError(f"The result would be longer than {audio.MAX_EDIT_SECONDS} s.")

    mix = np.zeros((channels, total), dtype=np.float32)
    for index, (start, length, _, _) in enumerate(places):
        data = cache.pop(index) if index in cache else build(index)
        mix[:, start + shift : start + shift + length] += data
        del data
    lowered = _lower_if_too_loud(mix)
    saved = audio.save(mix, rate, sources[0], folder, name)
    report = []
    for layer, source, native, (start, length, loudest, peak) in zip(
        layers, sources, rates, places, strict=True
    ):
        entry = {
            "sound": layer.sound,
            "file": source.name,
            "starts_at": round((start + shift) / rate, 4),
            "peaks_at": round((start + shift + loudest) / rate, 4),
            "ends_at": round((start + shift + length) / rate, 4),
            "peak_db": audio.to_db(peak * 10 ** (-lowered.get("lowered_by_db", 0) / 20)),
        }
        if native != rate:
            entry["resampled_from_hz"] = native
        report.append(entry)
    result = {**saved, **lowered, "sample_rate": rate, "channels": channels, "layers": report}
    if shift:
        result["shifted_by_seconds"] = round(shift / rate, 4)
        result["shift_note"] = (
            "A layer had to start before 0 to line up, so every time moved later by this much."
        )
    return result


# Sequences

Movement = Literal["none", "alternate", "left_to_right", "right_to_left"]
Vary = Literal["off", "subtle", "medium"]
Rate = Annotated[float, Field(gt=0, le=1200)]


def schedule(
    count: int | None, duration: float | None, first: float | None, last: float | None
) -> np.ndarray:
    """Hit times in seconds. The rate, in hits per second, changes steadily from first to last."""
    if first is None:
        if count is None or duration is None:
            raise TelescopeError("Give a rate with duration or count, or give duration and count.")
        if last is not None:
            raise TelescopeError("end_rate needs a rate to start from.")
        return np.arange(count) * (duration / count)
    if (count is None) == (duration is None):
        raise TelescopeError("With a rate, give duration or count, and only one of them.")
    last = first if last is None else last
    if duration is None:
        duration = 2 * (count - 1) / (first + last) if count > 1 else 0.0
    else:
        hits = (first + last) / 2 * duration
        if hits > MAX_HITS:
            raise TelescopeError(f"That's {hits:.0f} hits, and the most is {MAX_HITS}.")
        count = max(1, int(np.ceil(hits - 1e-9)))
    if not duration:
        return np.zeros(count)
    numbers = np.arange(count, dtype=np.float64)
    curve = (last - first) / (2 * duration)
    return 2 * numbers / (first + np.sqrt(np.maximum(0, first**2 + 4 * curve * numbers)))


def _order(random: np.random.Generator, pool: int, count: int) -> list[int]:
    """Go through the whole pool in a random order, then again, never repeating back to back."""
    order: list[int] = []
    while len(order) < count:
        bag = [int(i) for i in random.permutation(pool)]
        if order and pool > 1 and bag[0] == order[-1]:
            swap = int(random.integers(1, pool))
            bag[0], bag[swap] = bag[swap], bag[0]
        order += bag
    return order[:count]


def build_sequence(
    sounds: list[int | str],
    duration: float | None = None,
    count: int | None = None,
    rate: float | None = None,
    end_rate: float | None = None,
    rate_unit: Literal["per_second", "per_minute"] = "per_minute",
    humanize: float = 0.3,
    vary: Vary = "off",
    movement: Movement = "none",
    width: float = 0.5,
    seed: int | None = None,
    output_name: str | None = None,
    output_folder: str | None = None,
) -> dict[str, Any]:
    if not 1 <= len(sounds) <= MAX_POOL:
        raise TelescopeError(f"List 1 to {MAX_POOL} sounds.")
    per_second = 60 if rate_unit == "per_minute" else 1
    times = schedule(
        count,
        duration,
        None if rate is None else rate / per_second,
        None if end_rate is None else end_rate / per_second,
    )
    if len(times) > MAX_HITS:
        raise TelescopeError(f"That's {len(times)} hits, and the most is {MAX_HITS}.")
    if times[-1] >= audio.MAX_EDIT_SECONDS:
        raise TelescopeError(f"The sequence would be longer than {audio.MAX_EDIT_SECONDS} s.")

    pool: list[tuple[int | str, Path, int, int]] = []
    seconds = 0.0
    for number, sound in enumerate(sounds, 1):
        try:
            source = library.resolve(sound)
            native, channels, length = _file_info(source)
            if length > audio.MAX_VARIATION_SECONDS:
                raise TelescopeError(
                    f"It's {length:.0f} s long, and a take can be up to "
                    f"{audio.MAX_VARIATION_SECONDS} s. Trim one hit out with edit_sound first."
                )
        except TelescopeError as error:
            raise TelescopeError(f"Sound {number} ({sound}): {error}") from error
        if all(source != entry[1] for entry in pool):
            pool.append((sound, source, native, channels))
            seconds += length
    if seconds > MAX_POOL_SECONDS:
        raise TelescopeError(f"The sounds add up to more than {MAX_POOL_SECONDS} s. Use fewer.")
    sample_rate = max(entry[2] for entry in pool)
    channels = max(2 if movement != "none" else 1, *(entry[3] for entry in pool))
    folder = audio.resolve_output_folder(output_folder)
    name = audio.clean_name(output_name or f"{pool[0][1].stem}_sequence")

    takes = []
    for sound, source, _, _ in pool:
        try:
            data, native = audio.load_edited(source, [])
            data = _convert(data, native, sample_rate, channels)
            if audio._peak(data) < 1e-5:
                raise TelescopeError("It's silent.")
        except TelescopeError as error:
            raise TelescopeError(f"Sound {sound}: {error}") from error
        takes.append(data)

    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1)[0])
    random = np.random.default_rng(seed)
    order = _order(random, len(takes), len(times))

    # With vary on, each take gets a few altered copies that are used in turn after the original.
    # Long takes get fewer altered copies, or none, so the call stays quick.
    extra = max(0, min(7, 64 // len(takes), int(MAX_VARIED_SECONDS // max(seconds, 1))))
    copies = 1 if vary == "off" else 1 + extra
    ready: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
    strength = audio.STRENGTHS["subtle" if vary == "off" else vary]

    def prepare(take: int, copy: int) -> tuple[np.ndarray, int]:
        """The take, or a variation of it, cut to a short lead-in, and where its attack is."""
        if (take, copy) not in ready:
            data = takes[take]
            if copy:
                own = np.random.default_rng([seed, take, copy])
                data, _ = audio.vary_copy(
                    data,
                    sample_rate,
                    own,
                    own.uniform(-1, 1),
                    max_pitch=strength[0],
                    max_volume=strength[1],
                    max_pan=0,
                    max_eq=strength[3],
                    max_stretch=strength[4],
                    max_envelope=strength[5],
                )
            attack = attack_sample(data, sample_rate)
            lead = min(attack, round(MAX_LEAD_SECONDS * sample_rate))
            if attack > lead:
                data = data[:, attack - lead :].copy()
                guard = min(round(0.002 * sample_rate), lead)
                data[:, :guard] *= np.linspace(0, 1, guard, dtype=np.float32)
            ready[take, copy] = data, lead
        return ready[take, copy]

    used = [0] * len(takes)
    hits = []
    for index, (moment, take) in enumerate(zip(times, order, strict=True)):
        data, lead = prepare(take, used[take] % copies)
        used[take] += 1
        gaps = np.diff(times[max(0, index - 1) : index + 2])
        interval = float(gaps.min()) if gaps.size else 0.0
        nudge = random.uniform(-1, 1) * humanize * min(0.08 * interval, 0.05)
        gain = float(random.uniform(-1, 1) * humanize * 4)
        if movement == "alternate":
            pan = width if index % 2 else -width
        elif movement == "none":
            pan = 0.0
        else:
            across = -width + 2 * width * index / max(1, len(times) - 1)
            pan = across if movement == "left_to_right" else -across
        onset = max(0, round((float(moment) + nudge) * sample_rate))
        hits.append((onset, lead, data, gain, pan, take))

    shift = max(0, max(lead - onset for onset, lead, *_ in hits))
    total = shift + max(onset - lead + data.shape[1] for onset, lead, data, *_ in hits)
    if duration is not None:
        total = max(total, shift + round(duration * sample_rate))
    if total > audio.MAX_EDIT_SECONDS * sample_rate:
        raise TelescopeError(f"The result would be longer than {audio.MAX_EDIT_SECONDS} s.")
    mix = np.zeros((channels, total), dtype=np.float32)
    report = []
    for onset, lead, data, gain, pan, take in hits:
        first = shift + onset - lead
        mix[:, first : first + data.shape[1]] += audio._pan(data, pan) * np.float32(
            10 ** (gain / 20)
        )
        hit: dict[str, Any] = {
            "at": round((shift + onset) / sample_rate, 4),
            "sound": pool[take][0],
        }
        if humanize:
            hit["gain_db"] = round(gain, 1)
        report.append(hit)
    lowered = _lower_if_too_loud(mix)
    saved = audio.save(mix, sample_rate, pool[0][1], folder, name)
    result = {**saved, **lowered, "seed": seed, "sample_rate": sample_rate, "hit_count": len(hits)}
    if shift:
        result["first_hit_at"] = report[0]["at"]
    if len(pool) == 1 and len(hits) > 1 and vary == "off":
        result["repeat_note"] = "There's one take, so every hit is the same. Set vary to subtle."
    if vary != "off" and not extra:
        result["vary_note"] = (
            f"vary was skipped, because the takes add up to more than {MAX_VARIED_SECONDS} s."
        )
    result["hits"] = report
    return result


# Fit to length

Method = Literal["auto", "stretch", "loop", "trim", "pad"]
Keep = Literal["auto", "start", "end", "peak"]


def _choose(data: np.ndarray, rate: int, length: int, seamless: bool) -> tuple[str, str]:
    have = data.shape[1]
    ratio = length / have
    if seamless:
        return "loop", "A seamless loop was asked for."
    if ratio <= 1:
        if ratio >= 0.85 and have <= MAX_STRETCH_SECONDS * rate:
            return "stretch", "The length is within 15% of the target, so nothing was cut off."
        return "trim", "The target is much shorter than the sound, so it was cut with a fade."
    steady = looping.is_steady(data, rate)
    if have >= 2 * rate and (steady or have >= 20 * rate):
        kind = "steady" if steady else "long"
        return "loop", f"The sound is {kind}, like an ambience, so it was extended with joins."
    if ratio <= 1.5:
        return "stretch", "It's a short event, and the target is no more than 1.5 times as long."
    return "pad", "It's a short event, which would sound wrong looped or stretched this far."


def fit_to_length(
    sound: int | str,
    seconds: float,
    method: Method = "auto",
    keep: Keep = "auto",
    fade_seconds: float | None = None,
    seamless_loop: bool = False,
    crossfade_seconds: float | None = None,
    start: float = 0,
    end: float | None = None,
    output_name: str | None = None,
    output_folder: str | None = None,
) -> dict[str, Any]:
    source = library.resolve(sound)
    folder = audio.resolve_output_folder(output_folder)
    name = audio.clean_name(output_name or f"{source.stem}_{seconds:g}s")
    if seamless_loop and method not in ("auto", "loop"):
        raise TelescopeError("seamless_loop only works with method auto or loop.")
    data, rate = audio.load(source, start, end, audio.MAX_EDIT_SECONDS)
    length = round(seconds * rate)
    have = data.shape[1]
    if length < 1:
        raise TelescopeError("seconds is too short to hold any audio.")
    why = "You asked for it."
    if method == "auto":
        method, why = _choose(data, rate, length, seamless_loop)

    details: dict[str, Any] = {}
    if method == "pad" and keep == "peak":
        raise TelescopeError("Padding keeps the whole sound. Set keep to start or end.")
    if method == "trim" and keep == "auto":
        # Keep whichever end still holds the loudest moment, which for a riser is its hit.
        loudest = loudest_sample(data, rate)
        keep = "start" if loudest < 0.9 * length else "end" if loudest >= have - length else "peak"
    elif method == "pad" and keep == "auto":
        keep = "end" if loudest_sample(data, rate) > 0.67 * have else "start"
    if method == "stretch":
        if not 1 / MAX_STRETCH <= length / have <= MAX_STRETCH:
            raise TelescopeError(
                f"Stretching works from {have / rate / MAX_STRETCH:.2f} to "
                f"{have / rate * MAX_STRETCH:.2f} s for this sound. Use loop, trim or pad."
            )
        if max(have, length) > MAX_STRETCH_SECONDS * rate:
            raise TelescopeError(
                f"Stretching handles up to {MAX_STRETCH_SECONDS} s. Use loop or trim."
            )
        data = dsp.stretch(data, rate, length)
    elif method == "loop":
        data, details = looping.extend(data, rate, length, seamless_loop, crossfade_seconds)
        details["seamless"] = seamless_loop
    elif method == "trim":
        if length > have:
            raise TelescopeError(
                f"The sound is only {have / rate:.3f} s long, so it can't be trimmed to "
                f"{seconds:g} s. Use loop, stretch or pad."
            )
        first = {"start": 0, "end": have - length}.get(keep)
        if first is None:  # most of what's kept leads up to the loudest moment
            first = max(0, min(have - length, loudest_sample(data, rate) - 3 * length // 4))
        data = data[:, first : first + length].copy()
        fade = min(0.5, seconds / 10) if fade_seconds is None else fade_seconds
        frames = min(length, round(fade * rate))
        if frames and first + length < have:
            data[:, -frames:] *= audio._fade(frames)[::-1]
        if frames and first > 0:
            data[:, :frames] *= audio._fade(frames)
        details = {"kept": keep, "fade_seconds": round(frames / rate, 4)}
    else:
        if length < have:
            raise TelescopeError("Padding only makes a sound longer. Use trim or stretch.")
        guard = min(round(audio.CLICK_GUARD_SECONDS * rate), have)
        quiet = np.zeros((data.shape[0], length - have), dtype=np.float32)
        if quiet.shape[1] and keep == "start":
            data[:, have - guard :] *= np.linspace(1, 0, guard, dtype=np.float32)
            data = np.concatenate([data, quiet], axis=1)
        elif quiet.shape[1]:
            data[:, :guard] *= np.linspace(0, 1, guard, dtype=np.float32)
            data = np.concatenate([quiet, data], axis=1)
        details = {"sound_at": keep, "silence_seconds": round((length - have) / rate, 3)}
    saved = audio.save(data, rate, source, folder, name)
    return {
        "source": str(source),
        **saved,
        "samples": int(data.shape[1]),
        "sample_rate": rate,
        "source_seconds": round(have / rate, 3),
        "method": method,
        "why": why,
        **details,
    }
