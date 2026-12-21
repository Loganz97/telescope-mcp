"""Signal processing: tone shaping, room reverb, resampling and time stretching.

Audio is always a float32 array shaped (channels, samples). Everything here is written for this
project on top of NumPy and SciPy, so it can be reused under the MIT license.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from fractions import Fraction
from typing import Literal

import numpy as np
from scipy import signal
from scipy.ndimage import uniform_filter1d

# Filters


def tone(
    kind: Literal["lowpass", "highpass", "low_shelf", "high_shelf", "peak"],
    frequency: float,
    rate: int,
    gain_db: float = 0.0,
    q: float = 0.7071,
) -> np.ndarray:
    """Second-order filter section, from Robert Bristow-Johnson's Audio EQ Cookbook."""
    frequency = min(frequency, rate * 0.45)
    omega = 2 * np.pi * frequency / rate
    cos, alpha = np.cos(omega), np.sin(omega) / (2 * q)
    gain = 10 ** (gain_db / 40)
    if kind == "lowpass":
        b = [(1 - cos) / 2, 1 - cos, (1 - cos) / 2]
        a = [1 + alpha, -2 * cos, 1 - alpha]
    elif kind == "highpass":
        b = [(1 + cos) / 2, -(1 + cos), (1 + cos) / 2]
        a = [1 + alpha, -2 * cos, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * gain, -2 * cos, 1 - alpha * gain]
        a = [1 + alpha / gain, -2 * cos, 1 - alpha / gain]
    else:
        sign = 1 if kind == "low_shelf" else -1
        slope = 2 * np.sqrt(gain) * alpha
        up, down = gain + 1, gain - 1
        b = [
            gain * (up - sign * down * cos + slope),
            sign * 2 * gain * (down - sign * up * cos),
            gain * (up - sign * down * cos - slope),
        ]
        a = [
            up + sign * down * cos + slope,
            sign * -2 * (down + sign * up * cos),
            up + sign * down * cos - slope,
        ]
    return np.array([*b, *a]) / a[0]


def apply_filters(audio: np.ndarray, *sections: np.ndarray) -> np.ndarray:
    # One channel at a time, because the filters need double precision and files can be long.
    out = np.empty_like(audio, dtype=np.float32)
    for channel, samples in enumerate(audio):
        out[channel] = signal.sosfilt(np.array(sections), samples)
    return out


# Room


def room_impulse(rate: int, size: float, seed: int = 20) -> np.ndarray:
    """A synthetic stereo room: a few early reflections, then a tail that darkens as it decays.

    Size runs from 0 (a small room, about 0.6 s) to 1 (a large hall, about 5 s). Bigger rooms are
    also louder, because less of the sound is absorbed.
    """
    random = np.random.default_rng(seed)
    decay = 0.6 * 8**size  # seconds to fall by 60 dB
    count = round(decay * 1.1 * rate)
    time = np.arange(count) / rate
    predelay = 0.004 + 0.02 * size
    impulse = np.zeros((2, count))
    # High frequencies die away sooner in air and soft surfaces, so each band gets its own decay.
    edges = [120, 500, 2000, 6000, min(16000, rate * 0.45)]
    shares = [1.0, 0.85, 0.6, 0.35]
    for low, high, share in zip(edges, edges[1:], shares, strict=False):
        if high <= low:
            break
        band = signal.butter(2, [low, high], "bandpass", fs=rate, output="sos")
        noise = signal.sosfilt(band, random.standard_normal((2, count)), axis=1)
        impulse += noise * 10 ** (-3 * time / (decay * share))
    impulse *= np.clip((time - predelay) / 0.01, 0, 1)
    impulse /= np.sqrt(np.sum(impulse**2, axis=1, keepdims=True))
    for channel in impulse:
        for delay in random.uniform(predelay, predelay + 0.012 + 0.05 * size, 7):
            channel[min(count - 1, round(delay * rate))] += random.choice([-0.12, 0.12])
    impulse *= 10 ** ((5.5 * size - 5) / 20) / np.sqrt(np.sum(impulse**2, axis=1, keepdims=True))
    return impulse.astype(np.float32)


def add_room(audio: np.ndarray, rate: int, size: float) -> np.ndarray:
    """The reverb alone, longer than the input by the length of the room's tail."""
    impulse = room_impulse(rate, size)
    source = np.repeat(audio.mean(axis=0, keepdims=True), 2, axis=0) * 0.5 + audio * 0.5
    return signal.oaconvolve(source, impulse, axes=1).astype(np.float32)


# Speed, pitch and length


def resample(audio: np.ndarray, factor: float) -> np.ndarray:
    """Play faster (factor above 1) or slower, like tape: pitch and length change together."""
    ratio = Fraction(factor).limit_denominator(400)
    if ratio == 1:
        return audio
    return signal.resample_poly(
        audio, ratio.denominator, ratio.numerator, axis=1, window=("kaiser", 8.6)
    ).astype(np.float32)


def rate_filter(up: int, down: int) -> np.ndarray:
    """The low-pass for converting a sample rate by up/down, much sharper than resample()'s.

    It's flat up to 90.7% of the lower rate's Nyquist frequency (20 kHz at 44.1 kHz). It's at
    least 90 dB down from 109.3% of that frequency up, so whatever does fold back or image lands
    above the flat range: above 20 kHz at 44.1 kHz and higher rates.
    """
    widest = max(up, down)
    taps, beta = signal.kaiserord(100, 2 * 0.093 / widest)
    return signal.firwin(taps | 1, 1 / widest, window=("kaiser", beta))


def convert_rate(blocks: Iterable[np.ndarray], rate: int, new_rate: int) -> Iterator[np.ndarray]:
    """Change the sample rate of a sound that arrives in blocks, holding about a second of it.

    The joined output is the same as converting the whole sound at once.
    """
    if rate == new_rate:
        yield from blocks
        return
    ratio = Fraction(new_rate, rate)
    up, down = ratio.numerator, ratio.denominator
    taps = rate_filter(up, down)
    # Each piece is filtered with this much of its neighbors, a whole number of output periods.
    context = ((len(taps) // 2) // up // down + 1) * down
    step = (rate // down + 1) * down
    held: np.ndarray | None = None
    before = 0  # samples at the start of `held` that have already been output

    def piece(length: int | None) -> np.ndarray:
        end = held.shape[1] if length is None else before + length + context
        out = signal.resample_poly(held[:, :end], up, down, axis=1, window=taps)
        start = before * up // down
        stop = None if length is None else start + length * up // down
        return out[:, start:stop].astype(np.float32)

    for block in blocks:
        held = block if held is None else np.concatenate([held, block], axis=1)
        while held.shape[1] - before >= step + context:
            yield piece(step)
            keep = before + step - context
            before = context if keep >= 0 else before + step
            held = held[:, max(0, keep) :]
    if held is not None and held.shape[1] > before:
        yield piece(None)


def _fft_size(rate: int, seconds: float) -> int:
    return 2 ** round(np.log2(rate * seconds))


def _restore_formants(audio: np.ndarray, rate: int, ratio: float) -> np.ndarray:
    """Move the broad shape of the spectrum back to where it was before a pitch change."""
    size = _fft_size(rate, 0.043)
    padded = np.pad(audio, ((0, 0), (0, max(0, size - audio.shape[1]))))
    _, _, spectrum = signal.stft(padded, nperseg=size, noverlap=size * 3 // 4)
    level = np.log(np.sqrt(np.sum(np.abs(spectrum) ** 2, axis=0)) + 1e-7)
    width = max(3, round(400 / (rate / size)))
    shape = uniform_filter1d(uniform_filter1d(level, width, axis=0), width, axis=0)
    bins = np.arange(shape.shape[0])
    wanted = np.minimum(bins * ratio, bins[-1])
    low = np.floor(wanted).astype(int)
    high = np.minimum(low + 1, bins[-1])
    share = (wanted - low)[:, None]
    moved = shape[low] * (1 - share) + shape[high] * share
    gain = np.exp(np.clip(moved - shape, -2.0, 2.0))
    _, out = signal.istft(spectrum * gain, nperseg=size, noverlap=size * 3 // 4)
    return np.pad(out, ((0, 0), (0, max(0, audio.shape[1] - out.shape[1]))))[
        :, : audio.shape[1]
    ].astype(np.float32)


def stretch(audio: np.ndarray, rate: int, length: int) -> np.ndarray:
    """Change the length without changing the pitch.

    The original samples are copied as they are, apart from a few short crossfades that repeat or
    skip a sliver of sound. Each splice is placed where the two sides differ least, which is a
    quiet moment or a point where the waveforms line up, so hits come through untouched. This is
    the time-domain family of methods that began with WSOLA (Verhelst and Roelands, 1993).
    """
    total = audio.shape[1]
    change = length - total
    if abs(change) <= 2 or total < 64:
        return np.pad(audio, ((0, 0), (0, max(0, change))))[:, :length]
    usual = 0.025 * rate  # long enough to hold one cycle of a low bass note
    count = max(1, round(abs(change) / usual))
    interval = length / count
    fade = int(max(8, min(0.02 * rate, interval / 2, total / 4)))
    out = np.empty((audio.shape[0], length), dtype=np.float32)
    written, offset, left = 0, 0, change  # source position = output position - offset
    for index in range(count):
        remaining = count - index
        target = left / remaining
        spread = 0 if remaining == 1 else 0.5 * abs(target)
        middle = (index + 0.5) * interval
        places = np.linspace(middle - 0.4 * interval, middle + 0.4 * interval, 24)
        best = None
        for place in places.astype(int):
            start = max(place, written) - offset
            jumps = (round(target - spread), round(target + spread))
            found = _best_jump(audio, start, jumps, fade)
            if found and (best is None or found[0] < best[0]):
                best = (*found, start)
        if best is None:
            continue
        _, jump, start = best
        until = start + offset
        out[:, written:until] = audio[:, written - offset : start]
        before = audio[:, start : start + fade]
        after = audio[:, start - jump : start - jump + fade]
        out[:, until : until + fade] = _crossfade(before, after)
        written = until + fade
        offset += jump
        left -= jump
    rest = audio[:, written - offset : length - offset]
    out[:, written : written + rest.shape[1]] = rest
    out[:, written + rest.shape[1] :] = 0
    return out


def _best_jump(
    audio: np.ndarray, start: int, jumps: tuple[int, int], fade: int
) -> tuple[float, int] | None:
    """How far to jump from here so the crossfade changes the sound least, and at what cost."""
    low, high = jumps
    first = max(0, start - high)
    last = min(audio.shape[1] - fade, start - low)
    if start < 0 or start + fade > audio.shape[1] or first > last:
        return None
    here = audio[:, start : start + fade]
    there = audio[:, first : last + fade]
    match = sum(
        signal.correlate(b, a, "valid", method="auto") for a, b in zip(here, there, strict=True)
    )
    power = np.concatenate([[0.0], np.cumsum(np.sum(there.astype(np.float64) ** 2, axis=0))])
    difference = float(np.sum(here**2)) + power[fade:] - power[:-fade] - 2 * match
    place = int(np.argmin(difference))
    return float(difference[place]), start - (first + place)


def _crossfade(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Blend two pieces at a steady level, whether or not their waveforms line up."""
    energy = np.sqrt(float(np.sum(before**2)) * float(np.sum(after**2)))
    likeness = np.clip(float(np.sum(before * after)) / energy, 0, 1) if energy > 1e-9 else 1.0
    rise = np.linspace(0, 1, before.shape[1], dtype=np.float32)
    fall = 1 - rise
    level = np.sqrt(rise**2 + fall**2 + 2 * likeness * rise * fall)
    return ((before * fall + after * rise) / level).astype(np.float32)


def shift(
    audio: np.ndarray, rate: int, semitones: float, length_factor: float, formants: bool = False
) -> np.ndarray:
    """Change pitch and length independently.

    The pitch comes from resampling, which adds no artifacts. Only the leftover difference in
    length needs stretching.
    """
    ratio = 2 ** (semitones / 12)
    length = max(1, round(audio.shape[1] * length_factor))
    out = resample(audio, ratio)
    if formants and semitones:
        out = _restore_formants(out, rate, ratio)
    return stretch(out, rate, length)
