"""Make a recording longer, or loopable, by jumping between places that sound alike.

Audio is a float32 array shaped (channels, samples). No file access. The source is copied as it is,
apart from a crossfade at each join. Joins are chosen where the level and the balance of low and
high frequencies match on both sides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import TelescopeError, dsp

HOP_SECONDS = 0.05
BANDS = 10
CANDIDATES = 400  # places tried on each side of a join
CHOICES = 6  # different joins used in turn, so a long result doesn't repeat one of them
ALIGN_SECONDS = 0.01


@dataclass
class _Profile:
    hop: int
    bands: np.ndarray  # (frames, BANDS) in dB
    energy: np.ndarray  # running total of each frame's mean square
    first: int  # the usable part, in frames, without the recording's own fades
    last: int

    def level(self, start: np.ndarray, width: int) -> np.ndarray:
        """Mean square over width frames from each start."""
        return (self.energy[start + width] - self.energy[start]) / width


def _decibels(power: np.ndarray) -> np.ndarray:
    return 10 * np.log10(power + 1e-12)


def _profile(audio: np.ndarray, rate: int) -> _Profile:
    hop = max(1, round(HOP_SECONDS * rate))
    frames = audio.shape[1] // hop
    edges = np.geomspace(60, min(20000, rate / 2), BANDS + 1) * hop / rate
    edges = np.maximum(np.round(edges).astype(int), np.arange(BANDS + 1) + 1)
    edges = np.minimum(edges, hop // 2 + 1)
    window = np.hanning(hop).astype(np.float32)
    bands = np.empty((frames, BANDS))
    power = np.empty(frames)
    for first in range(0, frames, 200):
        last = min(frames, first + 200)
        block = audio[:, first * hop : last * hop].reshape(audio.shape[0], -1, hop)
        power[first:last] = np.mean(block.astype(np.float64) ** 2, axis=(0, 2))
        spectrum = np.mean(np.abs(np.fft.rfft(block * window, axis=2)) ** 2, axis=0)
        total = np.concatenate([np.zeros((last - first, 1)), np.cumsum(spectrum, axis=1)], axis=1)
        bands[first:last] = _decibels(total[:, edges[1:]] - total[:, edges[:-1]])
    energy = np.concatenate([[0.0], np.cumsum(power)])

    # Leave out a fade at either end, but never more than 10% of the recording.
    start, stop = 0, frames
    smooth = min(frames, 10)
    if frames > 40:
        level = _decibels((energy[smooth:] - energy[:-smooth]) / smooth)
        loud = np.flatnonzero(level > np.median(level) - 4)
        if loud.size:
            start = min(int(loud[0]), frames // 10)
            stop = max(int(loud[-1]) + smooth, frames - frames // 10)
    return _Profile(hop, bands, energy, start, stop)


def _costs(profile: _Profile, exits: np.ndarray, entries: np.ndarray, width: int) -> np.ndarray:
    """How audible a join from each exit to each entry would be. Frames on both sides."""
    before = profile.level(exits - width, width)
    leaving = profile.level(exits, width)
    arriving = profile.level(entries, width)
    after = profile.level(entries + width, width)
    around = (before[:, None] + after[None, :]) / 2
    inside = (leaving[:, None] + arriving[None, :]) / 2
    step = np.abs(_decibels(inside) - _decibels(around))
    sides = np.abs(_decibels(before)[:, None] - _decibels(after)[None, :])
    steps = np.linspace(0, width - 1, min(width, 8)).round().astype(int)
    tone = sum(
        np.mean(
            np.abs(profile.bands[exits + i][:, None, :] - profile.bands[entries + i][None, :, :]),
            axis=2,
        )
        for i in steps
    ) / len(steps)
    return 4 * step + 2 * sides + tone


def _spread(low: int, high: int) -> np.ndarray:
    return np.unique(np.linspace(low, high, min(CANDIDATES, high - low + 1)).round().astype(int))


def _joins(profile: _Profile, width: int) -> list[tuple[int, int]]:
    """The best few (exit, entry) places, in samples."""
    core = profile.last - profile.first
    entries = _spread(profile.first, profile.first + round(core * 0.35))
    exits = _spread(profile.first + round(core * 0.65), profile.last - width)
    entries = entries[entries + 2 * width <= profile.last]
    costs = _costs(profile, exits, entries, width)
    chosen: list[tuple[int, int]] = []
    limit = None
    for flat in np.argsort(costs, axis=None):
        row, column = np.unravel_index(flat, costs.shape)
        exit_, entry = int(exits[row]), int(entries[column])
        limit = costs[row, column] * 1.5 + 0.5 if limit is None else limit
        if costs[row, column] > limit or len(chosen) == CHOICES:
            break
        if all(abs(exit_ - e) >= width or abs(entry - b) >= width for e, b in chosen):
            chosen.append((exit_, entry))
    return [(e * profile.hop, b * profile.hop) for e, b in chosen]


def _align(audio: np.ndarray, rate: int, exit_: int, entry: int, fade: int) -> int:
    """Nudge the entry by a few milliseconds so low waveforms line up across the join."""
    nudge = round(ALIGN_SECONDS * rate)
    length = min(fade, round(0.2 * rate))
    jump = exit_ - entry
    found = dsp._best_jump(audio, exit_, (jump - nudge, jump + nudge), length)
    if found is None:
        return entry
    better = exit_ - found[1]
    return better if 0 <= better <= audio.shape[1] - fade else entry


def _path(
    joins: list[tuple[int, int]], start: int, length: int, stop: int, fade: int
) -> tuple[list[tuple[int, int, int]], int]:
    """The jumps needed to make length samples from start, and where the last piece begins."""
    position, left, turn = start, length, 0
    jumps: list[tuple[int, int, int]] = []
    while position + left > stop:
        options = joins[turn % len(joins) :] + joins[: turn % len(joins)]
        found = next((pair for pair in options if pair[0] > position), None)
        if found is None:
            raise TelescopeError("There's no usable join in this sound. Use a longer region.")
        exit_, entry = found
        jumps.append((position, exit_, entry))
        left -= exit_ - position + fade
        position = entry + fade
        turn += 1
    return jumps, position


def pieces(
    audio: np.ndarray,
    rate: int,
    length: int,
    seamless: bool = False,
    crossfade_seconds: float | None = None,
) -> tuple[list[np.ndarray], dict]:
    """The stretches that, played one after the other, make the longer recording.

    Most of them are views of audio and the joins are reused, so a result hours long takes little
    memory beyond the source. A seamless result is length plus one crossfade long, and extend()
    folds that end into the start.
    """
    profile = _profile(audio, rate)
    hop = profile.hop
    core = profile.last - profile.first
    seconds = crossfade_seconds or min(1.0, max(0.1, core * hop / rate / 8))
    # Whole frames, and no more than the sound and the result have room for.
    width = max(1, min(round(seconds / HOP_SECONDS), core // 8, length // (4 * hop)))
    fade = width * hop
    if core < 16 or length < 4 * fade:
        raise TelescopeError("Looping needs at least 0.8 s of sound and a result of 0.2 s or more.")
    total = length + fade if seamless else length
    start, stop = profile.first * hop, profile.last * hop
    needs_jumps = start + total > stop
    joins = _joins(profile, width) if needs_jumps else []
    joins = [(e, _align(audio, rate, e, b, fade)) for e, b in joins]

    if seamless:
        # The end of the result crossfades into its beginning, so pick a beginning that matches
        # wherever the path ends up.
        high = profile.first + round(core * 0.35)
        if not needs_jumps:
            high = (stop - total) // hop
        best = None
        for head in _spread(profile.first, max(profile.first, high)):
            jumps, position = _path(joins, int(head) * hop, total, stop, fade)
            left = total - sum(e - p + fade for p, e, _ in jumps)
            tail = (position + left - fade) // hop
            if tail - width < 0 or tail + width > profile.last or head + 2 * width > profile.last:
                continue
            cost = float(_costs(profile, np.array([tail]), np.array([head]), width)[0, 0])
            cost += 100 * (left < fade)  # keep the closing crossfade inside one piece
            if best is None or cost < best[0]:
                best = (cost, int(head) * hop)
        if best is not None:
            start = best[1]

    jumps, position = _path(joins, start, total, stop, fade)
    written, places, parts = 0, [], []
    mixed: dict[tuple[int, int], tuple[np.ndarray, dict]] = {}
    for begin, exit_, entry in jumps:
        parts.append(audio[:, begin:exit_])
        written += exit_ - begin
        if (exit_, entry) not in mixed:
            old, new = audio[:, exit_ : exit_ + fade], audio[:, entry : entry + fade]
            mixed[exit_, entry] = dsp._crossfade(old, new), _describe(0, rate, old, new)
        join, place = mixed[exit_, entry]
        parts.append(join)
        places.append({**place, "at": round(written / rate, 3)})
        written += fade
    parts.append(audio[:, position : position + total - written])

    if not seamless and start:
        guard = min(round(0.005 * rate), length, parts[0].shape[1])
        head = parts[0][:, :guard] * np.linspace(0, 1, guard, dtype=np.float32)
        parts[:1] = [head, parts[0][:, guard:]]
    report: dict = {"crossfade_seconds": round(fade / rate, 3), "join_count": len(places)}
    report["joins"] = places[:40]
    _warn(report, places)
    return parts, report


def _warn(report: dict, places: list[dict]) -> None:
    worst = max((p["level_difference_db"] for p in places), default=0)
    if worst > 3:
        report["warning"] = (
            f"The level changes by up to {worst} dB across a join, because the sound isn't steady. "
            "Listen to the joins, or pick a steadier region with start and end."
        )


def extend(
    audio: np.ndarray,
    rate: int,
    length: int,
    seamless: bool = False,
    crossfade_seconds: float | None = None,
) -> tuple[np.ndarray, dict]:
    """A recording of exactly length samples made from audio. Seamless ends flow into the start."""
    parts, report = pieces(audio, rate, length, seamless, crossfade_seconds)
    out = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    if seamless:
        fade = out.shape[1] - length
        head, tail = out[:, :fade].copy(), out[:, length:].copy()
        out[:, :fade] = dsp._crossfade(tail, head)
        report["loop_seam"] = _describe(0, rate, tail, head)
        out = out[:, :length]
        report.pop("warning", None)
        _warn(report, report["joins"] + [report["loop_seam"]])
    return out, report


def _describe(at: int, rate: int, old: np.ndarray, new: np.ndarray) -> dict:
    levels = [float(_decibels(np.mean(piece.astype(np.float64) ** 2))) for piece in (old, new)]
    return {"at": round(at / rate, 3), "level_difference_db": round(abs(levels[0] - levels[1]), 1)}


def is_steady(audio: np.ndarray, rate: int) -> bool:
    """Whether the level holds about the same throughout, as an ambience does and a hit doesn't."""
    window = max(1, round(rate / 2))
    count = audio.shape[1] // window
    if count < 4:
        return False
    levels = [
        float(np.mean(audio[:, i * window : (i + 1) * window].astype(np.float64) ** 2))
        for i in range(count)
    ]
    low, high = np.percentile(_decibels(np.array(levels)), [10, 90])
    return bool(high - low < 8)
