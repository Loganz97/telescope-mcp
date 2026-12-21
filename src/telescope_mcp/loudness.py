"""Integrated loudness as defined by ITU-R BS.1770-4, on NumPy arrays. No file access.

The signal is K-weighted (a high shelf, then a high-pass), its mean square is taken over 400 ms
blocks that overlap by 75%, blocks below -70 LUFS are dropped, then blocks more than 10 LU below
the average of the rest, and what's left is averaged (BS.1770-4, Annex 1). EBU Tech 3341 gives the
test signals. The recommendation only tabulates filter coefficients for 48 kHz and asks for the
same response at other rates, so they're derived here from the analog filters behind that table,
using the parameters published with libebur128 (MIT).

A sound shorter than one 400 ms block has no defined loudness in the standard. Here it's treated
as one block: the sound followed by silence up to 400 ms. A click therefore measures the same
whether or not the file has silence after it, and short sounds read quieter than their level while
they play, which is roughly how they're heard.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def k_weighting(rate: int) -> np.ndarray:
    """The two K-weighting stages as second-order sections for this sample rate."""
    k = np.tan(np.pi * 1681.974450955533 / rate)
    q = 0.7071752369554196
    high = 10 ** (3.999843853973347 / 20)
    band = high**0.4996667741545416
    scale = 1 + k / q + k * k
    shelf = [
        (high + band * k / q + k * k) / scale,
        2 * (k * k - high) / scale,
        (high - band * k / q + k * k) / scale,
        1.0,
        2 * (k * k - 1) / scale,
        (1 - k / q + k * k) / scale,
    ]
    k = np.tan(np.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    scale = 1 + k / q + k * k
    highpass = [1.0, -2.0, 1.0, 1.0, 2 * (k * k - 1) / scale, (1 - k / q + k * k) / scale]
    return np.array([shelf, highpass])


def _weights(channels: int) -> np.ndarray:
    """Surround channels count 1.41 times and the LFE not at all, in WAV channel order."""
    if channels == 6:
        return np.array([1, 1, 1, 0, 1.41, 1.41])
    if channels == 5:
        return np.array([1, 1, 1, 1.41, 1.41])
    return np.ones(channels)


def _lufs(power: float) -> float:
    return -0.691 + 10 * float(np.log10(power))


class Meter:
    """Feed it a sound in blocks of any size, shaped (channels, samples), then ask for lufs()."""

    def __init__(self, rate: int, channels: int):
        self._sections = k_weighting(rate)
        self._state = np.zeros((2, channels, 2))
        self._weights = _weights(channels)
        self._hop = round(rate / 10)
        self._rest = np.zeros(0)
        self._energies: list[np.ndarray] = []  # weighted energy of each 100 ms

    def add(self, block: np.ndarray) -> None:
        if not block.shape[1]:
            return
        weighted, self._state = signal.sosfilt(self._sections, block, axis=1, zi=self._state)
        power = np.concatenate([self._rest, self._weights @ (weighted**2)])
        whole = power.size // self._hop * self._hop
        self._energies.append(power[:whole].reshape(-1, self._hop).sum(axis=1))
        self._rest = power[whole:]

    def blocks(self) -> np.ndarray:
        """The weighted mean square of every 400 ms gating block."""
        energies = np.concatenate([np.zeros(0), *self._energies])
        if energies.size < 4:
            return np.array([(energies.sum() + self._rest.sum()) / (4 * self._hop)])
        total = np.concatenate([[0.0], np.cumsum(energies)])
        return np.maximum(total[4:] - total[:-4], 0) / (4 * self._hop)

    def lufs(self) -> float | None:
        """Integrated loudness, or None if nothing is louder than the -70 LUFS silence gate."""
        return gated(self.blocks())


def gated(blocks: np.ndarray, gain_db: float = 0.0) -> float | None:
    """Integrated loudness from gating blocks, as it would be after a change of level.

    This isn't quite the loudness plus the gain, because quiet blocks cross the silence gate.
    """
    blocks = blocks * 10 ** (gain_db / 10)
    blocks = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if not blocks.size:
        return None
    return _lufs(blocks[blocks > blocks.mean() / 10].mean())


def integrated(audio: np.ndarray, rate: int) -> float | None:
    meter = Meter(rate, audio.shape[0])
    meter.add(audio)
    return meter.lufs()
