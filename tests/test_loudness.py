"""Test signals from ITU-R BS.1770-4 and EBU Tech 3341 (2023), table 1."""

import numpy as np
import pytest

from telescope_mcp import loudness


def sine(rate, parts, frequency=1000.0, channels=2):
    """Parts are (seconds, peak level in dBFS)."""
    level = np.concatenate([np.full(round(s * rate), 10 ** (db / 20)) for s, db in parts])
    wave = level * np.sin(2 * np.pi * frequency * np.arange(level.size) / rate)
    return np.tile(wave.astype(np.float32), (channels, 1))


def test_48k_filters_are_the_tabulated_ones():
    shelf, highpass = loudness.k_weighting(48000)
    assert shelf == pytest.approx(
        [1.53512485958697, -2.69169618940638, 1.19839281085285,
         1, -1.69065929318241, 0.73248077421585], abs=1e-9,
    )  # fmt: skip
    assert highpass == pytest.approx([1, -2, 1, 1, -1.99004745483398, 0.99007225036621], abs=1e-9)


def test_full_scale_sine_in_one_channel():
    audio = sine(48000, [(5, 0)], frequency=997, channels=1)
    stereo = np.concatenate([audio, np.zeros_like(audio)])
    for signal in (audio, stereo):
        assert loudness.integrated(signal, 48000) == pytest.approx(-3.01, abs=0.1)


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
@pytest.mark.parametrize(
    "parts, expected",
    [
        ([(20, -23)], -23),
        ([(20, -33)], -33),
        ([(10, -36), (60, -23), (10, -36)], -23),
        ([(10, -72), (10, -36), (60, -23), (10, -36), (10, -72)], -23),
        ([(20, -26), (20.1, -20), (20, -26)], -23),
    ],
)
def test_tech_3341(rate, parts, expected):
    assert loudness.integrated(sine(rate, parts), rate) == pytest.approx(expected, abs=0.1)


def test_short_sounds_and_silence():
    click = sine(48000, [(0.1, -10)])
    padded = np.pad(click, ((0, 0), (0, 48000)))
    short = loudness.integrated(click, 48000)
    assert short == pytest.approx(-10 - 6, abs=0.3)  # a quarter of the 400 ms block is sound
    assert loudness.integrated(padded[:, : round(0.4 * 48000)], 48000) == pytest.approx(
        short, abs=0.01
    )
    assert loudness.integrated(np.zeros((2, 1000), np.float32), 48000) is None


def test_block_size_does_not_change_the_result():
    audio = sine(44100, [(1.03, -30), (2, -12)])
    meter = loudness.Meter(44100, 2)
    for start in range(0, audio.shape[1], 1234):
        meter.add(audio[:, start : start + 1234])
    assert meter.lufs() == pytest.approx(loudness.integrated(audio, 44100))


def test_a_level_change_can_move_quiet_parts_across_the_silence_gate():
    audio = sine(48000, [(2, -20), (8, -66)])
    meter = loudness.Meter(48000, 2)
    meter.add(audio)
    for gain in (-12, 12):
        moved = loudness.integrated(audio * 10 ** (gain / 20), 48000)
        assert loudness.gated(meter.blocks(), gain) == pytest.approx(moved, abs=0.01)
