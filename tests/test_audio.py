import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import RATE, read_wav, tone, write_wav
from pydantic import TypeAdapter, ValidationError

from telescope_mcp import TelescopeError, audio, dsp, library, metadata
from telescope_mcp.metadata import read_info

OPERATIONS = TypeAdapter(list[audio.Operation])


@pytest.fixture
def add(tmp_path, sounds):
    def add(samples, name="test"):
        path = write_wav(sounds / f"{name}.wav", samples)
        library.index_library()
        return str(path)

    return add


def run(sound, *steps, **kwargs):
    result = audio.edit(sound, OPERATIONS.validate_python(list(steps)), **kwargs)
    return read_wav(result["path"])[0], result


def pitch_of(samples):
    spectrum = np.abs(np.fft.rfft(samples[0] * np.hanning(samples.shape[1])))
    return np.argmax(spectrum) * RATE / samples.shape[1]


def test_original_is_untouched_and_exports_never_overwrite(sounds):
    source = next(sounds.rglob("*Abyss*"))
    before = source.read_bytes()
    _, first = run(str(source), {"type": "reverse"})
    _, second = run(str(source), {"type": "reverse"})
    assert source.read_bytes() == before
    assert first["path"] != second["path"]
    assert not list(Path(first["path"]).parent.glob(".*"))


def test_edited_copy_keeps_metadata_and_can_be_edited_again(sounds):
    _, result = run(str(next(sounds.rglob("*Abyss*"))), {"type": "normalize"})
    info = read_info(Path(result["path"]))
    assert (info.title, info.cat_id, info.bit_depth) == ("Abyss", "DSGNBoom", 24)
    assert info.duration == pytest.approx(1.0)
    run(result["path"], {"type": "reverse"})


def test_reverse(add):
    ramp = np.tile(np.linspace(0, 0.5, RATE, dtype=np.float32), (2, 1))
    out, _ = run(add(ramp), {"type": "reverse"})
    np.testing.assert_allclose(out, ramp[:, ::-1], atol=1e-6)
    out, _ = run(add(ramp), {"type": "reverse", "start": 0.5})
    np.testing.assert_allclose(out[:, : RATE // 2], ramp[:, : RATE // 2], atol=1e-6)
    assert out[0, RATE // 2] == pytest.approx(0.5, abs=1e-3)


def test_normalize_matches_telescope_default(add):
    out, result = run(add(tone(level=0.1)), {"type": "normalize"})
    assert result["peak_db"] == -0.5
    assert np.abs(out).max() == pytest.approx(10 ** (-0.5 / 20), abs=1e-3)
    with pytest.raises(TelescopeError, match="silence"):
        run(add(np.zeros((2, RATE), np.float32), "quiet"), {"type": "normalize"})


def test_trim_and_fades(add):
    out, result = run(
        add(np.full((2, 2 * RATE), 0.5, np.float32)),
        {"type": "trim", "start": 0.5, "end": 1.5},
        {"type": "fade_in", "seconds": 0.2},
        {"type": "fade_out", "seconds": 0.2},
    )
    assert result["seconds"] == 1.0
    assert abs(out[0, 0]) < 1e-3 and abs(out[0, -1]) < 1e-3
    assert out[0, RATE // 2] == pytest.approx(0.5, abs=1e-4)


def test_later_trim_uses_the_current_timeline(add):
    _, result = run(
        add(tone(3)), {"type": "trim", "start": 1}, {"type": "trim", "start": 0.5, "end": 1}
    )
    assert result["seconds"] == 0.5
    with pytest.raises(TelescopeError, match="empty"):
        run(add(tone(1), "short"), {"type": "trim", "start": 5})


@pytest.mark.parametrize("semitones", [12, -12, 3])
def test_speed_changes_pitch_and_length_together(add, semitones):
    factor = 2 ** (semitones / 12)
    out, result = run(add(tone(1)), {"type": "speed", "semitones": semitones})
    assert result["seconds"] == pytest.approx(1 / factor, abs=0.01)
    assert pitch_of(out) == pytest.approx(440 * factor, rel=0.01)


def test_distance_is_quieter_duller_and_panned(add):
    noise = np.random.default_rng(1).uniform(-0.3, 0.3, (2, RATE)).astype(np.float32)
    source = add(noise)
    near, _ = run(source, {"type": "distance", "distance": 0, "reverb": False})
    np.testing.assert_allclose(near, noise, atol=1e-6)
    far, far_result = run(source, {"type": "distance", "distance": 1, "reverb": False})
    assert np.std(far) < np.std(near) / 10
    bright = [audio.analyze(p)["brightness_hz"] for p in (source, far_result["path"])]
    assert bright[1] < bright[0] / 3
    left, _ = run(source, {"type": "distance", "distance": 0.2, "pan": -1, "reverb": False})
    assert np.abs(left[1]).max() < 1e-4 < np.abs(left[0]).max()
    _, room = run(source, {"type": "distance", "distance": 0.5, "room_size": 1})
    assert room["seconds"] > 1.2


def test_distance_keeps_the_width_and_starts_smoothly(add):
    sides = np.concatenate([tone(frequency=100, channels=1), tone(frequency=150, channels=1)])
    source = add(sides)
    far, _ = run(source, {"type": "distance", "distance": 0.5, "reverb": False})
    np.testing.assert_allclose(far[:, 4800:].std(1), sides[:, 4800:].std(1) * 10**-0.75, rtol=0.02)
    assert abs(np.corrcoef(far)[0, 1]) < 0.05
    barely, _ = run(source, {"type": "distance", "distance": 0.001, "reverb": False})
    np.testing.assert_allclose(barely, sides, atol=0.003)


def test_mono_distance_becomes_stereo(add):
    out, _ = run(add(tone(channels=1)), {"type": "distance", "distance": 0.3, "pan": 0.5})
    assert out.shape[0] == 2


def test_loud_results_are_turned_down(add):
    out, result = run(
        add(tone(level=0.9)),
        {"type": "normalize", "peak_db": 0},
        {"type": "speed", "semitones": 5},
    )
    assert np.abs(out).max() <= 1
    assert result["peak_db"] <= 0


def test_variations_differ_repeat_with_a_seed_and_respect_limits(add):
    source = add(tone(0.5))
    options = {"count": 3, "strength": "medium", "seed": 7}
    first = audio.make_variations(source, **options)
    again = audio.make_variations(source, **options)
    a, b = ([read_wav(v["path"])[0] for v in r["variations"]] for r in (first, again))
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    changes = [v["changes"]["pitch_semitones"] for v in first["variations"]]
    assert len(set(changes)) == 3 and max(map(abs, changes)) <= 1.5
    for samples, change in zip(a, changes, strict=True):
        assert pitch_of(samples) == pytest.approx(440 * 2 ** (change / 12), rel=0.015)
    kept = audio.make_variations(source, 2, "strong", preserve_length=True, seed=1)
    assert [v["seconds"] for v in kept["variations"]] == [0.5, 0.5]


def test_analysis_finds_separate_hits(add):
    samples = np.zeros((2, 3 * RATE), np.float32)
    for start in (0.5, 1.5, 2.25):
        first = round(start * RATE)
        samples[:, first : first + RATE // 10] = tone(0.1, level=0.5)
    result = audio.analyze(add(samples))
    assert [e["start"] for e in result["events"]] == pytest.approx([0.5, 1.5, 2.25], abs=0.02)
    assert result["peak_db"] == pytest.approx(-6, abs=0.1)
    assert result["stereo_width"] == 0
    assert result["band_share_percent"]["mid"] > 95


def test_output_name_cannot_leave_the_folder(add, tmp_path):
    _, result = run(add(tone()), {"type": "reverse"}, output_name="../../escape")
    assert Path(result["path"]).parent == (tmp_path / "exports").resolve()
    with pytest.raises(TelescopeError):
        run(add(tone(), "b"), {"type": "reverse"}, output_name="CON")
    with pytest.raises(TelescopeError, match="existing folder"):
        run(add(tone(), "c"), {"type": "reverse"}, output_folder=str(tmp_path / "nope"))


def test_unknown_options_are_rejected():
    with pytest.raises(ValidationError):
        OPERATIONS.validate_python([{"type": "reverse", "beginning": 1}])


@pytest.mark.parametrize(
    "semitones, length", [(0, 1.06), (2, 1.0), (-4, 1.15), (0, 0.8), (4, 1.15)]
)
def test_stretching_leaves_a_hit_intact(semitones, length):
    random = np.random.default_rng(3)
    decay = np.exp(-np.arange(RATE) / (0.05 * RATE))
    hit = (random.standard_normal((2, RATE)) * decay * 0.2).astype(np.float32)
    source = np.concatenate([np.zeros((2, RATE // 4), np.float32), hit], axis=1)
    out = dsp.shift(source, RATE, semitones, length)
    assert out.shape[1] == round(source.shape[1] * length)
    tuned = dsp.resample(source, 2 ** (semitones / 12))
    assert np.abs(out).max() == pytest.approx(np.abs(tuned).max(), rel=0.02)
    assert np.sum(out**2) == pytest.approx(np.sum(tuned**2), rel=0.1)


def test_stretching_keeps_a_steady_tone_steady():
    out = dsp.shift(tone(2), RATE, 0, 1.1)
    blocks = np.sqrt(np.mean(out[0, : RATE * 2].reshape(-1, 960) ** 2, axis=1))
    assert blocks[2:-2] == pytest.approx(0.25 / np.sqrt(2), rel=0.03)


def test_filters_have_the_requested_gain():
    for kind, frequency, probe in (
        ("low_shelf", 200, 30), ("high_shelf", 5000, 15000), ("peak", 1200, 1200),
    ):  # fmt: skip
        source = tone(1, probe)
        out = dsp.apply_filters(source, dsp.tone(kind, frequency, RATE, 6))
        gain = np.std(out[:, RATE // 2 :]) / np.std(source[:, RATE // 2 :])
        assert 20 * np.log10(gain) == pytest.approx(6, abs=0.3)


def test_formants_option_keeps_pitch_and_length():
    source = tone(1)
    out = dsp.shift(source, RATE, 3, 1.0, formants=True)
    assert out.shape == source.shape
    assert pitch_of(out) == pytest.approx(440 * 2 ** (3 / 12), rel=0.01)


def test_edits_drop_the_original_recording_time(sounds, tmp_path):
    source, target = tmp_path / "field.wav", tmp_path / "edit.wav"
    ixml = (
        b"<BWFXML><BEXT><BWF_TIME_REFERENCE_LOW>-827216896</BWF_TIME_REFERENCE_LOW></BEXT><SPEED>"
        b"<TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO>99</TIMESTAMP_SAMPLES_SINCE_MIDNIGHT_LO></SPEED>"
        b"<USER><DESCRIPTION>City</DESCRIPTION></USER></BWFXML>"
    )
    bext = b"City".ljust(338, b"\0") + struct.pack("<Q", 3467750400) + b"\1\0" + bytes(254)
    for path in (source, target):
        soundfile.write(path, np.zeros(480), RATE)
    with open(source, "r+b") as file:
        file.seek(0, 2)
        file.writelines(
            struct.pack("<4sI", name, len(raw)) + raw + b"\0" * (len(raw) & 1)
            for name, raw in ((b"bext", bext), (b"iXML", ixml))
        )
        size = file.tell() - 8
        file.seek(4)
        file.write(struct.pack("<I", size))
    metadata.copy_metadata(source, target)
    copied = dict(metadata.read_chunks(target, (b"bext", b"iXML")))
    assert copied[b"bext"] == bext[:338] + bytes(8) + bext[346:]
    assert b"-827216896" not in copied[b"iXML"] and b">99<" not in copied[b"iXML"]
    assert b"<DESCRIPTION>City</DESCRIPTION>" in copied[b"iXML"]
