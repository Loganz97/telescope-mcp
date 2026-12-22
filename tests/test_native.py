"""use_telescope_tools without the app: the step checks, grouping, finding the app, and the whole
call with a fake app that does the edits itself."""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile
from conftest import RATE, read_wav, tone
from pydantic import TypeAdapter

from telescope_mcp import TelescopeError, native
from telescope_mcp.metadata import read_info

STEPS = TypeAdapter(list[native.NativeStep])


def steps(*items):
    return STEPS.validate_python(list(items))


def ramp(n, start, end):
    return np.linspace(start, end, n)


def test_steps_are_grouped_so_distance_and_variation_end_a_pass():
    plan = steps(
        {"type": "fade_in"},
        {"type": "distance", "distance": 30},
        {"type": "normalize"},
        {"type": "variation"},
        {"type": "fade_out"},
    )
    assert [[s.type for s in group] for group in native.group_steps(plan)] == [
        ["fade_in", "distance"],
        ["normalize", "variation"],
        ["fade_out"],
    ]


def test_unknown_or_out_of_range_options_are_refused():
    with pytest.raises(ValueError):
        steps({"type": "distance", "distance": 120})
    with pytest.raises(ValueError):
        steps({"type": "variation", "melodic": True})
    with pytest.raises(ValueError):
        steps({"type": "fade_in", "seconds": 2})


@pytest.mark.parametrize("kind", ["normalize", "fade_in", "fade_out"])
def test_exact_edits_pass_when_right_and_fail_when_wrong(kind):
    before = tone(1.0, level=0.3).astype(np.float64)
    n = before.shape[1]
    right = {
        "normalize": before / np.abs(before).max(),
        # the app's own fades drift about 1% of full gain on long sounds; that still passes
        "fade_in": before * ramp(n, 0, 0.99),
        "fade_out": before * ramp(n, 1, 0.011),
    }[kind]
    (step,) = steps({"type": kind})
    native.check_step(step, before, right, RATE, RATE)
    wrong = right * 0.9
    with pytest.raises(TelescopeError, match="came out wrong"):
        native.check_step(step, before, wrong, RATE, RATE)
    with pytest.raises(TelescopeError):
        native.check_step(step, before, right[:, :-10], RATE, RATE)
    with pytest.raises(TelescopeError):
        native.check_step(step, before, right, RATE, 44100)


def test_a_fade_through_a_limiter_is_caught():
    before = tone(1.0, level=0.9).astype(np.float64)
    (step,) = steps({"type": "fade_in"})
    limited = np.clip(before * ramp(before.shape[1], 0, 1), -0.7, 0.7)
    with pytest.raises(TelescopeError):
        native.check_step(step, before, limited, RATE, RATE)


def test_silence_is_never_a_success():
    before = tone(0.5).astype(np.float64)
    for item in ({"type": "distance"}, {"type": "variation"}):
        (step,) = steps(item)
        with pytest.raises(TelescopeError, match="silent"):
            native.check_step(step, before, before * 0, RATE, RATE)


def test_distance_settings_must_read_back_as_asked():
    before = tone(0.5).astype(np.float64)
    (step,) = steps(
        {"type": "distance", "distance": 60, "pan": -40, "reverb": True, "room_size": 70}
    )
    good = {"distance": 60.0, "pan": -40, "reverb": True, "room_size": 70.0}
    native.check_step(step, before, before * 0.3, RATE, RATE, good)
    with pytest.raises(TelescopeError, match="didn't change"):
        native.check_step(step, before, before, RATE, RATE, good)
    for change in ({"distance": 50.0}, {"pan": 0}, {"reverb": False}, {"room_size": 40.0}):
        with pytest.raises(TelescopeError):
            native.check_step(step, before, before * 0.3, RATE, RATE, good | change)


def test_variation_settings_and_the_zero_control():
    before = tone(0.5).astype(np.float64)
    (step,) = steps({"type": "variation", "mode": "melodic", "humanize": 40})
    settings = {
        "mode": "melodic", "pitch": 25.0, "volume": 25.0, "control_points": 5, "fade_in": 0.0,
        "fade_out": 0.0, "humanize": 40.0, "link_pitch_and_volume": False, "randomize_eq": True,
        "time_stretch": True, "preserve_formants": False,
    }  # fmt: skip
    longer = np.concatenate([before, before[:, :2000]], axis=1)
    assert native.check_step(step, before, longer, RATE, RATE, settings)["length_ratio"] > 1
    with pytest.raises(TelescopeError, match="mode"):
        native.check_step(step, before, longer, RATE, RATE, settings | {"mode": "foley"})
    # with every amount at zero the app gives the sound back, which proves the pass is honest
    (zero,) = steps(
        {"type": "variation", "pitch": 0, "volume": 0, "humanize": 0, "time_stretch": False,
         "randomize_eq": False}
    )  # fmt: skip
    native.check_step(zero, before, before.copy(), RATE, RATE)
    with pytest.raises(TelescopeError):
        native.check_step(zero, before, longer, RATE, RATE)


def test_finding_the_app(tmp_path, monkeypatch):
    exe = tmp_path / "Telescope" / "Telescope.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"MZ")
    monkeypatch.delenv("TELESCOPE_APP", raising=False)
    if sys.platform == "win32":  # a file with the right name but no maker is never run
        with pytest.raises(TelescopeError, match="Couldn't find Telescope"):
            native.find_app([exe])
    monkeypatch.setattr(native, "_is_oculars", lambda path: True)
    assert native.find_app([tmp_path / "missing.exe", exe]) == exe
    with pytest.raises(TelescopeError, match="Couldn't find Telescope"):
        native.find_app([tmp_path / "missing.exe"])
    monkeypatch.setenv("TELESCOPE_APP", str(exe))
    assert native.candidate_paths() == [exe]
    monkeypatch.setenv("TELESCOPE_APP", str(tmp_path / "nope.exe"))
    with pytest.raises(TelescopeError, match="TELESCOPE_APP points to"):
        native.find_app(native.candidate_paths())


def test_the_usual_places_are_searched_without_scanning_a_disk(monkeypatch, tmp_path):
    monkeypatch.delenv("TELESCOPE_APP", raising=False)
    found = native.candidate_paths(lambda: [tmp_path / "a.exe"], lambda: [tmp_path / "b.exe"])
    assert found[:2] == [tmp_path / "a.exe", tmp_path / "b.exe"]
    assert all(path.name == "Telescope.exe" for path in found[2:])
    assert len(found) < 40


class FakeApp:
    """Does what the app would do, or something wrong when told to."""

    version = "1.2.0"

    def __init__(self, mistake=None):
        self.mistake = mistake
        self.passes = []

    def run_pass(self, source, group, work):
        data, rate = soundfile.read(source, always_2d=True)
        data = data.T
        settings = []
        for step in group:
            if step.type in ("normalize", "fade_in", "fade_out"):
                data = native._simulate(step, data)
                settings.append(None)
            elif step.type == "distance":
                data = data * 0.4
                settings.append(step.model_dump(exclude={"type"}))
            else:
                data = np.concatenate([data, data[:, :1000]], axis=1) * 0.8
                settings.append(step.model_dump(exclude={"type"}))
        if self.mistake == "wrong sound":
            data = tone(0.4, frequency=220).astype(np.float64)
        out = work / f"pass{len(self.passes)}.wav"
        soundfile.write(out, data.T, rate, subtype="PCM_24")
        self.passes.append([s.type for s in group])
        return out, settings


def test_a_whole_call_keeps_the_tags_and_reports_the_app(sounds, tmp_path):
    source = next(sounds.rglob("*Abyss*"))
    before = source.read_bytes()
    app = FakeApp()
    result = native.run_steps(
        str(source),
        steps({"type": "fade_in"}, {"type": "distance", "distance": 40}, {"type": "normalize"}),
        "far boom",
        None,
        lambda: app,
    )
    assert app.passes == [["fade_in", "distance"], ["normalize"]]
    assert result["made_by"] == "Telescope 1.2.0"
    assert [s["type"] for s in result["steps"]] == ["fade_in", "distance", "normalize"]
    assert result["steps"][1]["settings"]["distance"] == 40
    out = Path(result["path"])
    assert out.name == "far boom.wav"
    info = read_info(out)
    assert (info.title, info.cat_id) == ("Abyss", "DSGNBoom")
    assert np.abs(read_wav(out)[0]).max() == pytest.approx(1, abs=0.01)
    assert source.read_bytes() == before
    assert not list((tmp_path / "home" / "telescope-app" / "passes").iterdir())
    # the result can go through the app again
    native.run_steps(result["path"], steps({"type": "fade_in"}), None, None, lambda: FakeApp())


def test_a_wrong_file_from_the_app_is_never_returned(sounds, tmp_path):
    source = next(sounds.rglob("*Abyss*"))
    with pytest.raises(TelescopeError, match="came out wrong"):
        native.run_steps(
            str(source), steps({"type": "fade_in"}), None, None, lambda: FakeApp("wrong sound")
        )
    exports = tmp_path / "exports"
    assert not exports.exists() or not list(exports.iterdir())


def test_only_indexed_wav_files_are_taken(sounds, tmp_path):
    stray = tmp_path / "stray.wav"
    soundfile.write(stray, tone().T, RATE)
    with pytest.raises(TelescopeError, match="isn't in the index"):
        native.run_steps(str(stray), steps({"type": "fade_in"}), None, None, FakeApp)
    with pytest.raises(TelescopeError, match="at most"):
        native.run_steps(1, steps(*[{"type": "fade_in"}] * 5), None, None, FakeApp)


def test_registered_only_on_windows_and_the_app_code_stays_off_other_systems():
    from telescope_mcp import server

    names = {t.name for t in server.mcp._tool_manager.list_tools()}
    assert ("use_telescope_tools" in names) == (sys.platform == "win32")
    if sys.platform != "win32":
        assert "telescope_mcp.native_win" not in sys.modules
        assert "telescope_mcp.native_audio" not in sys.modules


def test_a_mono_sound_is_made_stereo_when_distance_pans(sounds):
    source = next(sounds.rglob("*Abyss*"))
    mono = source.with_name("mono.wav")
    soundfile.write(mono, tone(channels=1).T, RATE, subtype="PCM_24")
    from telescope_mcp import library

    library.index_library()
    result = native.run_steps(
        str(mono), steps({"type": "distance", "pan": -50}), None, None, lambda: FakeApp()
    )
    assert read_wav(result["path"])[0].shape[0] == 2
    assert "stereo" in result["note"]
    centered = native.run_steps(str(mono), steps({"type": "distance"}), None, None, FakeApp)
    assert read_wav(centered["path"])[0].shape[0] == 1
