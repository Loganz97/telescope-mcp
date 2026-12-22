"""Telescope's own effects, run by the Telescope app itself (Windows only).

This module holds everything that doesn't touch the app: the step options, how steps are grouped
into app sessions, finding the app, and the checks every result must pass before it's returned.
The app is driven by `native_win`, which is imported only on Windows.
"""

from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, audio, config, library

MAX_STEPS = 4  # each group of steps is one pass through the app, about 7 to 18 s


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NativeDistance(_Step):
    """Telescope's Distance: places the sound further away. It works on the whole sound."""

    type: Literal["distance"]
    distance: float = Field(
        50, ge=0, le=100, description="Percent. 0 is right here, 100 is the far end of the pad."
    )
    pan: float = Field(0, ge=-100, le=100, description="-100 is hard left, 100 is hard right.")
    reverb: bool = Field(False, description="Telescope's room reverb. Off by default in the app.")
    room_size: float = Field(40, ge=0, le=100, description="Room size for the reverb, in percent.")


class NativeVariation(_Step):
    """Telescope's Variation: one new take of the sound, with the app's own randomness."""

    type: Literal["variation"]
    mode: Literal["foley", "melodic"] = Field(
        "foley",
        description="foley bends the pitch slightly as the sound plays. melodic moves the whole "
        "sound up or down by a random number of whole semitones, for tonal sounds.",
    )
    pitch: float = Field(
        25,
        ge=0,
        le=100,
        description="Pitch Amount, percent. In melodic mode, 10 is about 1 semitone, "
        "40 about 5 and 100 about an octave. In foley mode, 100 is about 3.",
    )
    volume: float = Field(25, ge=0, le=100, description="Volume Amount, percent.")
    control_points: int = Field(5, ge=2, le=20, description="Envelope shape: control points.")
    link_pitch_and_volume: bool = False
    randomize_eq: bool = Field(True, description="Randomize EQ (low / mid / high).")
    fade_in: float = Field(0, ge=0, le=100, description="Motion: Fade In, percent.")
    fade_out: float = Field(0, ge=0, le=100, description="Motion: Fade Out, percent.")
    time_stretch: bool = Field(True, description="Time Stretch (random length and pitch).")
    preserve_formants: bool = Field(
        False,
        description="On in the app, but off here: with melodic mode or time_stretch, Telescope 1.2.0 "
        "can add a click at the start or end and turn the rest far down.",
    )
    humanize: float = Field(
        50,
        ge=0,
        le=100,
        description="Shifts the sound by up to about 11 ms and 1 dB at 100. "
        "It doesn't change pitch or tone.",
    )


class NativeNormalize(_Step):
    """Telescope's Normalize: the whole sound to a peak of 0.0 dBFS."""

    type: Literal["normalize"]


class NativeFadeIn(_Step):
    """Telescope's Fade In: a straight-line fade over the whole sound."""

    type: Literal["fade_in"]


class NativeFadeOut(_Step):
    """Telescope's Fade Out: a straight-line fade over the whole sound."""

    type: Literal["fade_out"]


NativeStep = Annotated[
    NativeDistance | NativeVariation | NativeNormalize | NativeFadeIn | NativeFadeOut,
    Field(discriminator="type"),
]

EDIT_BUTTONS = {"normalize": "NORMALIZE", "fade_in": "FADE IN", "fade_out": "FADE OUT"}  # fmt: skip


def group_steps(steps: list[Any]) -> list[list[Any]]:
    """Split steps into passes through the app. A pass applies the exact edits in order and may end
    with Distance (which the app renders over everything at save time) or Variation (whose result
    can only be checked against the sound it started from)."""
    groups: list[list[Any]] = [[]]
    for step in steps:
        groups[-1].append(step)
        if step.type in ("distance", "variation"):
            groups.append([])
    return [group for group in groups if group]


# Checks. Each one raises TelescopeError, so a wrong file is never returned as a success.


def _fail(what: str) -> None:
    raise TelescopeError(f"Telescope's {what} came out wrong, so nothing was returned. Try again.")


def check_step(step: Any, before: np.ndarray, after: np.ndarray, rate_in: int, rate_out: int,
               settings: dict | None = None) -> dict[str, Any]:  # fmt: skip
    """Compare one pass's input and output (channels first). Returns the measurements."""
    if rate_in != rate_out or before.shape[0] != after.shape[0]:
        _fail(f"{step.type} (format changed)")
    if not np.isfinite(after).all() or audio._peak(after) < 1e-5:
        _fail(f"{step.type} (silent)")
    kind = step.type
    if kind in ("normalize", "fade_in", "fade_out") and after.shape[1] != before.shape[1]:
        _fail(f"{kind} (length changed)")
    if kind == "normalize":
        gain = audio._peak(after) / max(audio._peak(before), 1e-12)
        if np.abs(after - before * gain).max() > 2e-3 or abs(audio._peak(after) - 1) > 0.01:
            _fail("normalize")
        return {"peak_db": audio.to_db(audio._peak(after))}
    if kind in ("fade_in", "fade_out"):
        # The app's fade is a straight gain line that can drift about 1% of full gain on long
        # sounds, so fit the line instead of assuming one. A filter, a limiter or the wrong sound
        # leaves a large residual.
        n = before.shape[1]
        t = np.broadcast_to(np.arange(n) / max(n - 1, 1), before.shape)
        loud = np.abs(before) > 0.01
        if loud.sum() < 2:
            return {}
        gain = after[loud] / before[loud]
        slope, start = np.polyfit(t[loud], gain, 1)
        want = (1.0, 0.0) if kind == "fade_in" else (-1.0, 1.0)
        residual = np.abs(gain - (slope * t[loud] + start)).max()
        line = np.arange(n) / max(n - 1, 1) * slope + start
        if (abs(slope - want[0]) > 0.03 or abs(start - want[1]) > 0.005 or residual > 2e-3
                or np.abs(after - before * line).max() > 2e-3):  # fmt: skip
            _fail(kind)
        return {}
    if kind == "distance":
        if after.shape[1] != before.shape[1]:
            _fail("distance (length changed)")
        if settings is not None:
            if (
                abs(settings["distance"] - step.distance) > 1.5
                or abs(settings["pan"] - step.pan) > 2
            ):
                _fail("distance (the pad didn't take the position)")
            if settings["reverb"] != step.reverb or abs(settings["room_size"] - step.room_size) > 1:
                _fail("distance (the reverb settings didn't take)")
        if step.distance >= 10 and np.abs(after - before).max() < 1e-4:
            _fail("distance (the sound didn't change)")
        return {}
    if kind == "variation":
        if settings is not None:
            for key in ("mode", "pitch", "volume", "control_points", "fade_in", "fade_out", "humanize",
                        "link_pitch_and_volume", "randomize_eq", "time_stretch", "preserve_formants"):  # fmt: skip
                want = getattr(step, key)
                got = settings.get(key)
                if got is None or (
                    got != want if isinstance(want, bool | str) else abs(got - want) > 0.5
                ):
                    _fail(f"variation (the {key.replace('_', ' ')} setting didn't take)")
        neutral = (step.pitch == 0 and step.volume == 0 and step.humanize == 0 and not step.time_stretch
                   and not step.randomize_eq and step.fade_in == 0 and step.fade_out == 0)  # fmt: skip
        ratio = after.shape[1] / before.shape[1]
        if neutral:
            m = min(before.shape[1], after.shape[1])
            if after.shape[1] != before.shape[1] or np.corrcoef(before[:, :m].ravel(),
                                                                after[:, :m].ravel())[0, 1] < 0.999:  # fmt: skip
                _fail("variation (with every amount at zero it should give the sound back)")
        elif not 0.5 < ratio < 2:
            _fail("variation (length)")
        change = _loudness(after) - _loudness(before)
        return {"length_ratio": round(ratio, 3), "level_change_db": round(change, 1)}
    raise TelescopeError(f"Unknown step {kind}.")


def _loudness(data: np.ndarray) -> float:
    return audio.to_db(float(np.sqrt(np.mean(np.square(data)))))


# Finding the app


def _version_of(path: Path) -> str:
    if sys.platform == "win32":
        from . import native_win

        return native_win.file_version(path) or ""
    return ""


def candidate_paths(
    running: Callable[[], Iterable[Path]] = lambda: (),
    shortcuts: Callable[[], Iterable[Path]] = lambda: (),
) -> list[Path]:
    """Where Telescope.exe might be, most trusted first. Never scans a whole disk."""
    found: list[Path] = []
    if setting := os.environ.get("TELESCOPE_APP"):
        return [Path(setting).expanduser()]
    found += list(running())
    found += list(shortcuts())
    home = Path.home()
    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)"),
                 os.environ.get("LOCALAPPDATA") and Path(os.environ["LOCALAPPDATA"]) / "Programs"):  # fmt: skip
        if base:
            for sub in ("Telescope", "Ocular Sounds", "Ocular Sounds/Telescope", "OcularSounds"):
                found.append(Path(base) / sub / "Telescope.exe")
    for folder in ("Music", "Downloads", "Desktop", "Documents"):
        found.append(home / folder / "Telescope.exe")
        found.append(home / folder / "Telescope" / "Telescope.exe")
    return found


def _is_oculars(path: Path) -> bool:
    if sys.platform != "win32":
        return True
    from . import native_win

    return "ocular" in native_win.file_company(path).lower()


def find_app(paths: Iterable[Path] | None = None) -> Path:
    """The first Telescope.exe that names Ocular Sounds as its maker. A path the user set in
    TELESCOPE_APP is taken as it is."""
    if paths is None:
        if sys.platform == "win32":
            from . import native_win

            paths = candidate_paths(native_win.running_app_paths, native_win.shortcut_targets)
        else:
            paths = candidate_paths()
    for path in paths:
        if not path.is_file() or path.suffix.lower() != ".exe":
            continue
        if os.environ.get("TELESCOPE_APP") or _is_oculars(path):
            return path
    if os.environ.get("TELESCOPE_APP"):
        raise TelescopeError(
            f"TELESCOPE_APP points to {os.environ['TELESCOPE_APP']}, which isn't there. Set it to "
            "the full path of Telescope.exe."
        )
    raise TelescopeError(
        "Couldn't find Telescope. Open Telescope once, or set TELESCOPE_APP to the full path of "
        "Telescope.exe in this server's settings."
    )


# Running the steps


class Driver(Protocol):
    """One pass through the app: load a file, apply steps, save, and read back the settings."""

    version: str

    def run_pass(
        self, source: Path, steps: list[Any], work: Path
    ) -> tuple[Path, list[dict | None]]: ...


def run_steps(sound: int | str, steps: list[Any], output_name: str | None, output_folder: str | None,
              driver_factory: Callable[[], Driver]) -> dict[str, Any]:  # fmt: skip
    if not steps:
        raise TelescopeError("List at least one step.")
    if len(steps) > MAX_STEPS:
        raise TelescopeError(
            f"Use at most {MAX_STEPS} steps in one call, then call again on the result."
        )
    source = library.resolve(sound)
    name = audio.clean_name(output_name or f"{source.stem}_telescope")
    folder = audio.resolve_output_folder(output_folder)
    info = audio.soundfile.info(str(source))
    if info.format != "WAV":
        raise TelescopeError(
            "Telescope's tools here take WAV files. Convert it with export_sounds first."
        )
    work = config.data_dir() / "telescope-app" / "passes"
    work.mkdir(parents=True, exist_ok=True)
    driver = driver_factory()
    current, report = source, []
    made: list[Path] = []
    notes = []
    try:
        if info.channels == 1 and any(s.type == "distance" and s.pan != 0 for s in steps):
            # Telescope saves in the input's channel count, so a mono sound would lose the pan
            data, rate = _read(source)
            current = work / f"{uuid.uuid4().hex}.wav"
            audio.soundfile.write(
                str(current), np.repeat(data, 2, axis=0).T, rate, subtype=info.subtype
            )
            made.append(current)
            notes.append("The sound was mono, so it was made stereo for the pan to be heard.")
        for group in group_steps(list(steps)):
            before, rate_in = _read(current)
            out, settings = driver.run_pass(current, group, work)
            made.append(out)
            after, rate_out = _read(out)
            # each step in a pass is checked against the expected result of the steps before it
            expected = before
            for step, read_back in zip(group, settings, strict=True):
                if step is group[-1]:
                    measured = check_step(step, expected, after, rate_in, rate_out, read_back)
                else:
                    expected = _simulate(step, expected)
                    measured = {}
                if measured.get("level_change_db", 0) < -6 and not (step.fade_in or step.fade_out):
                    notes.append(
                        f"This variation came out {-measured['level_change_db']:.0f} dB quieter. "
                        "Telescope can do this when it adds a click. Check it, and try again with "
                        "preserve_formants off or time_stretch off."
                    )
                report.append({"type": step.type, **({"settings": read_back} if read_back else {}),
                               **measured})  # fmt: skip
            current = out
        final, rate = _read(current)
        result = audio.save(final, rate, source, folder, name)
    finally:
        for path in made:
            path.unlink(missing_ok=True)
    out = {"source": str(source), **result, "made_by": f"Telescope {driver.version}".strip(),
           "steps": report}  # fmt: skip
    if notes:
        out["note"] = " ".join([*notes, out.get("note", "")]).strip()
    return out


def _simulate(step: Any, data: np.ndarray) -> np.ndarray:
    """What an exact edit gives, to check a pass with several edits in it."""
    if step.type == "normalize":
        return data / max(audio._peak(data), 1e-12)
    n = data.shape[1]
    ramp = (np.arange(n) / max(n - 1, 1)).astype(data.dtype)
    if step.type == "fade_in":
        return data * ramp
    if step.type == "fade_out":
        return data * (1 - ramp)
    raise TelescopeError("Variation and Distance must end a pass.")


def _read(path: Path) -> tuple[np.ndarray, int]:
    data, rate = audio.soundfile.read(str(path), dtype="float64", always_2d=True)
    return data.T, rate
