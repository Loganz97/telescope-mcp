"""Cue sheets: the moments of a film and the sound chosen for each.

They live in cue_sheets.db and hold paths, because sound ids change when a file moves. Times are
stored as whole frames counted from timecode 00:00:00:00.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, config, library, timecode

MAX_CUES = 500
MAX_NAME = 80

FrameRate = Literal["23.976", "24", "25", "29.97", "30", "50", "59.94", "60"]
TimeFormat = Literal["timecode", "clock"]
Track = Literal["effects", "foley", "ambience", "design", "music"]
TRACKS = ("effects", "foley", "ambience", "design", "music")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame_rate: FrameRate | None = Field(
        None, description="Required for a new sheet. Ask the user and never guess it."
    )
    drop_frame: bool | None = Field(None, description="Only at 29.97 and 59.94. Default false.")
    time_format: TimeFormat | None = Field(
        None,
        description="timecode (default): labels from an editor, HH:MM:SS:FF. clock: times from a "
        "media player, counted from the start of the picture.",
    )
    timeline_start: str | None = Field(
        None,
        description="The editor's timecode at the start of the picture, often 01:00:00:00. "
        "Default 00:00:00:00.",
    )
    timeline_end: str | None = Field(
        None, description="Where the picture ends, in the sheet's time_format."
    )


class CueChange(BaseModel):
    """A new cue, or changes to one. Only the fields you give change. null clears a field."""

    model_config = ConfigDict(extra="forbid", coerce_numbers_to_str=True)
    cue: str = Field(
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,11}$",
        description='The cue number, such as "1" or "12A".',
    )
    at: str | None = Field(None, description="When it happens. Required for a new cue.")
    until: str | None = Field(
        None, description="Where the sound must end. An ambience is extended to reach it."
    )
    description: str | None = Field(None, max_length=200)
    sound: int | str | None = Field(None, description="The chosen sound: an id or a path.")
    alternates: list[int | str] | None = Field(None, max_length=3)
    track: Track | None = Field(None, description="Default effects.")
    align: Literal["start", "peak"] | None = Field(
        None, description="start (default), or peak to put the loudest moment on 'at'."
    )
    gain_db: float | None = Field(None, ge=-60, le=12)
    fade_in: float | None = Field(None, ge=0, le=60, description="Seconds.")
    fade_out: float | None = Field(
        None, ge=0, le=60, description="Seconds. An ambience with an end gets 0.5 by default."
    )


class Shift(BaseModel):
    """Move everything from a point on, as after a picture change."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    from_: str = Field(alias="from", description="Times at or after this move.")
    frames: int = Field(description="Positive moves later, negative earlier.")


DEFAULTS = {
    "description": "",
    "sound": None,
    "alternates": [],
    "track": "effects",
    "align": "start",
    "gain_db": 0.0,
    "fade_in": None,
    "fade_out": None,
}


@contextmanager
def store() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "cue_sheets.db", timeout=30)
    try:
        db.row_factory = sqlite3.Row
        db.execute(
            "CREATE TABLE IF NOT EXISTS sheets "
            "(name TEXT PRIMARY KEY COLLATE NOCASE, data TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS exports (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "sheet TEXT NOT NULL COLLATE NOCASE, folder TEXT NOT NULL, fingerprint TEXT NOT NULL, "
            "finished INTEGER NOT NULL DEFAULT 0, cues TEXT NOT NULL DEFAULT '{}')"
        )
        db.execute("CREATE TABLE IF NOT EXISTS measured (fingerprint TEXT PRIMARY KEY, data TEXT)")
        with db:
            yield db
    finally:
        db.close()


def clean(name: str) -> str:
    return " ".join(name.split())


def load(name: str) -> tuple[str, dict[str, Any]]:
    with store() as db:
        row = db.execute("SELECT * FROM sheets WHERE name = ?", [clean(name)]).fetchone()
        if row is None:
            names = [r["name"] for r in db.execute("SELECT name FROM sheets ORDER BY name")]
            known = "The sheets are: " + ", ".join(names) + "." if names else "There are none yet."
            raise TelescopeError(f'There\'s no cue sheet called "{name}". {known}')
    return row["name"], json.loads(row["data"])


def _listing() -> dict[str, Any]:
    with store() as db:
        rows = db.execute("SELECT * FROM sheets ORDER BY name").fetchall()
    sheets = []
    for row in rows:
        data = json.loads(row["data"])
        rate = data["settings"]["frame_rate"]
        sheets.append({"sheet": row["name"], "cues": len(data["cues"]), "frame_rate": rate})
    return {"sheets": sheets}


class Clock:
    """Turns the times a user typed into frames, and back, using a sheet's settings."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.settings = settings
        self.rate = settings["frame_rate"]
        self.drop = settings["drop_frame"]
        self.clock = settings["time_format"] == "clock"
        self.start = settings["start"]
        self.colon = self.seconds_only = False

    def read(self, text: str, what: str, notes: list[str]) -> int:
        """A time in the sheet's format, as frames from 00:00:00:00."""
        try:
            if self.clock:
                frames, found = timecode.parse_clock(text, self.rate)
                frames += self.start
            else:
                frames, found = timecode.parse_label(text, self.rate, self.drop)
        except TelescopeError as error:
            raise TelescopeError(f"{what}: {error}") from error
        self.colon |= "colon" in found
        self.seconds_only |= "seconds" in found
        notes += [f"{what}: {note}" for note in found if note not in ("colon", "seconds")]
        return frames

    def show(self, frames: int) -> str:
        if self.clock:
            return timecode.format_clock((frames - self.start) / timecode.RATES[self.rate])
        return timecode.format_label(frames, self.rate, self.drop)

    def label(self, frames: int) -> str:
        return timecode.format_label(frames, self.rate, self.drop)


def _apply_settings(data: dict[str, Any], change: Settings | None, notes: list[str]) -> None:
    given = {} if change is None else change.model_dump(exclude_unset=True)
    old = data.get("settings")
    if old is None:
        if not given.get("frame_rate"):
            raise TelescopeError(
                "A new sheet needs settings.frame_rate. Ask the user for the sequence's frame rate: "
                + ", ".join(timecode.RATES)
                + "."
            )
        old = {"frame_rate": given["frame_rate"], "drop_frame": False, "time_format": "timecode"}
        old |= {"start": 0, "end": None}
        new_sheet = True
    else:
        new_sheet = False
    new = dict(old)
    for key in ("frame_rate", "drop_frame", "time_format"):
        if given.get(key) is not None:
            new[key] = given[key]
    if new["drop_frame"] and new["frame_rate"] not in timecode.DROP_RATES:
        raise TelescopeError("Drop-frame only exists at 29.97 and 59.94 fps. Set drop_frame false.")

    # A change of frame rate or drop-frame keeps every label, or every clock time, as it was.
    converted = not new_sheet and (new["frame_rate"], new["drop_frame"]) != (
        old["frame_rate"],
        old["drop_frame"],
    )
    before, after = Clock(old), Clock(new)

    def relabel(frames: int) -> int:
        if before.clock:
            seconds = (frames - old["start"]) / timecode.RATES[old["frame_rate"]]
            return new["start"] + round(seconds * timecode.RATES[new["frame_rate"]])
        label = before.label(frames).replace(";", ":")
        return timecode.parse_label(label, new["frame_rate"], new["drop_frame"])[0]

    if converted:
        label = before.label(old["start"]).replace(";", ":")
        new["start"] = timecode.parse_label(label, new["frame_rate"], new["drop_frame"])[0]
    if "timeline_start" in given:
        text = given["timeline_start"] or "00:00:00:00"
        try:
            new["start"], found = timecode.parse_label(text, new["frame_rate"], new["drop_frame"])
        except TelescopeError as error:
            raise TelescopeError(f"timeline_start: {error}") from error
        notes += [f"timeline_start: {n}" for n in found if n not in ("colon", "seconds")]
    after = Clock(new)

    def move(frames: int | None) -> int | None:
        if frames is None or new_sheet:
            return frames
        if converted:
            return relabel(frames)
        if before.clock:  # clock times are counted from the start, so they move with it
            return frames + new["start"] - old["start"]
        return frames

    new["end"] = move(new["end"])
    for cue in data["cues"].values():
        cue["at"], cue["until"] = move(cue["at"]), move(cue["until"])
    if "timeline_end" in given:
        text = given["timeline_end"]
        new["end"] = None if text is None else after.read(text, "timeline_end", notes)
    if new["end"] is not None and new["end"] <= new["start"]:
        raise TelescopeError("timeline_end has to come after timeline_start.")
    data["settings"] = new


def _number(cue: str | int) -> str:
    """Cue 007 and cue 7 are the same cue, and would get the same file name."""
    text = str(cue).strip()
    return (text.lstrip("0") or "0") if text.isdigit() else text


def _set_cue(data: dict[str, Any], change: CueChange, clock: Clock, notes: list[str]) -> None:
    given = change.model_dump(exclude_unset=True)
    number = _number(given.pop("cue"))
    number = next((n for n in data["cues"] if n.lower() == number.lower()), number)
    what = f"Cue {number}"
    cue = data["cues"].get(number)
    if cue is None:
        if not given.get("at"):
            raise TelescopeError(f"{what} is new, so it needs a time in 'at'.")
        cue = {**DEFAULTS, "at": 0, "until": None}
    cue = dict(cue)
    for key, value in given.items():
        if key == "at":
            if value is None:
                raise TelescopeError(f"{what}: 'at' can't be cleared.")
            cue["at"] = clock.read(value, what, notes)
        elif key == "until":
            cue["until"] = None if value is None else clock.read(value, f"{what} until", notes)
        elif key in ("sound", "alternates"):
            try:
                if key == "sound":
                    cue[key] = None if value is None else str(library.resolve(value))
                else:
                    cue[key] = [str(library.resolve(item)) for item in value or []]
            except TelescopeError as error:
                raise TelescopeError(f"{what} {key}: {error}") from error
        else:
            cue[key] = DEFAULTS[key] if value is None else value
    data["cues"][number] = cue


def _check(data: dict[str, Any]) -> None:
    clock = Clock(data["settings"])
    if len(data["cues"]) > MAX_CUES:
        raise TelescopeError(f"A sheet holds up to {MAX_CUES} cues.")
    for number, cue in data["cues"].items():
        if cue["at"] < clock.start:
            raise TelescopeError(
                f"Cue {number} is at {clock.label(cue['at'])}, before the timeline starts at "
                f"{clock.label(clock.start)}. Fix the cue or settings.timeline_start."
            )
        if cue["until"] is not None and cue["until"] <= cue["at"]:
            raise TelescopeError(f"Cue {number}: 'until' has to come after 'at'.")
        if cue["track"] == "ambience" and cue["until"] is None:
            end = data["settings"]["end"]
            if end is None or end <= cue["at"]:
                raise TelescopeError(
                    f"Cue {number} is an ambience, so it needs to know where to stop. Give it "
                    "'until', or set settings.timeline_end to the end of the picture."
                )


def _shift(data: dict[str, Any], shift: Shift, clock: Clock, notes: list[str]) -> None:
    point = clock.read(shift.from_, "shift.from", notes)
    moved = 0
    for cue in data["cues"].values():
        if cue["at"] >= point:
            cue["at"] += shift.frames
            moved += 1
        if cue["until"] is not None and cue["until"] >= point:
            cue["until"] += shift.frames
    end = data["settings"]["end"]
    if end is not None and end >= point:
        data["settings"]["end"] = end + shift.frames
    notes.append(f"Moved {moved} cues by {shift.frames} frames.")


def ordered(data: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return sorted(data["cues"].items(), key=lambda item: (item[1]["at"], item[0]))


def start_warnings(data: dict[str, Any]) -> list[str]:
    clock = Clock(data["settings"])
    hour = timecode.parse_label("01:00:00:00", clock.rate, clock.drop)[0]
    if clock.start == 0 and data["cues"] and all(c["at"] >= hour for c in data["cues"].values()):
        return [
            (
                "Every cue is past 01:00:00:00 but the timeline starts at 00:00:00:00. The start "
                "is probably 01:00:00:00. Set settings.timeline_start."
            )
        ]
    return []


def describe(name: str, data: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    clock = Clock(data["settings"])
    end = data["settings"]["end"]
    rows, problems = [], []
    for number, cue in ordered(data):
        row = {"cue": number, "at": clock.show(cue["at"])}
        if cue["until"] is not None:
            row["until"] = clock.show(cue["until"])
        row |= {"track": cue["track"], "description": cue["description"], "sound": cue["sound"]}
        for key in ("alternates", "align", "gain_db", "fade_in", "fade_out"):
            if cue[key] != DEFAULTS[key]:
                row[key] = cue[key]
        rows.append(row)
        if cue["sound"] is None:
            problems.append(f"Cue {number} has no sound yet.")
        for path in filter(None, [cue["sound"], *cue["alternates"]]):
            if not os.path.isfile(path):
                problems.append(f"Cue {number}: {path} is missing.")
        if end is not None and cue["at"] >= end:
            problems.append(f"Cue {number} is at or after timeline_end.")
    return {
        "sheet": name,
        "settings": {
            "frame_rate": clock.rate,
            "drop_frame": clock.drop,
            "time_format": data["settings"]["time_format"],
            "timeline_start": clock.label(clock.start),
            "timeline_end": None if end is None else clock.show(end),
        },
        "cues": rows,
        "problems": problems,
        "warnings": notes + start_warnings(data),
    }


def edit(
    sheet: str | None = None,
    settings: Settings | None = None,
    set_cues: list[CueChange] | None = None,
    remove_cues: list[str] | None = None,
    shift: Shift | None = None,
) -> dict[str, Any]:
    changing = bool(settings or set_cues or remove_cues or shift)
    if sheet is None:
        if changing:
            raise TelescopeError("Say which sheet to change.")
        return _listing()
    name = clean(sheet)
    if not changing:
        name, data = load(name)
        return describe(name, data, [])
    if not name or len(name) > MAX_NAME:
        raise TelescopeError(f"Give a sheet name of 1 to {MAX_NAME} characters.")
    with store() as db:
        row = db.execute("SELECT * FROM sheets WHERE name = ?", [name]).fetchone()
    if row is None:
        if not settings:
            load(name)  # explains which sheets exist
        data: dict[str, Any] = {"cues": {}}
    else:
        name, data = row["name"], json.loads(row["data"])

    notes: list[str] = []
    _apply_settings(data, settings, notes)
    clock = Clock(data["settings"])
    missing = [n for n in remove_cues or [] if data["cues"].pop(_number(n), None) is None]
    if missing:
        raise TelescopeError("There's no cue numbered " + ", ".join(map(str, missing)) + ".")
    if shift:  # before set_cues, so newly given times are taken as they are
        _shift(data, shift, clock, notes)
    for change in set_cues or []:
        _set_cue(data, change, clock, notes)
    _check(data)
    if clock.colon:
        notes.append(
            "This sheet is drop-frame and some labels used a colon. They were read as drop-frame. "
            "Check that they came from a drop-frame sequence."
        )
    if clock.seconds_only:
        notes.append("Times without frames are only accurate to the second.")
    with store() as db:
        db.execute("INSERT OR REPLACE INTO sheets VALUES (?, ?)", [name, json.dumps(data)])
    return describe(name, data, notes)
