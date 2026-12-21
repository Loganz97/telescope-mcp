"""Work on many sounds at once: edit, match loudness and convert them into a project folder."""

from __future__ import annotations

import contextlib
import csv
import json
import shutil
import sqlite3
import statistics
import struct
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Annotated, Any, Literal

import numpy as np
import soundfile
from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, audio, config, dsp, library, loudness
from .metadata import SoundInfo, copy_metadata, read_chunks, read_info

TIME_BUDGET = 45.0  # seconds of work per call, under the 60 s some clients allow
BLOCK = 1 << 16
FIELDS = ("number", "title", "library", "category", "original")
CSV_HEADER = ["file", "original_file", "library", "category", "seconds", "originator", "copyright"]
SUBTYPES = {16: "PCM_16", 24: "PCM_24", "32f": "FLOAT"}
KEPT_DEPTH = {"PCM_S8": 16, "PCM_U8": 16, "PCM_16": 16, "FLOAT": "32f", "DOUBLE": "32f",
              "PCM_32": "32f"}  # fmt: skip

SampleRate = Literal["keep", 44100, 48000, 96000]
BitDepth = Literal["keep", 16, 24, "32f"]
Channels = Literal["keep", "mono", "stereo"]


class ExportItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sound: int | str = Field(
        description="A sound id from search_sounds, or the path of a file this server made."
    )
    name: str | None = Field(
        None, description="File name for this one, without .wav. Overrides name_pattern."
    )


class MatchLoudness(BaseModel):
    """Bring every sound to one integrated loudness. Give neither target to use the median."""

    model_config = ConfigDict(extra="forbid")
    target_lufs: Annotated[float, Field(ge=-60, le=0)] | None = None
    like: int | str | None = Field(None, description="Use the loudness of this sound.")
    ceiling_db: float = Field(
        -1.0,
        ge=-20,
        le=0,
        description="Highest sample peak allowed. A sound that would pass it is turned up only "
        "this far, and short_by_lu says how much quieter than the target it stayed.",
    )


@dataclass
class Job:
    item: ExportItem
    source: Path
    info: SoundInfo
    name: str
    rate: int
    new_rate: int
    channels: int
    new_channels: int
    subtype: str
    depth: int | str
    seconds: float

    @property
    def converts(self) -> bool:
        return (
            self.rate != self.new_rate
            or self.channels != self.new_channels
            or self.depth != KEPT_DEPTH.get(self.subtype, 24)
            # An explicit bit depth turns MP3 and other formats without one into a WAV.
            or not self.subtype.startswith(("PCM_", "FLOAT", "DOUBLE"))
        )


# Checking everything before anything is written


def _check_pattern(pattern: str) -> None:
    allowed = ", ".join(f"{{{name}}}" for name in FIELDS)
    try:
        parts = list(Formatter().parse(pattern))
    except ValueError as error:
        raise TelescopeError(
            f"name_pattern has a stray brace. Its fields are {allowed}."
        ) from error
    for _, field, spec, conversion in parts:
        if field is not None and (field not in FIELDS or spec or conversion):
            raise TelescopeError(f"name_pattern can use {allowed}, with nothing added inside.")


def _plan(
    item: ExportItem,
    number: str,
    pattern: str | None,
    sample_rate: SampleRate,
    bit_depth: BitDepth,
    channels: Channels,
    operations: list[audio.Operation],
) -> Job:
    source = library.resolve(item.sound)
    info = read_info(source)
    with audio.open_audio(source) as file:
        rate, count, subtype, frames = file.samplerate, file.channels, file.subtype, file.frames
    seconds = frames / rate
    name = item.name
    if name is None and pattern:
        name = pattern.format(
            number=number,
            title=info.title or source.stem,
            library=info.library or "Unknown",
            category=info.category or info.vendor_category or "Uncategorized",
            original=source.stem,
        )
    elif name is None:
        name = source.stem
    new_channels = {"keep": count, "mono": 1, "stereo": 2}[channels]
    if channels == "stereo" and count > 2:
        raise TelescopeError(f"It has {count} channels. Use mono or keep for it.")
    if operations:
        if seconds > audio.MAX_EDIT_SECONDS:
            raise TelescopeError(f"Editing handles up to {audio.MAX_EDIT_SECONDS} s of audio.")
        first = operations[0]
        if isinstance(first, audio.Trim) and first.start >= seconds:
            raise TelescopeError(f"The trim starts after the end. The sound is {seconds:.3f} s.")
    depth = KEPT_DEPTH.get(subtype, 24) if bit_depth == "keep" else bit_depth
    return Job(
        item=item,
        source=source,
        info=info,
        name=audio.clean_name(name),
        rate=rate,
        new_rate=rate if sample_rate == "keep" else sample_rate,
        channels=count,
        new_channels=new_channels,
        subtype=subtype,
        depth=depth,
        seconds=seconds,
    )


# The audio itself


def _edited(job: Job, operations: list[audio.Operation]) -> tuple[Iterator[np.ndarray], int]:
    """The source in blocks, edited if asked, and its channel count.

    Edits need the whole sound in memory. Without them the file is read a block at a time.
    """
    if not operations:

        def read() -> Iterator[np.ndarray]:
            with audio.open_audio(job.source) as file:
                while (block := audio.read_frames(file, BLOCK)).shape[1]:
                    yield block

        return read(), job.channels
    steps = list(operations)
    start, end = 0.0, None
    if isinstance(steps[0], audio.Trim):
        first = steps.pop(0)
        start, end = first.start, first.end
    data, rate = audio.load(job.source, start, end, audio.MAX_EDIT_SECONDS)
    for step in steps:
        data = audio.apply_step(data, rate, step)
        if data.shape[1] > audio.MAX_EDIT_SECONDS * rate:
            raise TelescopeError(f"The result would be longer than {audio.MAX_EDIT_SECONDS} s.")
    blocks = (data[:, i : i + BLOCK] for i in range(0, data.shape[1], BLOCK))
    return blocks, data.shape[0]


def _converted(job: Job, operations: list[audio.Operation], mix: Channels):
    """The sound as it will be written, apart from its level: (channel count, blocks)."""
    blocks, count = _edited(job, operations)
    if mix == "mono" and count > 1:
        blocks, count = (b.mean(axis=0, keepdims=True) for b in blocks), 1
    elif mix == "stereo" and count == 1:
        blocks, count = (np.repeat(b, 2, axis=0) for b in blocks), 2
    return count, dsp.convert_rate(blocks, job.rate, job.new_rate)


@contextlib.contextmanager
def _cache() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "loudness.db", timeout=30)
    try:
        db.execute("CREATE TABLE IF NOT EXISTS measured (key TEXT PRIMARY KEY, result TEXT)")
        with db:
            yield db
    finally:
        db.close()


def _key(job: Job, operations: list[audio.Operation], mix: Channels) -> str:
    stat = job.source.stat()
    steps = [step.model_dump() for step in operations]
    return json.dumps(
        [str(job.source), stat.st_size, stat.st_mtime_ns, steps, mix, job.new_rate],
        sort_keys=True,
    )


def _cached(key: str) -> dict[str, Any] | None:
    with _cache() as db:
        row = db.execute("SELECT result FROM measured WHERE key = ?", [key]).fetchone()
    return json.loads(row[0]) if row else None


def measure(job: Job, operations: list[audio.Operation], mix: Channels) -> dict[str, Any]:
    """Loudness and sample peak of the converted sound, remembered so a repeat call is quick."""
    key = _key(job, operations, mix)
    if found := _cached(key):
        return found
    count, blocks = _converted(job, operations, mix)
    meter = loudness.Meter(job.new_rate, count)
    peak = 0.0
    for block in blocks:
        meter.add(block)
        peak = max(peak, float(np.abs(block).max(initial=0)))
    result = {"lufs": meter.lufs(), "peak": peak, "blocks": meter.blocks().tolist()}
    with _cache() as db:
        db.execute("INSERT OR REPLACE INTO measured VALUES (?, ?)", [key, json.dumps(result)])
    return result


def _write(job: Job, operations, mix: Channels, gain: float, part: Path) -> tuple[float, int]:
    """Write the converted sound at this linear gain. Returns its peak and length in samples."""
    count, blocks = _converted(job, operations, mix)
    random = np.random.default_rng(0)
    scale = {16: 1 << 15, 24: 1 << 23}.get(job.depth)
    peak, length = 0.0, 0
    with soundfile.SoundFile(
        part, "w", job.new_rate, count, SUBTYPES[job.depth], format="WAV"
    ) as file:
        for block in blocks:
            if gain != 1:
                block = block * np.float32(gain)
            peak = max(peak, float(np.abs(block).max(initial=0)))
            length += block.shape[1]
            frames = block.T
            if scale:
                values = frames.astype(np.float64) * scale
                if job.depth == 16:  # triangular dither, one step each way
                    values += random.random(values.shape) - random.random(values.shape)
                values = np.clip(np.rint(values), -scale, scale - 1)
                if job.depth == 16:
                    frames = values.astype(np.int16)
                else:
                    frames = values.astype(np.int32) << 8
            file.write(frames)
    return peak, length


def _export_one(
    job: Job,
    operations: list[audio.Operation],
    mix: Channels,
    folder: Path,
    match: MatchLoudness | None,
    target: float | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    gain_db = 0.0
    if match:
        if target is None:
            raise TelescopeError(
                "Every sound is silent or unreadable, so there's no level to match."
            )
        found = measure(job, operations, mix)
        if found["lufs"] is None:
            raise TelescopeError("It's silent, so its loudness can't be matched.")
        room = float(match.ceiling_db - 20 * np.log10(found["peak"]))
        blocks = np.array(found["blocks"])
        # Correct the gain a few times, since the silence gate makes loudness not quite linear.
        wanted = target - found["lufs"]
        for _ in range(3):
            wanted += target - (loudness.gated(blocks, wanted) or target)
        gain_db = min(wanted, room)
        result["lufs"] = round(loudness.gated(blocks, gain_db) or found["lufs"] + gain_db, 1)
        result["gain_db"] = round(gain_db, 2)
        if wanted - gain_db > 0.05:
            result["short_by_lu"] = round(target - result["lufs"], 1)
    copy = not operations and not job.converts and abs(gain_db) < 0.05
    suffix = job.source.suffix if copy else ".wav"
    part = folder / f".{uuid.uuid4().hex}{suffix}"
    try:
        if copy:
            shutil.copyfile(job.source, part)
            length, rate = None, job.rate
        else:
            gain = 10 ** (gain_db / 20)
            peak, length = _write(job, operations, mix, gain, part)
            if peak > 1 and job.depth != "32f":
                _write(job, operations, mix, gain * 10 ** (-0.1 / 20) / peak, part)
                result["note"] = "Too loud for this bit depth, so it was turned down to -0.1 dB."
            copy_metadata(job.source, part)
            rate = job.new_rate
        path = audio.publish(part, folder, job.name, suffix)
    finally:
        part.unlink(missing_ok=True)
    asked = job.item.name
    if asked is not None and path.stem != asked and path.stem != asked.removesuffix(".wav"):
        result["name_changed_from"] = asked
    return {
        "path": str(path),
        "seconds": round(job.seconds if length is None else length / rate, 3),
        "copied_unchanged": copy,
        **result,
    }


# The list for license records


def _rights(source: Path) -> tuple[str, str]:
    """The originator and copyright or rights text a WAV file carries."""
    originator = rights = ""
    if source.suffix.lower() not in (".wav", ".wave"):
        return originator, rights

    def text(raw: bytes) -> str:
        raw = raw.split(b"\0", 1)[0]
        try:
            return raw.decode("utf-8").strip()
        except UnicodeDecodeError:
            return raw.decode("cp1252", errors="replace").strip()

    notes: dict[bytes, str] = {}
    for name, raw in read_chunks(source, (b"bext", b"LIST")):
        if name == b"bext":
            originator = text(raw[256:288])
        elif raw[:4] == b"INFO":
            position = 4
            while position + 8 <= len(raw):
                key, size = struct.unpack("<4sI", raw[position : position + 8])
                notes[key] = text(raw[position + 8 : position + 8 + size])
                position += 8 + size + (size & 1)
    # IARL holds the full rights statement and ICOP the copyright line.
    rights = "; ".join(dict.fromkeys(filter(None, [notes.get(b"ICOP"), notes.get(b"IARL")])))
    return originator, rights


def _cell(value: Any) -> Any:
    """Stop a spreadsheet from running a tag as a formula."""
    return f"'{value}" if isinstance(value, str) and value.startswith(("=", "+", "@")) else value


def _new_list(folder: Path) -> Path:
    number = 1
    while True:
        path = folder / ("export list.csv" if number == 1 else f"export list ({number}).csv")
        try:
            with open(path, "x", encoding="utf-8-sig", newline="") as file:
                csv.writer(file).writerow(CSV_HEADER)
            library.record_export(path)
            return path
        except FileExistsError:
            number += 1


def _continued_list(path: str, folder: Path) -> Path:
    """A list this server started earlier, so that one export ends up in one list."""
    found = library.resolve(path)
    ours = found.suffix.lower() == ".csv" and found.parent.resolve() == folder
    if ours:
        with open(found, encoding="utf-8-sig", newline="") as file:
            ours = next(csv.reader(file), None) == CSV_HEADER
    if not ours:
        raise TelescopeError("append_to_list only takes the list_path from an earlier export.")
    return found


def _add_row(listing: Path, job: Job, path: str) -> None:
    info = job.info
    category = "-".join(filter(None, [info.category, info.subcategory]))
    row = [Path(path).name, job.source.name, info.library, category or info.vendor_category]
    row += [round(job.seconds, 3), *_rights(job.source)]
    with open(listing, "a", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow([_cell(value) for value in row])


# The whole batch


def export(
    sounds: list[ExportItem],
    output_folder: str | None = None,
    subfolder: str | None = None,
    sample_rate: SampleRate = "keep",
    bit_depth: BitDepth = "keep",
    channels: Channels = "keep",
    name_pattern: str | None = None,
    operations: list[audio.Operation] | None = None,
    match_loudness: MatchLoudness | None = None,
    write_list: bool = False,
    append_to_list: str | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    operations = operations or []
    match = match_loudness
    if not sounds:
        raise TelescopeError("List at least one sound.")
    if match and match.target_lufs is not None and match.like is not None:
        raise TelescopeError("Give either target_lufs or like. They can't be combined.")
    if name_pattern is not None:
        _check_pattern(name_pattern)
    folder = audio.resolve_output_folder(output_folder)
    if subfolder is not None:
        try:
            cleaned = audio.clean_name(subfolder)
        except TelescopeError:
            cleaned = None
        if cleaned != subfolder:
            raise TelescopeError(
                f"subfolder must be one plain folder name, without slashes. Got {subfolder!r}."
            )
        inner = folder / subfolder
        if inner.exists() and (not inner.is_dir() or inner.resolve().parent != folder):
            raise TelescopeError(f"{inner} isn't an ordinary folder inside {folder}.")
    else:
        inner = folder
    listing = _continued_list(append_to_list, inner) if append_to_list else None

    width = max(2, len(str(len(sounds))))
    results: list[dict[str, Any]] = []
    jobs: list[Job] = []

    def failed(item: ExportItem, error: Exception) -> None:
        results.append({"sound": item.sound, "error": str(error) or type(error).__name__})

    for number, item in enumerate(sounds, 1):
        try:
            jobs.append(
                _plan(
                    item,
                    f"{number:0{width}d}",
                    name_pattern,
                    sample_rate,
                    bit_depth,
                    channels,
                    operations,
                )
            )
        except Exception as error:  # noqa: BLE001 - one bad item must not lose the rest
            failed(item, error)

    pace = 0.02  # seconds of work per second of audio, raised to the slowest seen
    worked = False

    def fits(job: Job) -> bool:
        return not worked or time.monotonic() - started + pace * job.seconds < TIME_BUDGET

    def timed(job: Job, work):
        nonlocal pace, worked
        before = time.monotonic()
        try:
            return work()
        finally:
            worked = True
            if job.seconds > 5:
                pace = max(pace, (time.monotonic() - before) / job.seconds)

    again: dict[str, Any] = {
        "sample_rate": sample_rate,
        "bit_depth": bit_depth,
        "channels": channels,
        "operations": [step.model_dump() for step in operations],
        "output_folder": str(folder),
        "subfolder": subfolder,
        "name_pattern": name_pattern,
        "write_list": write_list,
    }

    target = match.target_lufs if match else None
    if match and target is None:
        # Every level has to be known before the first file can be written.
        if match.like is not None:
            reference = _plan(
                ExportItem(sound=match.like), "1", None, sample_rate, bit_depth, channels,
                operations,
            )  # fmt: skip
            target = timed(reference, lambda: measure(reference, operations, channels))["lufs"]
            if target is None:
                raise TelescopeError("The sound given as like is silent.")
        else:
            levels = []
            for done, job in enumerate(jobs):
                try:
                    found = _cached(_key(job, operations, channels))
                    if found is None:
                        if not fits(job):
                            return {
                                "exported": 0,
                                "note": f"Measured {done} of {len(jobs)} sounds and ran out of "
                                "time. Nothing is written yet. Call again with continue_with.",
                                "continue_with": {
                                    **again,
                                    "sounds": [s.model_dump() for s in sounds],
                                    "match_loudness": match.model_dump(),
                                    "append_to_list": append_to_list,
                                },
                            }
                        found = timed(job, lambda job=job: measure(job, operations, channels))
                except Exception:  # noqa: BLE001, S112 - reported when its turn to be written comes
                    continue
                if found["lufs"] is not None:
                    levels.append(found["lufs"])
            if levels:
                target = statistics.median(levels)

    if jobs and subfolder is not None:
        inner.mkdir(exist_ok=True)
    remaining: list[Job] = []
    exported = 0
    for index, job in enumerate(jobs):
        if not fits(job):
            remaining = jobs[index:]
            break
        try:
            done = timed(
                job,
                lambda job=job: _export_one(job, operations, channels, inner, match, target),
            )
        except Exception as error:  # noqa: BLE001 - one bad item must not lose the rest
            failed(job.item, error)
            continue
        exported += 1
        if write_list:
            listing = listing or _new_list(inner)
            _add_row(listing, job, done["path"])
        results.append({"sound": job.item.sound, **done})

    response: dict[str, Any] = {
        "folder": str(inner),
        "exported": exported,
        "failed": sum("error" in item for item in results),
        "results": results,
    }
    if match and target is not None:
        response["target_lufs"] = round(target, 2)
    if listing:
        response["list_path"] = str(listing)
    if remaining:
        response["note"] = (
            f"{len(remaining)} sounds are left because of the time limit. Call export_sounds "
            "again with continue_with as its arguments."
        )
        response["continue_with"] = {
            **again,
            # Names are fixed now, so numbering carries on where it was.
            "sounds": [{"sound": job.item.sound, "name": job.name} for job in remaining],
            "match_loudness": None
            if not match or target is None
            else {"target_lufs": target, "ceiling_db": match.ceiling_db},
            "append_to_list": str(listing) if listing else None,
        }
    return response
