"""Write a cue sheet out as files that drop into an editor: stems, cue files and a cue list.

Stems are mixed and written a block at a time, so their length doesn't decide the memory used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections import OrderedDict
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
import soundfile

from . import TelescopeError, audio, compose, cuesheet, dsp, export, library, looping, timecode
from .metadata import copy_metadata, read_info

TIME_BUDGET = 45.0  # seconds of work per call, under the 60 s some clients allow
BLOCK = 1 << 18
MAX_TIMELINE_SECONDS = 4 * 3600
MAX_FILE_BYTES = 4_200_000_000  # a WAV can't pass 4 GB
SOURCE_CACHE_BYTES = 400_000_000
SILENT = 1e-5
AMBIENCE_FADE = 0.5
CUT_FADE = 0.05
TRIMMED_HEAD_FADE = 0.01
MARKER = "NOT FINISHED.txt"

SampleRate = Literal[44100, 48000, 96000]
BitDepth = Literal[16, 24, "32f"]
BYTES = {16: 2, 24: 3, "32f": 4}
CSV_HEADER = [
    "cue", "timecode", "start_seconds", "file_timecode", "file_start_seconds", "track",
    "description", "file", "source_file", "library", "rights", "change", "note",
]  # fmt: skip


class _Sources:
    """Sounds at the export's sample rate, the most recently used ones kept in memory."""

    def __init__(self, rate: int) -> None:
        self.rate = rate
        self.kept: OrderedDict[tuple, Any] = OrderedDict()

    def _keep(self, key: tuple, value, size: int):
        self.kept[key] = value, size
        while len(self.kept) > 1 and sum(s for _, s in self.kept.values()) > SOURCE_CACHE_BYTES:
            self.kept.popitem(last=False)
        return value

    def info(self, path: Path) -> tuple[int, int]:
        """Channels, and length in samples at the export's rate."""
        with audio.open_audio(path) as file:
            if file.channels > 2:
                raise TelescopeError("Only mono and stereo sounds can be spotted.")
            return file.channels, math.ceil(file.frames * Fraction(self.rate, file.samplerate))

    def load(self, path: Path, frames: int) -> np.ndarray:
        """The first frames samples of the sound."""
        if frames > audio.MAX_EDIT_SECONDS * self.rate:
            raise TelescopeError(
                f"It needs more than {audio.MAX_EDIT_SECONDS} s of the sound. Give the cue an "
                "earlier 'until', or cut a part out with edit_sound."
            )
        key = (path, frames)
        if key in self.kept:
            self.kept.move_to_end(key)
            return self.kept[key][0]
        with audio.open_audio(path) as file:

            def read():
                while (block := audio.read_frames(file, BLOCK)).shape[1]:
                    yield block

            out = np.empty((file.channels, frames), dtype=np.float32)
            filled = 0
            for block in dsp.convert_rate(read(), file.samplerate, self.rate):
                count = min(block.shape[1], frames - filled)
                out[:, filled : filled + count] = block[:, :count]
                filled += count
                if filled == frames:
                    break
        out = out[:, :filled]
        return self._keep(key, out, out.nbytes)

    def looped(self, path: Path, length: int) -> tuple[list[np.ndarray], dict]:
        """A sound extended to length samples, as a list of stretches."""
        key = (path, "loop", length)
        if key in self.kept:
            self.kept.move_to_end(key)
            return self.kept[key][0]
        data = self.load(path, self.info(path)[1])
        parts, report = looping.pieces(data, self.rate, length)
        joins = {id(part): part.nbytes for part in parts if part.base is None}
        size = data.nbytes + sum(joins.values())
        return self._keep(key, (parts, report), size)


def _slice(parts: list[np.ndarray], first: int, last: int) -> np.ndarray:
    """Samples first to last of the stretches laid end to end, as a new array."""
    out = np.zeros((parts[0].shape[0], last - first), dtype=np.float32)
    position = 0
    for part in parts:
        end = position + part.shape[1]
        if end > first and position < last:
            a, b = max(first, position), min(last, end)
            out[:, a - first : b - first] = part[:, a - position : b - position]
        position = end
        if position >= last:
            break
    return out


class _Clip:
    """One cue file: where it sits on the timeline, and its audio with gain and fades."""

    def __init__(self, sources: _Sources, entry: dict[str, Any]) -> None:
        self.sources = sources
        self.entry = entry
        self.start: int = entry["start"]
        self.length: int = entry["length"]
        self.channels: int = entry["channels"]

    def _parts(self) -> list[np.ndarray]:
        path = Path(self.entry["source"])
        sound = self.length - self.entry["pad"]
        if self.entry["looped"]:
            return self.sources.looped(path, sound)[0]
        return [self.sources.load(path, self.entry["head"] + sound)]

    def read(self, first: int, last: int) -> np.ndarray:
        """Samples first to last of the file, shaped (channels, samples)."""
        out = np.zeros((self.channels, last - first), dtype=np.float32)
        pad, head = self.entry["pad"], self.entry["head"]
        a, b = max(first, pad), min(last, self.length)
        if b <= a:
            return out
        data = _slice(self._parts(), head + a - pad, head + b - pad)
        data *= np.float32(10 ** (self.entry["gain_db"] / 20))
        index = np.arange(a - pad, b - pad)
        total = self.length - pad
        for length, position in (
            (self.entry["fade_in"], index),
            (self.entry["fade_out"], total - 1 - index),
        ):
            inside = position < length
            if inside.any():
                step = np.pi / 2 / max(1, length - 1)
                data[:, inside] *= np.sin(position[inside] * step).astype(np.float32)
        out[:, a - first : b - first] = data
        return out


def _layout(
    sources: _Sources, cue: dict[str, Any], path: Path, settings: dict[str, Any]
) -> dict[str, Any]:
    """Work out where a cue's file starts, how long it is and how it's trimmed and faded."""
    rate, frame_rate = sources.rate, settings["frame_rate"]

    def sample(frames: int) -> int:
        return timecode.sample_at(frames - settings["start"], frame_rate, rate)

    channels, available = sources.info(path)
    if not available:
        raise TelescopeError("It has no audio.")
    at = sample(cue["at"])
    until = cue["until"]
    if until is None and cue["track"] == "ambience":
        until = settings["end"]
    end = None if until is None else sample(until)
    notes: list[str] = []
    looped = False
    wanted = None if end is None else end - at
    align = cue["align"]
    if cue["track"] == "ambience" and wanted is not None and wanted > available:
        try:
            _, report = sources.looped(path, wanted)
            looped = True
            if "warning" in report:
                notes.append(report["warning"])
            notes.append(
                f"Extended from {available / rate:.1f} s to {wanted / rate:.1f} s with "
                f"{report['join_count']} joins."
            )
            if align == "peak":
                align = "start"
                notes.append("An extended ambience starts at 'at', so align peak wasn't used.")
        except TelescopeError as error:
            notes.append(f"It couldn't be extended, so it plays once and stops early. {error}")

    anchor = 0
    if align == "peak":
        anchor = compose.loudest_sample(sources.load(path, available), rate)
    natural = at - anchor
    head = max(0, -natural)
    natural = max(0, natural)
    # Editors place files on whole frames, so start on the frame before and pad with silence.
    frame = int(Fraction(natural, rate) * timecode.RATES[frame_rate])
    while timecode.sample_at(frame + 1, frame_rate, rate) <= natural:
        frame += 1
    while timecode.sample_at(frame, frame_rate, rate) > natural:
        frame -= 1
    start = timecode.sample_at(frame, frame_rate, rate)
    pad = natural - start

    sound = (wanted if looped else available) - head
    cut = False
    if end is not None:
        room = end - natural
        cut = sound > room or looped
        if not looped and sound > room:
            notes.append("It was cut at 'until'.")
        elif not looped and sound < room:
            notes.append(f"It ends {(room - sound) / rate:.2f} s before 'until'.")
        sound = min(sound, room)
    if sound <= 0:
        raise TelescopeError("Nothing of it falls between the timeline's start and 'until'.")

    ambient = cue["track"] == "ambience" and until is not None
    fade_in, fade_out = (
        cue[key] if cue[key] is not None else AMBIENCE_FADE if ambient else 0.0
        for key in ("fade_in", "fade_out")
    )
    if head:
        notes.append(
            f"Its peak is too close to the start of the timeline, so the first {head / rate:.3f} s "
            "were cut with a short fade."
        )
        fade_in = max(fade_in, TRIMMED_HEAD_FADE)
    if cut and not fade_out and not looped:
        fade_out = CUT_FADE
        notes.append(f"A {CUT_FADE} s fade out softens the cut.")
    return {
        "source": str(path),
        "start": start,
        "frame": frame + settings["start"],
        "pad": pad,
        "head": head,
        "length": pad + sound,
        "channels": channels,
        "looped": looped,
        "gain_db": cue["gain_db"],
        "fade_in": min(sound, round(fade_in * rate)),
        "fade_out": min(sound, round(fade_out * rate)),
        "notes": notes,
    }


def _peak_of(read: Callable[[int, int], np.ndarray], first: int, last: int) -> float:
    peak = 0.0
    for block in range(first, last, BLOCK):
        peak = max(peak, audio._peak(read(block, min(last, block + BLOCK))))
    return peak


def _mixer(clips: list[_Clip], channels: int) -> Callable[[int, int], np.ndarray]:
    def read(first: int, last: int) -> np.ndarray:
        mix = np.zeros((channels, last - first), dtype=np.float32)
        for clip in clips:
            a, b = max(first, clip.start), min(last, clip.start + clip.length)
            if b > a:
                mix[:, a - first : b - first] += clip.read(a - clip.start, b - clip.start)
        return mix

    return read


def _overlaps(clips: list[_Clip]) -> list[tuple[int, int]]:
    """The stretches of the timeline where two or more of these clips sound."""
    spans, reach = [], 0
    for clip in sorted(clips, key=lambda clip: clip.start):
        end = clip.start + clip.length
        a, b = clip.start, min(end, reach)
        if b > a:
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b))
            else:
                spans.append((a, b))
        reach = max(reach, end)
    return spans


class _Budget:
    """Stops long work between steps, after at least one step per call."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.worked = False

    def spent(self) -> bool:
        return self.worked and time.monotonic() - self.started > TIME_BUDGET


def _write(
    target: Path,
    frames: int,
    channels: int,
    rate: int,
    depth: int | str,
    read: Callable[[int, int], np.ndarray],
    budget: _Budget,
    tags_from: Path | None = None,
) -> bool:
    """Write a WAV block by block. False means time ran out and a later call carries on."""
    if target.exists():
        return True
    part = target.with_name(f".{target.name}.part")
    file = None
    done = 0
    if part.exists():
        try:
            file = soundfile.SoundFile(part, "r+")
            done = min(file.frames, frames) // BLOCK * BLOCK
            file.seek(done)
        except soundfile.LibsndfileError:
            file = None
    if file is None:
        done = 0
        file = soundfile.SoundFile(part, "w", rate, channels, export.SUBTYPES[depth], format="WAV")
    with file:
        for first in range(done, frames, BLOCK):
            if budget.spent():
                return False
            block = read(first, min(frames, first + BLOCK))
            file.write(export.file_values(block, depth, np.random.default_rng(first)))
            budget.worked = True
    if tags_from is not None:
        copy_metadata(tags_from, part)
    os.replace(part, target)
    library.record_export(target)
    return True


def _safe(text: str, limit: int = 60) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    return " ".join(text.split())[:limit].strip(" .")


class _Plan:
    """Everything an export will write, measured before anything is written."""

    def __init__(self, sheet: str, data: dict[str, Any], rate: int, depth: int | str) -> None:
        self.sheet, self.data, self.rate, self.depth = sheet, data, rate, depth
        self.settings = data["settings"]
        self.clock = cuesheet.Clock(self.settings)
        self.sources = _Sources(rate)
        self.problems: list[str] = []
        self.items: list[dict[str, Any]] = []  # one per cue file, alternates included
        stats = []
        for number, cue in cuesheet.ordered(data):
            if cue["sound"] is None:
                self.problems.append(f"Cue {number} has no sound yet.")
            for index, stored in enumerate([cue["sound"], *cue["alternates"]]):
                if stored is None:
                    continue
                who = f"Cue {number}" + (f" alternate {index}" if index else "")
                try:
                    path = library.resolve(stored)
                    stat = path.stat()
                except (TelescopeError, OSError) as error:
                    self.problems.append(f"{who}: {error}")
                    continue
                stats.append([stored, stat.st_size, stat.st_mtime_ns])
                self.items.append(
                    {"cue": number, "data": cue, "index": index, "path": path, "who": who}
                )
        text = json.dumps([sheet, data, stats, rate, depth, BLOCK], sort_keys=True)
        self.fingerprint = hashlib.sha256(text.encode()).hexdigest()
        with cuesheet.store() as db:
            row = db.execute(
                "SELECT data FROM measured WHERE fingerprint = ?", [self.fingerprint]
            ).fetchone()
        self.measured: dict[str, Any] = json.loads(row["data"]) if row else {}

    def _remember(self) -> None:
        with cuesheet.store() as db:
            db.execute(
                "INSERT OR REPLACE INTO measured VALUES (?, ?)",
                [self.fingerprint, json.dumps(self.measured)],
            )

    def measure(self, budget: _Budget) -> bool:
        """Lay out every cue and find every peak. False means there's more to do."""
        for item in self.items:
            key = f"{item['cue']}#{item['index']}"
            if key not in self.measured:
                if budget.spent():
                    return False
                try:
                    entry = _layout(self.sources, item["data"], item["path"], self.settings)
                    clip = _Clip(self.sources, entry)
                    entry["peak"] = _peak_of(clip.read, 0, clip.length)
                    if entry["peak"] < SILENT:
                        entry = {"error": "It's silent."}
                except (TelescopeError, soundfile.LibsndfileError, ValueError) as error:
                    entry = {"error": str(error)}
                self.measured[key] = entry
                self._remember()
                budget.worked = True
            item["entry"] = self.measured[key]
        self.cues = [i for i in self.items if i["index"] == 0 and "error" not in i["entry"]]
        self.alternates = [i for i in self.items if i["index"] and "error" not in i["entry"]]
        self.problems += [
            f"{i['who']} was left out: {i['entry']['error']}"
            for i in self.items
            if "error" in i["entry"]
        ]
        self.tracks = {}
        for track in cuesheet.TRACKS:
            clips = [
                _Clip(self.sources, i["entry"]) for i in self.cues if i["data"]["track"] == track
            ]
            if clips:
                channels = max(clip.channels for clip in clips)
                for clip in clips:
                    clip.channels = channels
                self.tracks[track] = (channels, clips)
        end = self.settings["end"]
        ends = [clip.start + clip.length for _, clips in self.tracks.values() for clip in clips]
        picture = None
        if end is not None:
            picture = timecode.sample_at(
                end - self.settings["start"], self.settings["frame_rate"], self.rate
            )
        self.length = max([picture or 0, *ends])
        self.overrun = 0 if picture is None else max(0, self.length - picture)
        if self.length > MAX_TIMELINE_SECONDS * self.rate:
            raise TelescopeError(
                f"The timeline is {self.length / self.rate / 3600:.1f} hours long, and the most is "
                "4. Check timeline_start and the cue times, or split the sheet."
            )
        for track, (channels, clips) in self.tracks.items():
            key = f"stem {track}"
            if key not in self.measured:
                if budget.spent():
                    return False
                mix = _mixer(clips, channels)
                self.measured[key] = max(
                    (_peak_of(mix, a, b) for a, b in _overlaps(clips)), default=0.0
                )
                self._remember()
                budget.worked = True
        peaks = [i["entry"]["peak"] for i in self.cues + self.alternates]
        peaks += [self.measured[f"stem {track}"] for track in self.tracks]
        peak = max(peaks, default=0.0)
        self.factor = 1.0
        if peak > 1 and self.depth != "32f":
            self.factor = 10 ** (-0.1 / 20) / peak
        return True

    def lowered(self) -> dict[str, Any]:
        if self.factor == 1:
            return {}
        return {
            "lowered_by_db": round(-20 * math.log10(self.factor), 2),
            "lowered_note": "Something would have clipped, so every file was lowered by this much.",
        }

    def warnings(self) -> list[str]:
        found = cuesheet.start_warnings(self.data)
        for item in self.cues + self.alternates:
            found += [f"{item['who']}: {note}" for note in item["entry"]["notes"]]
        if self.overrun:
            found.append(
                f"Sounds run {self.overrun / self.rate:.2f} s past timeline_end, so the stems are "
                "that much longer."
            )
        return found

    def size(self) -> int:
        """Bytes the export takes on disk."""
        per_sample = BYTES[self.depth]
        stems = [self.length * channels for channels, _ in self.tracks.values()]
        files = [i["entry"]["length"] * i["entry"]["channels"] for i in self.cues + self.alternates]
        if stems and max(stems + files) * per_sample > MAX_FILE_BYTES:
            raise TelescopeError(
                "A stem would pass the 4 GB a WAV file can hold. Use a lower sample_rate or "
                "bit_depth, or split the sheet."
            )
        return sum(stems + files) * per_sample

    def check_space(self, folder: Path, written: int = 0) -> None:
        need = self.size() - written
        free = shutil.disk_usage(folder).free
        if need > free * 0.95:
            raise TelescopeError(
                f"This needs {need / 1e9:.1f} GB and the disk at {folder} has {free / 1e9:.1f} GB "
                "free. Free some space or choose another output_folder."
            )

    def names(self, item: dict[str, Any]) -> str:
        """The file's path inside the version folder."""
        cue, entry = item["data"], item["entry"]
        number = item["cue"].zfill(3) if item["cue"].isdigit() else item["cue"]
        label = self.clock.label(cue["at"]).replace(":", "-").replace(";", "-")
        text = _safe(cue["description"] or Path(entry["source"]).stem)
        if item["index"]:
            return f"Alternates/{_safe(number, 12)} alt{item['index']} {label} {text}.wav"
        return f"Cues/{_safe(number, 12)} {label} {text}.wav"

    def seconds(self, frames: int) -> Fraction:
        return (frames - self.settings["start"]) / timecode.RATES[self.settings["frame_rate"]]

    def snapshot(self) -> dict[str, list]:
        return {
            number: [str(self.seconds(cue["at"])), str(cue["until"]), cue["sound"]]
            for number, cue in self.data["cues"].items()
        }

    def changes(self, previous: dict[str, list] | None) -> dict[str, str]:
        result = {}
        for number, (at, until, sound) in self.snapshot().items():
            if previous is None or number not in previous:
                result[number] = "new"
                continue
            old_at, old_until, old_sound = previous[number]
            found = [] if (at, until) == (old_at, old_until) else ["moved"]
            found += [] if sound == old_sound else ["replaced"]
            result[number] = ", ".join(found) or "unchanged"
        return result

    def rows(self) -> list[dict[str, Any]]:
        """One row per cue, in time order, for the result and the CSV."""
        made = {item["cue"]: item for item in self.cues}
        rows = []
        for number, cue in cuesheet.ordered(self.data):
            row: dict[str, Any] = {
                "cue": number,
                "timecode": self.clock.label(cue["at"]),
                "start_seconds": round(float(self.seconds(cue["at"])), 6),
                "track": cue["track"],
                "description": cue["description"],
            }
            if item := made.get(number):
                entry = item["entry"]
                row["file"] = self.names(item)
                row["file_timecode"] = self.clock.label(entry["frame"])
                row["file_start_seconds"] = round(entry["start"] / self.rate, 6)
            rows.append(row)
        return rows


def _previous(sheet: str) -> dict[str, list] | None:
    with cuesheet.store() as db:
        row = db.execute(
            "SELECT cues FROM exports WHERE sheet = ? AND finished = 1 ORDER BY id DESC LIMIT 1",
            [sheet],
        ).fetchone()
    return json.loads(row["cues"]) if row else None


def _version_folder(plan: _Plan, parent: Path) -> tuple[Path, int, list[str]]:
    """The unfinished folder of this same export, or a new one with the next number."""
    notes = []
    with cuesheet.store() as db:
        rows = db.execute(
            "SELECT * FROM exports WHERE sheet = ? AND finished = 0 ORDER BY id DESC", [plan.sheet]
        ).fetchall()
    for row in rows:
        folder = Path(row["folder"])
        if folder.parent == parent and (folder / MARKER).is_file():
            if row["fingerprint"] == plan.fingerprint:
                return folder, row["id"], notes
            notes.append(
                f"{folder.name} is unfinished and the sheet or options have changed since, so it "
                "was left as it is."
            )
            break
    base = _safe(plan.sheet, 70) or "Timeline"
    pattern = re.compile(re.escape(base) + r" v(\d+)", re.IGNORECASE)
    taken = [int(m[1]) for p in parent.iterdir() if (m := pattern.fullmatch(p.name))]
    number = max(taken, default=0)
    while True:
        number += 1
        folder = parent / f"{base} v{number:02d}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            continue
    (folder / MARKER).write_text(
        "This export isn't finished. Run export_timeline again to complete it.\n", encoding="utf-8"
    )
    with cuesheet.store() as db:
        cursor = db.execute(
            "INSERT INTO exports (sheet, folder, fingerprint) VALUES (?, ?, ?)",
            [plan.sheet, str(folder), plan.fingerprint],
        )
    return folder, cursor.lastrowid, notes


def _write_list(plan: _Plan, target: Path, changes: dict[str, str]) -> None:
    if target.exists():
        return
    made = {item["cue"]: item for item in plan.cues}
    part = target.with_name(f".{target.name}.part")
    with open(part, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_HEADER)
        for row in plan.rows():
            number = row["cue"]
            source = plan.data["cues"][number]["sound"]
            row["change"] = changes[number]
            row["source_file"] = Path(source).name if source else ""
            if number in made:
                path = made[number]["path"]
                row["library"] = read_info(path).library
                row["rights"] = "; ".join(filter(None, export._rights(path)))
            else:
                row["note"] = "Left out of this export."
            writer.writerow([export._cell(row.get(key, "")) for key in CSV_HEADER])
    os.replace(part, target)
    library.record_export(target)


def export_timeline(
    sheet: str,
    output_folder: str | None = None,
    sample_rate: SampleRate = 48000,
    bit_depth: BitDepth = 24,
    check_only: bool = False,
) -> dict[str, Any]:
    budget = _Budget()
    name, data = cuesheet.load(sheet)
    if not data["cues"]:
        raise TelescopeError("The sheet has no cues yet. Add some with edit_cue_sheet.")
    parent = audio.resolve_output_folder(output_folder)
    plan = _Plan(name, data, sample_rate, bit_depth)
    again: dict[str, Any] = {
        "sheet": name,
        "output_folder": str(parent),
        "sample_rate": sample_rate,
        "bit_depth": bit_depth,
        "check_only": check_only,
    }

    def later(note: str, **extra: Any) -> dict[str, Any]:
        return {
            "finished": False,
            **extra,
            "note": f"{note} Call export_timeline again with continue_with as its arguments.",
            "continue_with": again,
        }

    if not plan.measure(budget):
        return later("Still measuring the sounds. Nothing is written yet.")
    if not plan.cues:
        raise TelescopeError("No cue can be exported. " + " ".join(plan.problems))
    changes = plan.changes(_previous(name))
    removed = sorted(set(_previous(name) or {}) - set(data["cues"]))
    summary: dict[str, Any] = {
        "sheet": name,
        "length_seconds": round(plan.length / plan.rate, 3),
        "starts_at": plan.clock.label(plan.clock.start),
        "frame_rate": plan.clock.rate,
        "sample_rate": sample_rate,
        "bit_depth": bit_depth,
        "size_mb": round(plan.size() / 1e6, 1),
        **plan.lowered(),
        "problems": plan.problems,
        "warnings": plan.warnings(),
    }
    if removed:
        summary["removed_since_last_version"] = removed
    if check_only:
        plan.check_space(parent)
        rows = [{**row, "change": changes[row["cue"]]} for row in plan.rows()]
        return {
            "check_only": True,
            **summary,
            "stems": [f"Stems/{track.title()}.wav" for track in plan.tracks],
            "cues": rows,
        }

    folder, export_id, notes = _version_folder(plan, parent)
    summary["warnings"] += notes
    written = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    plan.check_space(folder, written)
    for inner in ("Stems", "Cues", "Alternates"):
        if inner != "Alternates" or plan.alternates:
            (folder / inner).mkdir(exist_ok=True)

    jobs: list[tuple[Path, int, int, Callable, Path | None]] = []
    for item in plan.cues + plan.alternates:
        clip = _Clip(plan.sources, item["entry"])
        jobs.append(
            (folder / plan.names(item), clip.length, clip.channels, clip.read, item["path"])
        )
    for track, (channels, clips) in plan.tracks.items():
        target = folder / "Stems" / f"{track.title()}.wav"
        jobs.append((target, plan.length, channels, _mixer(clips, channels), None))

    def scaled(read: Callable) -> Callable:
        if plan.factor == 1:
            return read
        return lambda first, last: read(first, last) * np.float32(plan.factor)

    try:
        for number, (target, frames, channels, read, tags) in enumerate(jobs):
            if not _write(
                target, frames, channels, sample_rate, bit_depth, scaled(read), budget, tags
            ):
                return later(
                    f"{number} of {len(jobs)} files are written and the time for one call ran out.",
                    folder=str(folder),
                )
        _write_list(plan, folder / "cue list.csv", changes)
    except (OSError, soundfile.LibsndfileError) as error:
        raise TelescopeError(
            f"Couldn't write to {folder}: {error}. What's there is kept, and calling again "
            "carries on."
        ) from error
    (folder / MARKER).unlink(missing_ok=True)
    with cuesheet.store() as db:
        db.execute(
            "UPDATE exports SET finished = 1, cues = ? WHERE id = ?",
            [json.dumps(plan.snapshot()), export_id],
        )
    return {
        "finished": True,
        "folder": str(folder),
        **summary,
        "stems": [f"Stems/{track.title()}.wav" for track in plan.tracks],
        "cue_list": str(folder / "cue list.csv"),
        "cues": [{**row, "change": changes[row["cue"]]} for row in plan.rows()],
        "alternates": [plan.names(item) for item in plan.alternates],
    }
