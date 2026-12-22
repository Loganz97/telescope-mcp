"""Find sounds that resemble a reference, from the audio and from their tags.

Each sound is reduced to a short list of numbers: the level in 24 mel-spaced bands and how much
each one moves, brightness, noisiness, the shape of the envelope, length, stereo width and the
number of events. Tags, and what a listening model wrote about both sounds, then adjust the order.
Every number is replaced by its rank across the library, so none of them
dominates because of its units.

When search by sound is set up, the model's vectors (see vectors) replace the distance between
measurements for the sounds that have one. The measurements still do the steering and the reasons.

Measurements are kept in their own file, similarity.db, keyed by path, size and modification
time. Reading a whole large library takes far longer than one tool call may run, so each call
measures what it can in its time budget, starting with the likeliest candidates.
"""

from __future__ import annotations

import math
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np

from . import TelescopeError, audio, config, heard, library, vectors
from .metadata import read_info

# Raise this when a measurement changes, so that stored ones are made again.
VERSION = 1
SCAN_SECONDS = 30.0
# Scaling needs a spread of sounds, so even a narrow search measures at least this many.
MIN_MEASURED = 200
WHOLE_SECONDS = 12.0
OPENING_SECONDS = 6.0
WINDOW_SECONDS = 2.0
BANDS = 24
# How far apart sounds with no tags in common are, next to a measured distance of about 1. Tags find
# related sounds far better than the measurements do. Up to about 20 scored higher still on very
# well-tagged sounds, and 5 to 20 were level once half the tags were dropped or replaced.
TAG_WEIGHT = 7.0
# The distance between vectors is smaller and says much more, so everything else is scaled down.
SOUND_SCALE = vectors.TAG_GAP / TAG_WEIGHT
# How far identical listening tags can move a sound up, next to the same tags in its metadata.
HEARD_WEIGHT = 1.5
# The same when metadata tags are ignored, next to a measured distance.
HEARD_ALONE = 1.2
# While steering, the measurements keep a small say, since vectors barely notice length and hits.
STEER_WEIGHT = 0.1

Steer = Literal["darker", "brighter", "shorter", "longer", "punchier", "softer"]
MatchOn = Literal["sound_and_tags", "sound_only"]
OPPOSITES = (("darker", "brighter"), ("shorter", "longer"), ("punchier", "softer"))

SCALARS = (
    "brightness", "rolloff", "flatness", "attack", "decay", "balance", "length", "punch",
    "dynamics", "width", "event_rate", "events",
)  # fmt: skip
SIZE = 2 * BANDS + len(SCALARS)
COLUMN = {name: 2 * BANDS + i for i, name in enumerate(SCALARS)}
# How much each group of measurements counts toward the distance between two sounds.
GROUPS: dict[str, tuple[float, list[int]]] = {
    "spectrum": (3.0, list(range(BANDS))),
    "movement": (1.0, list(range(BANDS, 2 * BANDS))),
    "tone": (2.0, [COLUMN[n] for n in ("brightness", "rolloff", "flatness")]),
    "envelope": (
        2.0,
        [COLUMN[n] for n in ("attack", "decay", "balance", "punch", "dynamics")],
    ),
    "length": (1.0, [COLUMN["length"]]),
    "width": (1.0, [COLUMN["width"]]),
    "events": (0.5, [COLUMN["event_rate"], COLUMN["events"]]),
}


# Measuring


def _windows(frames: int, rate: int) -> list[tuple[int, int]]:
    """The parts of a file to read, as (first frame, frame count).

    Short files are read whole. Long ones give their opening, which holds the attack, and three
    short windows spread over the rest.
    """
    if frames <= WHOLE_SECONDS * rate:
        return [(0, frames)]
    opening, window = round(OPENING_SECONDS * rate), round(WINDOW_SECONDS * rate)
    room = frames - opening - window
    return [(0, opening)] + [(opening + round(room * f), window) for f in (0.17, 0.5, 0.83)]


def _mel_bank(rate: int, size: int) -> np.ndarray:
    def mel(hz: float) -> float:
        return 2595 * math.log10(1 + hz / 700)

    edges = 700 * (10 ** (np.linspace(mel(40), mel(20000), BANDS + 2) / 2595) - 1)
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    bank = np.zeros((BANDS, frequencies.size), dtype=np.float32)
    for i, (low, peak, high) in enumerate(zip(edges, edges[1:], edges[2:], strict=False)):
        up = (frequencies - low) / (peak - low)
        down = (high - frequencies) / (high - peak)
        bank[i] = np.clip(np.minimum(up, down), 0, None)
    return bank


def measure(path: Path) -> np.ndarray:
    """One sound as the numbers in the order of the groups above."""
    with audio.open_audio(path) as file:
        rate, frames = file.samplerate, file.frames
        if frames < 1:
            raise TelescopeError(f"{path} holds no audio.")
        size = 4096 if rate >= 64000 else 2048
        hann = np.hanning(size).astype(np.float32)
        hop = max(1, rate // 500)  # 2 ms
        spectra, envelopes, starts = [], [], []
        side = energy = peak = 0.0
        for first, count in _windows(frames, rate):
            file.seek(first)
            block = audio.read_frames(file, count)
            if not block.shape[1]:
                continue
            mono = block.mean(axis=0)
            power = np.einsum("ij,ij->j", block, block) / block.shape[0]
            energy += float(power.sum())
            side += float((power - mono * mono).sum())
            peak = max(peak, float(np.abs(block).max()))
            pad = -power.size % hop
            envelopes.append(np.pad(power, (0, pad)).reshape(-1, hop).mean(axis=1))
            starts.append(first)
            if mono.size < size:
                mono = np.pad(mono, (0, size - mono.size))
            mono = np.pad(mono, (0, -(mono.size - size) % (size // 2)))
            strided = np.lib.stride_tricks.sliding_window_view(mono, size)[:: size // 2]
            spectra.append((np.abs(np.fft.rfft(strided * hann, axis=1)) ** 2).astype(np.float32))
    if not spectra:
        raise TelescopeError(f"{path} holds no audio.")
    spectrum = np.concatenate(spectra)
    frequencies = np.fft.rfftfreq(size, 1 / rate)
    totals = spectrum.sum(axis=1)
    active = totals >= totals.max() * 1e-4  # within 40 dB of the loudest frame
    spectrum = spectrum[active]
    mean = spectrum.mean(axis=0)

    bands = spectrum @ _mel_bank(rate, size).T
    overall = float(bands.sum(axis=1).mean()) + 1e-12
    shape = 10 * np.log10(np.maximum(bands.mean(axis=0) / overall, 1e-6))
    moving = 10 * np.log10(np.maximum(bands / overall, 1e-6))

    audible = (frequencies >= 20) & (frequencies <= 20000)
    heard, hz = mean[audible], frequencies[audible]
    total = float(heard.sum()) + 1e-12
    brightness = max(20.0, float((hz * heard).sum()) / total)
    rolloff = max(
        20.0, float(hz[min(hz.size - 1, np.searchsorted(np.cumsum(heard), 0.85 * total))])
    )
    part = spectrum[:, (frequencies >= 50) & (frequencies <= 16000)] + 1e-12
    flat = np.exp(np.log(part).mean(axis=1)) / part.mean(axis=1)
    weight = part.sum(axis=1)
    flatness = 10 * math.log10(max(float((flat * weight).sum() / weight.sum()), 1e-8))

    loudest = max(float(e.max()) for e in envelopes)
    events: list[tuple[float, int, int, int]] = []  # level, window, first and last 2 ms step
    held, sampled = [], 0.0
    for index, envelope in enumerate(envelopes):
        coarse = np.sqrt(
            np.pad(envelope, (0, -envelope.size % 5)).reshape(-1, 5).mean(axis=1)
        )  # 10 ms
        sampled += coarse.size / 100
        held.append(coarse)
        # Hits are judged against the loudest moment of the whole file, not of this window.
        on = np.flatnonzero(coarse > math.sqrt(loudest) * 10 ** (-35 / 20))
        for piece in np.split(on, np.flatnonzero(np.diff(on) > 8) + 1) if on.size else []:
            a, b = int(piece[0]) * 5, min(envelope.size, (int(piece[-1]) + 1) * 5)
            events.append((float(envelope[a:b].max()), index, a, b))
    levels = np.concatenate(held)
    loud = levels[levels > math.sqrt(loudest) * 10 ** (-35 / 20)]
    if not events or not loud.size:
        raise TelescopeError(f"{path} is silent.")

    # A window that starts inside a sound shows no real attack, so prefer events that begin.
    begins = [e for e in events if e[2] > 0 or starts[e[1]] == 0]
    level, window, first, last = max(begins or events)
    envelope = envelopes[window]
    top = first + int(np.argmax(envelope[first:last]))
    rise = first + int(np.argmax(envelope[first : top + 1] >= level * 0.5))  # within 3 dB
    attack = max(0.002, (rise - first) * hop / rate)
    smooth = np.convolve(envelope, np.full(10, 0.1), mode="same")  # 20 ms
    quiet = np.flatnonzero(smooth[top:] < smooth[top] * 0.01)  # 20 dB down
    decay = max(0.002, (int(quiet[0]) if quiet.size else envelope.size - top) * hop / rate)
    opening = envelopes[0]
    balance = float((np.arange(opening.size) * opening).sum() / (opening.sum() + 1e-20))

    rms = float(np.sqrt(np.mean(loud**2)))
    count = len(events) / sampled * (frames / rate) if len(envelopes) > 1 else len(events)
    values = {
        "brightness": math.log2(brightness),
        "rolloff": math.log2(rolloff),
        "flatness": flatness,
        "attack": math.log10(attack),
        "decay": math.log10(decay),
        "balance": balance / max(1, opening.size),
        "length": math.log10(max(0.01, frames / rate)),
        "punch": 20 * math.log10(max(peak, 1e-6) / max(rms, 1e-6)),
        "dynamics": float(np.std(20 * np.log10(loud))),
        "width": side / energy if energy else 0.0,
        "event_rate": math.log10(0.05 + len(events) / sampled),
        "events": math.log10(1 + count),
    }
    vector = np.concatenate([shape, moving.std(axis=0), [values[n] for n in SCALARS]])
    return np.nan_to_num(vector).astype(np.float32)


# The store of measurements


@contextmanager
def _store() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "similarity.db", timeout=30)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS features (path TEXT PRIMARY KEY, size INTEGER, "
            "mtime INTEGER, version INTEGER, vector BLOB)"
        )
        yield db
        db.commit()
    finally:
        db.close()


def _stamp(path: str) -> tuple[int, int] | None:
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return stat.st_size, stat.st_mtime_ns


def _measure_and_keep(
    db: sqlite3.Connection, path: str, stamp: tuple[int, int]
) -> np.ndarray | None:
    """Measure one file. A file that can't be measured is remembered until it changes."""
    try:
        vector = measure(Path(path))
    except Exception:  # noqa: BLE001 - one damaged file must never stop the rest
        vector = None
    blob = None if vector is None else vector.tobytes()
    db.execute(
        "INSERT OR REPLACE INTO features VALUES (?, ?, ?, ?, ?)", [path, *stamp, VERSION, blob]
    )
    return vector


def _current(
    db: sqlite3.Connection, stamps: dict[str, tuple[int, int] | None]
) -> dict[str, np.ndarray | None]:
    """Stored measurements that still describe their files. Stale ones are deleted."""
    found: dict[str, np.ndarray | None] = {}
    stale = []
    for path, size, mtime, version, blob in db.execute("SELECT * FROM features"):
        stamp = stamps[path] if path in stamps else _stamp(path)
        if stamp is None and path in stamps:
            continue  # indexed but unreachable, as on an unplugged drive: keep it for later
        if stamp == (size, mtime) and version == VERSION:
            found[path] = None if blob is None else np.frombuffer(blob, dtype=np.float32)
        else:
            stale.append((path,))
    db.executemany("DELETE FROM features WHERE path = ?", stale)
    return found


# Ranking


def _words(row: dict[str, Any]) -> set[str]:
    words = (word.strip().lower() for word in (row["keywords"] or "").split(","))
    return {word for word in words if len(word) > 1}  # single letters are note names


def _heard_words(note: dict[str, str]) -> set[str]:
    """The tags of a listening note as single words, so "metal door" and "metal gate" share one."""
    return {word for word in library._words(note["tags"]) if word not in library.STOPWORDS}


def _hz(value: float) -> str:
    return f"{round(2**value, -1):,.0f} Hz"


def _seconds(value: float) -> str:
    seconds = 10**value
    return f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.2g} s"


def _attack(value: float) -> str:
    return f"{10**value * 1000:,.0f} ms"


def _moves(steer: str, reference: np.ndarray, other: np.ndarray) -> bool:
    """Whether a sound differs from the reference clearly enough in the asked direction."""
    if steer in ("darker", "brighter"):
        change = other[COLUMN["brightness"]] - reference[COLUMN["brightness"]]  # octaves
        return change <= -0.3 if steer == "darker" else change >= 0.3
    if steer in ("shorter", "longer"):
        change = other[COLUMN["length"]] - reference[COLUMN["length"]]
        return change <= -0.125 if steer == "shorter" else change >= 0.125
    change = other[COLUMN["punch"]] - reference[COLUMN["punch"]]  # dB
    return change >= 2 if steer == "punchier" else change <= -2


def _scale(population: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Replace each measurement by its rank in the library, from -1.73 to 1.73.

    Ranks give every measurement the same spread, and outliers can't stretch them.
    """
    ordered = np.sort(population, axis=0)
    out = np.empty_like(values, dtype=np.float64)
    for column in range(values.shape[-1]):
        kept, value = ordered[:, column], values[..., column]
        below = np.searchsorted(kept, value, "left") + np.searchsorted(kept, value, "right")
        out[..., column] = (below / (2 * kept.size) - 0.5) * math.sqrt(12)
    return out


def _weights(steer: list[str]) -> dict[str, tuple[float, list[int]]]:
    """Leave the property being steered out of the distance, so it isn't pulled back."""
    drop: set[int] = set()
    groups = dict(GROUPS)
    if {"darker", "brighter"} & set(steer):
        drop |= {COLUMN["brightness"], COLUMN["rolloff"]}
        groups["spectrum"] = (1.5, groups["spectrum"][1])
    if {"shorter", "longer"} & set(steer):
        drop |= {COLUMN["length"], COLUMN["decay"]}
    if {"punchier", "softer"} & set(steer):
        drop.add(COLUMN["punch"])
    if steer:
        # With one property let go, a long sequence could match a single hit. Hold on to these.
        groups["length"] = (3.0, groups["length"][1])
        groups["events"] = (1.5, groups["events"][1])
    return {
        name: (weight, kept)
        for name, (weight, columns) in groups.items()
        if (kept := [c for c in columns if c not in drop])
    }


def distances(z: np.ndarray, reference: np.ndarray, steer: list[str]) -> np.ndarray:
    """Weighted mean absolute difference between scaled measurements. 0 is identical."""
    gaps = np.abs(z - reference)
    groups = _weights(steer).values()
    total = sum(weight * gaps[:, columns].mean(axis=1) for weight, columns in groups)
    return total / sum(weight for weight, _ in groups)


def _blend(by_measure: np.ndarray, by_sound: np.ndarray) -> np.ndarray:
    """Put sounds without a vector on the same scale as those with one. Lower is closer.

    by_sound is NaN where there's no vector. Such a sound takes the place its measured score would
    have among the sounds that have both, so neither kind crowds out the other.
    """
    both = ~np.isnan(by_sound)
    if both.all() or not both.any():
        return by_sound if both.any() else by_measure
    x, y = np.sort(by_measure[both]), np.sort(by_sound[both])
    rest = by_measure[~both]
    beyond = np.minimum(rest - x[0], 0) + np.maximum(rest - x[-1], 0)
    out = by_sound.copy()
    out[~both] = np.interp(rest, x, y) + SOUND_SCALE * beyond
    return out


def _why(
    reference: np.ndarray,
    other: np.ndarray,
    z_reference: np.ndarray,
    z_other: np.ndarray,
    steer: list[str],
    ref_row: dict[str, Any],
    row: dict[str, Any],
    common: list[str],
) -> list[str]:
    def pair(name: str, show) -> str:
        return f"{show(other[COLUMN[name]])} against {show(reference[COLUMN[name]])}"

    def punch(value: float) -> str:
        return f"{value:.0f} dB"

    reasons = []
    for word in steer:
        if word in ("darker", "brighter"):
            reasons.append(f"{word}: {pair('brightness', _hz)}")
        elif word in ("shorter", "longer"):
            reasons.append(f"{word}: {pair('length', _seconds)}")
        else:
            reasons.append(f"{word}: peaks {pair('punch', punch)} above the body")
    band = float(np.mean(np.abs(other[:BANDS] - reference[:BANDS])))
    close = []
    for name, label, show in (
        ("brightness", "brightness", _hz),
        ("length", "length", _seconds),
        ("attack", "attack", _attack),
        ("punch", "punch", punch),
    ):
        steered = {"brightness": "darker brighter", "length": "shorter longer"}.get(name, "")
        if name == "punch":
            steered = "punchier softer"
        if set(steered.split()) & set(steer):
            continue
        gap = abs(float(z_other[COLUMN[name]] - z_reference[COLUMN[name]]))
        if gap < 0.5:
            close.append((gap, f"similar {label}: {pair(name, show)}"))
    reasons += [text for _, text in sorted(close)[:2]]
    if band < 6:
        reasons.append(f"frequency balance within {band:.0f} dB per band")
    if ref_row["vendor_category"] and row["vendor_category"] == ref_row["vendor_category"]:
        reasons.append(f"same category: {row['vendor_category']}")
    elif ref_row["category"] and row["category"] == ref_row["category"]:
        reasons.append(f"same category: {row['category']}")
    if common:
        reasons.append("shared tags: " + ", ".join(common[:4]))
    return reasons or ["nearest overall, with no single close match"]


def _reference_row(path: Path, rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if str(path) in rows:
        return rows[str(path)]
    try:
        info = read_info(path)
    except Exception:  # noqa: BLE001 - an export without readable tags can still be compared
        info = None
    keys = ("title", "category", "vendor_category", "keywords")
    row = {key: getattr(info, key, "") for key in keys}
    return {
        **row,
        "id": None,
        "path": str(path),
        "file_name": path.name,
        "folder": str(path.parent),
    }


def find_similar(
    sound: int | str,
    *,
    steer: list[Steer] | None = None,
    match_on: MatchOn = "sound_and_tags",
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    include_takes: bool = False,
    limit: int = 8,
    more_like: list[int] | None = None,
    less_like: list[int] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    more_like, less_like = vectors.marks(more_like, less_like)
    steer = list(dict.fromkeys(steer or []))
    for one, other in OPPOSITES:
        if one in steer and other in steer:
            raise TelescopeError(f"Ask for {one} or {other}, since a sound can't be both.")
    source = library.resolve(sound)
    clauses, params = library.filter_sql(library_name, folder, category, min_seconds, max_seconds)
    with library.connect() as db:
        rows = {row["path"]: dict(row) for row in db.execute("SELECT * FROM sounds")}
        wanted = [
            row["path"]
            for row in db.execute(f"SELECT path FROM sounds WHERE {' AND '.join(clauses)}", params)
        ]
        described = heard.notes_by_id(db)
    # Numbered takes of one sound share a note.
    ears: dict[Any, set[str]] = {}
    for row in rows.values():
        if row["id"] in described:
            ears.setdefault(library._take_key(row), set()).update(
                _heard_words(described[row["id"]])
            )
    reference = _reference_row(source, rows)
    ref_path = str(source)
    ref_take = library._take_key(reference)
    ref_words = _words(reference)
    ref_ears = ears.get(ref_take, set())
    path_of = {row["id"]: path for path, row in rows.items()}
    judged = {library._take_key(rows[path_of[i]]) for i in more_like + less_like}
    scope = [
        path
        for path in wanted
        if path != ref_path
        and (include_takes or library._take_key(rows[path]) != ref_take)
        and library._take_key(rows[path]) not in judged
    ]

    def likely(path: str) -> tuple:
        row = rows[path]
        return (
            path not in nearest,
            row["vendor_category"] != reference["vendor_category"],
            row["category"] != reference["category"],
            -len(ref_words & _words(row)),
            path,
        )

    notes: list[str] = []
    try:
        ref_sound = vectors.vectors_for(source)
    except (TelescopeError, OSError) as error:
        ref_sound = None
        notes.append(f"Compared by measurements and tags only. {error}")
    alike: dict[str, vectors.Match] = {}
    # The score that ranks a sound with a vector: its match, moved by the marks, and its text.
    fitness: dict[str, float] = {}
    if ref_sound is not None:
        made = vectors.stored()
        by_vector = {
            path: sound
            for path, row in rows.items()
            if (sound := made.get((row["file_name"], row["size"]))) is not None
        }
        liked, disliked = (
            [by_vector[path_of[i]] for i in ids if path_of[i] in by_vector]
            for ids in (more_like, less_like)
        )
        aim = vectors.moved(ref_sound.vectors, liked, disliked)
        around = None
        if match_on == "sound_and_tags":
            around = vectors.space(by_vector, rows)
        if around:
            try:
                ref_text = vectors.text_for(reference)
            except TelescopeError:
                ref_text = None
            ref_place = around.place(vectors.average(ref_sound), ref_text)
        for path in scope:
            if (other := by_vector.get(path)) is not None:
                alike[path] = vectors.compare(other, ref_sound.vectors)
                fitness[path] = vectors.compare(other, aim).closeness
                if around:
                    fitness[path] += around.alike(ref_place, around.places[path])
        if uncounted := len(more_like + less_like) - len(liked + disliked):
            notes.append(vectors.unmeasured(uncounted))
    elif more_like or less_like:
        notes.append(
            "The marked sounds are left out, but they didn't change the order. That needs search "
            "by sound."
        )
    # Measure the nearest by sound first, so that they can be shown after one call.
    nearest = set(sorted(fitness, key=fitness.get, reverse=True)[:50])
    stamps = {path: _stamp(path) for path in rows}
    with _store() as db:
        known = _current(db, stamps)
        stamp = _stamp(ref_path)
        if known.get(ref_path) is None:
            known[ref_path] = _measure_and_keep(db, ref_path, stamp)
        if known[ref_path] is None:
            raise TelescopeError(
                f"{source} can't be measured. It may be silent or damaged, so pick another sound."
            )
        in_scope = set(scope)
        queue = sorted((p for p in scope if p not in known and stamps[p]), key=likely)
        queue += sorted((p for p in rows if p not in known and p not in in_scope and stamps[p]),
                        key=likely)  # fmt: skip
        for measured, path in enumerate(queue, 1):
            if time.monotonic() - started >= SCAN_SECONDS:
                break
            if path not in in_scope and len(known) >= MIN_MEASURED:
                break
            known[path] = _measure_and_keep(db, path, stamps[path])
            if measured % 25 == 0:
                db.commit()  # keep progress if the client gives up
        # Rows for files that left the index, other than this server's own exports, are dropped.
        gone = [path for path in known if path not in rows and path != ref_path]
        db.executemany("DELETE FROM features WHERE path = ?", [(path,) for path in gone])

    missing = sum(1 for path in scope if not stamps[path])
    remaining = sum(1 for path in scope if stamps[path] and path not in known)
    unreadable = sum(1 for path in scope if path in known and known[path] is None)
    candidates = [path for path in scope if known.get(path) is not None]
    population = [vector for path, vector in known.items() if vector is not None and path in rows]
    vector = known[ref_path]
    population = np.array(population or [vector], dtype=np.float64)

    for word in steer:
        candidates = [p for p in candidates if _moves(word, vector, known[p])]
    ranked: list[tuple[float, str]] = []
    zs = z_reference = None
    if candidates:
        z_reference = _scale(population, vector)
        matrix = np.array([known[path] for path in candidates], dtype=np.float64)
        zs = _scale(population, matrix)
        measured = distances(zs, z_reference, steer)
        # What the tags, categories and listening notes add to the distance.
        extra = np.zeros(len(candidates))
        if match_on == "sound_and_tags":
            counts: dict[str, int] = {}
            for row in rows.values():
                for word in _words(row):
                    counts[word] = counts.get(word, 0) + 1

            def rarity(words: set[str]) -> float:
                return sum(math.log(1 + len(rows) / counts.get(word, 1)) for word in words)

            for i, path in enumerate(candidates):
                row = rows[path]
                words = _words(row)
                shared = rarity(ref_words & words) / (rarity(ref_words | words) or 1)
                extra[i] += TAG_WEIGHT * (1 - shared)
                extra[i] += 0.4 * (row["vendor_category"] != reference["vendor_category"])
                extra[i] += 0.2 * (row["category"] != reference["category"])
        if ref_ears:
            uses: dict[str, int] = {}
            for words in ears.values():
                for word in words:
                    uses[word] = uses.get(word, 0) + 1

            def worth(words: set[str]) -> float:
                return sum(math.log(1 + len(ears) / uses[word]) for word in words)

            most = HEARD_WEIGHT * TAG_WEIGHT if match_on == "sound_and_tags" else HEARD_ALONE
            # Only ever a bonus, so a sound nobody has described yet isn't pushed down for it.
            for i, path in enumerate(candidates):
                if words := ears.get(library._take_key(rows[path])):
                    extra[i] -= most * worth(ref_ears & words) / worth(ref_ears | words)
        scores = measured + extra
        if alike:
            by_sound = 1 - np.array([fitness.get(path, np.nan) for path in candidates])
            by_sound += SOUND_SCALE * extra + (STEER_WEIGHT * measured if steer else 0)
            scores = _blend(scores, by_sound)
        ranked = sorted(zip(scores.tolist(), candidates, strict=True))

    positions = {path: i for i, path in enumerate(candidates)}
    groups: dict[Any, list[str]] = {}
    for _, path in ranked:
        groups.setdefault(library._take_key(rows[path]), []).append(path)
    results = []
    for takes in list(groups.values())[:limit]:
        row = rows[takes[0]]
        common = sorted(ref_words & _words(row))
        item = {
            "id": row["id"],
            "title": row["title"] or row["file_name"],
            "library": row["library"],
            "folder": row["folder"],
            "seconds": round(row["duration"], 2),
            "why": _why(
                vector,
                known[takes[0]],
                z_reference,
                zs[positions[takes[0]]],
                steer,
                reference,
                row,
                common,
            ),
        }
        if fit := alike.get(takes[0]):
            parts = fit.listen_from is not None or len(ref_sound.starts) > 1
            between = " between their closest parts" if parts else ""
            item["why"].insert(
                len(steer), f"sound match {fit.closeness:.2f}{between}, where 1.00 is identical"
            )
            if fit.listen_from is not None:
                item["listen_from"] = fit.listen_from
        elif alike:
            item["why"].append("not measured by sound, so placed by simpler measurements")
        if both := sorted(ref_ears & ears.get(library._take_key(row), set())):
            item["why"].append("heard in both: " + ", ".join(both[:5]))
        if len(takes) > 1:
            item["take_count"] = len(takes)
        results.append(item)

    if remaining:
        notes.append(
            f"Partial scan: {remaining} of {len(scope)} sounds in this search aren't measured yet, "
            "so closer matches may be missing. Call again with the same options to continue."
        )
    if alike and len(alike) < len(scope):
        notes.append(
            f"{len(alike)} of {len(scope)} sounds in this search are measured by sound. The others "
            "are placed by simpler measurements. library_overview shows the progress."
        )
    if missing:
        notes.append(
            f"{missing} sounds were left out because their files are missing. Reconnect the drive "
            "or call index_library."
        )
    if unreadable:
        notes.append(f"{unreadable} silent or unreadable sounds can't be compared.")
    if not scope:
        notes.append("The filters leave no other sounds to compare. Loosen them.")
    elif steer and not results:
        notes.append(f"No measured sound is clearly {' and '.join(steer)} than this one.")
    elif len(results) < limit and steer:
        notes.append(f"Only {len(results)} sounds are clearly {' and '.join(steer)}.")
    return {
        "reference": {
            "id": reference["id"],
            "title": reference["title"] or reference["file_name"],
            "seconds": float(f"{10 ** float(vector[COLUMN['length']]):.3g}"),
            "brightness": _hz(float(vector[COLUMN["brightness"]])),
            "attack": _attack(float(vector[COLUMN["attack"]])),
            "punch": f"{float(vector[COLUMN['punch']]):.0f} dB",
        },
        "compared": sum(1 for path in scope if known.get(path) is not None),
        "not_measured_yet": remaining,
        "notes": notes,
        "results": results,
    }
