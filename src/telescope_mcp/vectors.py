"""Search by sound: turns each sound, or a line of text, into 512 numbers that can be compared.

A finished model (see sound_model) makes the numbers on this computer. Two sounds that a listener
would call alike get similar numbers, and so do a sound and a fitting description, whatever the
file's tags say. Without the model everything here is empty and the other modules work as before.

The numbers live in their own file, sound.db, because a large library takes most of an hour. They
are keyed by file name and size, so they survive a moved folder or a new index.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from . import TelescopeError, audio, config, library, sound_model

SIZE = 512
# Raise this when the model or the front end changes, so that stored vectors are made again.
VERSION = 1
STEP_SECONDS = 30.0
IDLE_SECONDS = 300.0
THREADS = 1

# The model's own input format: 10 s at 48 kHz as 64 mel bands of 1,024-sample frames.
RATE, FRAME, HOP, MELS, LOW_HZ, HIGH_HZ = 48000, 1024, 480, 64, 50.0, 14000.0
WINDOW_SECONDS = 10
WINDOW = WINDOW_SECONDS * RATE
MAX_WINDOWS = 3
SILENCE = 1e-4  # -80 dB
MAX_TOKENS = 77

PROMPT = "This is a sound of {}."
# A match by sound alone has to reach this cosine. A higher limit lost real matches in tests, even
# though few of the weak ones are right, so each result also says how strong it is.
MIN_MATCH = 0.25
# Any text is a little close to some sound. When no word of a query is in the library's tags, its
# best sound must also beat the average of these empty and made-up prompts by a margin, or the query
# is taken for nonsense.
EMPTY_PROMPTS = (
    "something", "a sound", "a word", "text", "nothing", "an idea",
    "blorf", "zanquil", "treskin", "mupdaw", "ghexil", "fronkle", "yabbit", "sproddle",
)  # fmt: skip
MIN_MARGIN = 0.27
# What the tags add to the cosine when they cover the whole query. Part of it adds a part of this.
TAG_BONUS = 0.1
# The usual cosine between a sound and a word that fits it, for tag matches without a vector when
# fewer than MIN_KNOWN of them have one.
TYPICAL_MATCH = 0.35
MIN_KNOWN = 5
STRENGTHS = ((0.45, "strong"), (0.35, "fair"), (0.0, "weak"))


# The front end: the same numbers as the ClapFeatureExtractor of the transformers package


def _hz_to_mel(hz: float) -> float:
    return 15 + math.log(hz / 1000) * 27 / math.log(6.4) if hz >= 1000 else 3 * hz / 200


@cache
def _mel_bank() -> np.ndarray:
    """Slaney mel bands, scaled to equal area."""
    mels = np.linspace(_hz_to_mel(LOW_HZ), _hz_to_mel(HIGH_HZ), MELS + 2)
    edges = np.where(
        mels >= 15, 1000 * np.exp(math.log(6.4) / 27 * (np.maximum(mels, 15) - 15)), 200 * mels / 3
    )
    gaps = np.diff(edges)
    slopes = edges[None, :] - np.linspace(0, RATE / 2, FRAME // 2 + 1)[:, None]
    bank = np.maximum(0, np.minimum(-slopes[:, :-2] / gaps[:-1], slopes[:, 2:] / gaps[1:]))
    return bank * (2 / (edges[2:] - edges[:-2]))


def log_mel(wave: np.ndarray) -> np.ndarray:
    """10 s of mono audio at 48 kHz as (1001, 64) levels in dB."""
    padded = np.pad(wave.astype(np.float64), FRAME // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP]
    hann = np.hanning(FRAME + 1)[:-1]
    power = np.abs(np.fft.rfft(frames * hann, axis=1)) ** 2
    return (10 * np.log10(np.maximum(1e-10, power @ _mel_bank()))).astype(np.float32)


def _fill(wave: np.ndarray) -> np.ndarray:
    """Repeat a short sound as often as it fits in the window, then pad with silence."""
    if wave.size < WINDOW:
        wave = np.tile(wave, WINDOW // wave.size)
        wave = np.pad(wave, (0, WINDOW - wave.size))
    return wave[:WINDOW]


def features(path: Path) -> np.ndarray:
    """A file as (windows, 1, 1001, 64): the whole file up to 10 s, or up to 3 even windows."""
    from scipy.signal import resample_poly

    pieces = []
    with audio.open_audio(path) as file:
        rate, frames = file.samplerate, file.frames
        window = WINDOW_SECONDS * rate
        starts = [0]
        if frames > window:
            count = min(MAX_WINDOWS, math.ceil(frames / window))
            starts = np.linspace(0, frames - window, count).round().astype(int).tolist()
        for start in starts:
            file.seek(start)
            block = audio.read_frames(file, window)
            if not block.shape[1]:
                continue
            mono = block.mean(axis=0)
            if not np.isfinite(mono).all():
                raise TelescopeError(f"{path} holds damaged audio.")
            if np.abs(mono).max() < SILENCE:
                continue
            if rate != RATE:
                shared = math.gcd(rate, RATE)
                mono = resample_poly(mono, RATE // shared, rate // shared).astype(np.float32)
            pieces.append(log_mel(_fill(mono)))
    if not pieces:
        raise TelescopeError(f"{path} is silent.")
    return np.stack(pieces)[:, None]


# The model, loaded when it's first needed and let go when it hasn't been used for a while

_lock = threading.RLock()
_loaded: dict[str, Any] = {}
_timer: threading.Timer | None = None


def _load(name: str) -> Any:
    sound_model.require()
    if name == sound_model.TOKENIZER:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(sound_model.path(name)))
    import onnxruntime

    onnxruntime.disable_telemetry_events()  # the Windows build has some
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(
        str(sound_model.path(name)), options, providers=["CPUExecutionProvider"]
    )


def release() -> None:
    """Free the model's memory. The next use loads it again."""
    global _timer
    with _lock:
        if _timer:
            _timer.cancel()
            _timer = None
        _loaded.clear()


@contextmanager
def _model(*names: str) -> Iterator[list[Any]]:
    global _timer
    with _lock:
        if _timer:
            _timer.cancel()
        try:
            for name in names:
                if name not in _loaded:
                    _loaded[name] = _load(name)
            yield [_loaded[name] for name in names]
        except TelescopeError:
            raise
        except Exception as error:
            raise TelescopeError(f"The model for search by sound couldn't run: {error}") from error
        finally:
            _timer = threading.Timer(IDLE_SECONDS, release)
            _timer.daemon = True
            _timer.start()


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def encode_audio(windows: np.ndarray) -> np.ndarray:
    with _model(sound_model.AUDIO) as (session,):
        # One at a time needs less memory than a batch, and other windows can't affect the result.
        return np.concatenate([session.run(None, {"input_features": w[None]})[0] for w in windows])


def encode_text(texts: Iterable[str]) -> np.ndarray:
    with _model(sound_model.TOKENIZER, sound_model.TEXT) as (tokenizer, session):
        rows = []
        for text in texts:
            ids = tokenizer.encode(text).ids
            if len(ids) > MAX_TOKENS:
                ids = ids[: MAX_TOKENS - 1] + ids[-1:]  # keep the end marker
            rows.append(session.run(None, {"input_ids": np.array([ids], dtype=np.int64)})[0][0])
        return np.stack(rows)


def _embed(windows: np.ndarray) -> np.ndarray:
    return _unit(_unit(encode_audio(windows)).mean(axis=0)).astype(np.float32)


# The store

Key = tuple[str, int]  # file name and size


@contextmanager
def _store() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "sound.db", timeout=30)
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute(
            "CREATE TABLE IF NOT EXISTS vectors (file_name TEXT, size INTEGER, version INTEGER, "
            "vector BLOB, PRIMARY KEY (file_name, size))"
        )
        yield db
        db.commit()
    finally:
        db.close()


def stored() -> dict[Key, np.ndarray | None]:
    """Every vector made so far. None marks a file that couldn't be read or is silent."""
    if not (config.data_dir() / "sound.db").exists():
        return {}
    with _store() as db:
        rows = db.execute(
            "SELECT file_name, size, vector FROM vectors WHERE version = ?", [VERSION]
        ).fetchall()
    return {
        (name, size): None if blob is None else np.frombuffer(blob, dtype=np.float32)
        for name, size, blob in rows
    }


def delete() -> None:
    for name in ("sound.db", "sound.db-wal", "sound.db-shm"):
        (config.data_dir() / name).unlink(missing_ok=True)


def load_vectors() -> tuple[list[int], np.ndarray]:
    """The ids of the indexed sounds that have a vector, and their (n, 512) unit vectors."""
    return _by_id(stored())


def _by_id(known: dict[Key, np.ndarray | None]) -> tuple[list[int], np.ndarray]:
    ids, found = [], []
    if known:
        with library.connect() as db:
            for row in db.execute("SELECT id, file_name, size FROM sounds ORDER BY id"):
                if (vector := known.get((row["file_name"], row["size"]))) is not None:
                    ids.append(row["id"])
                    found.append(vector)
    return ids, np.array(found, dtype=np.float32).reshape(-1, SIZE)


# Indexing


def _make(db: sqlite3.Connection, path: Path, key: Key) -> np.ndarray | None:
    """Make and keep one vector. A file that can't be used is remembered, so it isn't retried."""
    try:
        windows = features(path)
    except MemoryError:
        raise  # the file may be fine
    except Exception:  # noqa: BLE001 - one damaged file must never stop the rest
        if not path.is_file():
            raise FileNotFoundError(path) from None  # the drive went away, so try again later
        vector = None
    else:
        vector = _embed(windows)
        if not np.isfinite(vector).all():
            vector = None
    db.execute(
        "INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)",
        [*key, VERSION, None if vector is None else vector.tobytes()],
    )
    db.commit()
    return vector


def vector_for(path: Path) -> np.ndarray | None:
    """The vector of one file, made now if it's missing and the model is ready."""
    key = (path.name, path.stat().st_size)
    known = stored()
    if key in known:
        return known[key]
    if not known or not sound_model.ready():
        return None
    with _store() as db:
        return _make(db, path, key)


def _in_order(rows: list[sqlite3.Row]) -> list[sqlite3.Row]:
    """One take of each sound first, spread over the folders, so early coverage is broad."""
    takes: dict[Any, int] = {}
    firsts: dict[str, int] = {}
    order = []
    for row in rows:
        group = library._take_key(row)
        take = takes[group] = takes.get(group, -1) + 1
        turn = 0
        if not take:
            turn = firsts[row["folder"]] = firsts.get(row["folder"], -1) + 1
        order.append((take, turn, row["folder"], row["file_name"], row))
    return [entry[-1] for entry in sorted(order, key=lambda entry: entry[:-1])]


def index(
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    seconds: float | None = STEP_SECONDS,
    progress: Callable[[int, int, str], None] = lambda *_: None,
) -> dict[str, Any]:
    """Index sounds by sound until the time is up. Every finished sound is kept."""
    started = time.monotonic()
    sound_model.require()
    clauses, params = library.filter_sql(library_name, folder, category)
    with library.connect() as db:
        rows = db.execute(
            f"SELECT * FROM sounds WHERE {' AND '.join(clauses)} ORDER BY folder, file_name", params
        ).fetchall()
    if not rows:
        raise TelescopeError(
            "No indexed sounds match. Call index_library first, or loosen the filters."
        )
    keys = {(row["file_name"], row["size"]) for row in rows}
    known = stored()
    queue = [row for row in _in_order(rows) if (row["file_name"], row["size"]) not in known]
    total, made, missing, working = len(keys), 0, 0, 0.0
    done = len(keys & known.keys())
    with _store() as db:
        for row in queue:
            key, path = (row["file_name"], row["size"]), Path(row["path"])
            if db.execute(
                "SELECT 1 FROM vectors WHERE file_name = ? AND size = ? AND version = ?",
                [*key, VERSION],
            ).fetchone():
                continue  # a copy of a sound that's done, or another process was faster
            if seconds is not None and made and time.monotonic() - started >= seconds:
                break
            begun = time.monotonic()
            try:
                if path.stat().st_size != row["size"]:
                    raise FileNotFoundError(path)  # it changed, so it needs a rescan
                _make(db, path, key)
            except OSError:
                missing += 1
                continue
            made += 1
            working += time.monotonic() - begun
            progress(done + made, total, row["file_name"])
    known = stored()
    left = len(keys - known.keys())
    unusable = sum(1 for key in keys if key in known and known[key] is None)
    result: dict[str, Any] = {
        "indexed_by_sound": len(keys & known.keys()) - unusable,
        "not_indexed_yet": left,
        "unreadable_or_silent": unusable,
        "notes": [],
    }
    if missing:
        result["notes"].append(
            f"{missing} sounds were skipped because their files are missing or have changed. "
            "Reconnect the drive or call index_library."
        )
    if left > missing:
        if made:
            result["minutes_left"] = round((left - missing) * working / made / 60, 1)
        result["notes"].append(
            "Not finished. Call again with the same options to continue, or the user can run this "
            "in a terminal to do it all at once: telescope-mcp index-by-sound"
        )
    return result


def status() -> dict[str, Any] | None:
    """How much of the library is indexed by sound, or None when the feature isn't in use."""
    ready = sound_model.ready()
    if not ready and not stored():
        return None
    return {"model_ready": ready, "indexed_by_sound": len(load_vectors()[0])}


# Text search


def strength(match: float) -> str:
    return next(name for least, name in STRENGTHS if match >= least)


def search(
    query: str, rows: dict[int, sqlite3.Row], tagged: list[int], share: dict[int, float]
) -> tuple[dict[int, float | None] | None, list[str]]:
    """The tag matches and the rows that sound like a description, best first, and notes.

    tagged holds the ids of the tag matches, best first, and share how much of the query the tags of
    each sound cover. Each result comes with its closeness to the query, or None when that's below
    MIN_MATCH or not known yet. Without vectors or the model the first value is None, and the tag
    search stands as it is.
    """
    known = stored()
    ids, matrix = _by_id(known)
    if not ids:
        if sound_model.ready():
            note = "Search by sound is set up, but nothing is indexed for it. Call index_by_sound."
            return None, [note]
        return None, []
    try:
        sound_model.require()
        matches = matrix @ _unit(encode_text([PROMPT.format(query)]))[0]
        makes_sense = bool(share)
        if not makes_sense:
            empty = (matrix @ _empty_prompts().T).mean(axis=1)
            makes_sense = float((matches - empty).max()) >= MIN_MARGIN
    except TelescopeError as error:
        return None, [f"Only tags were searched. {error}"]
    notes = []
    if missing := sum((r["file_name"], r["size"]) not in known for r in rows.values()):
        notes.append(
            f"{missing} sounds that passed the filters aren't indexed by sound, so they can only "
            "match by their tags. Call index_by_sound to continue."
        )
    closeness = {i: float(m) for i, m in zip(ids, matches, strict=True) if i in rows}
    scores = {
        i: match + TAG_BONUS * share.get(i, 0.0)
        for i, match in closeness.items()
        if makes_sense and match >= MIN_MATCH
    }
    place = {i: k for k, i in enumerate(tagged)}
    both = [i for i in tagged if i in closeness]
    scores |= {i: closeness[i] + TAG_BONUS * share.get(i, 0.0) for i in both}
    # A tag match without a vector takes the place that its rank among the tag matches would have
    # if they had been sorted by the blended score. With too few to go by, it counts as typical.
    known_places = [place[i] for i in both]
    known_scores = sorted((scores[i] for i in both), reverse=True)
    for i in tagged:
        if i not in closeness:
            if len(both) >= MIN_KNOWN:
                scores[i] = float(np.interp(place[i], known_places, known_scores))
            else:
                scores[i] = TYPICAL_MATCH + TAG_BONUS * share.get(i, 0.0)
    order = sorted(scores, key=lambda i: (-scores[i], place.get(i, len(place))))
    return {i: closeness[i] if closeness.get(i, 0.0) >= MIN_MATCH else None for i in order}, notes


def _empty_prompts() -> np.ndarray:
    with _lock:
        if "empty prompts" not in _loaded:
            _loaded["empty prompts"] = _unit(encode_text(PROMPT.format(t) for t in EMPTY_PROMPTS))
        return _loaded["empty prompts"]


def corrected(query: str, changes: dict[str, str]) -> str:
    """The query with the spelling that the tag search settled on."""
    for word, better in changes.items():
        query = re.sub(
            rf"(?<![^\W_]){re.escape(word)}(?![^\W_])", better, query, flags=re.IGNORECASE
        )
    return " ".join(query.split())
