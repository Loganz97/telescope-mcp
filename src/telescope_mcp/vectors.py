"""Search by sound: turns each sound, or a line of text, into 512 numbers that can be compared.

A finished model (see sound_model) makes the numbers on this computer. Two sounds that a listener
would call alike get similar numbers, and so do a sound and a fitting description, whatever the
file's tags say. Without the model everything here is empty and the other modules work as before.

Files over 10 s get one set of numbers for each 10 s window, so a short event in a long recording
can be found, and the answer can say where it is.

The model also reads each sound's title and tags. That text vector says what the maker calls the
sound, which helps the ranking most where the audio is ambiguous.

The numbers live in their own file, sound.db, because a large library takes most of an hour. They
are keyed by file name and size, so they survive a moved folder or a new index. Text vectors are
keyed by the text, so an edited tag gets a new one and the audio isn't measured again.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from . import TelescopeError, audio, config, library, sound_model

SIZE = 512
# Raise this when the model or the front end changes, so that stored vectors are made again.
VERSION = 1
IDLE_SECONDS = 300.0
THREADS = 1
SECONDS_PER_WINDOW = 0.3  # measured 0.2 to 0.45 on one thread of a laptop

# The model's own input format: 10 s at 48 kHz as 64 mel bands of 1,024-sample frames.
RATE, FRAME, HOP, MELS, LOW_HZ, HIGH_HZ = 48000, 1024, 480, 64, 50.0, 14000.0
WINDOW_SECONDS = 10
WINDOW = WINDOW_SECONDS * RATE
MAX_WINDOWS = 24  # covers 4 minutes in full. Longer files are sampled evenly.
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
# Ranking. These come from cross-validated tests on 1,000 openly licensed clips, scored with all of
# their tags and with half the clips stripped of theirs. In a small library the averages that the
# text vectors are compared around aren't stable, so it uses the plain weights.
SMALL_LIBRARY = 100  # a guess that hasn't been tested
TAG_GAP = 2.0  # how far apart similar sounds with no shared tags are, next to a cosine
TAG_BONUS = 0.15  # for a word search, when the tags cover all of it. Part of it adds a part of this
PLAIN_TAG_BONUS = 0.1
TEXT_BONUS = 0.25  # for a title and tags that mean the same as the query
CROSS = 0.5  # one sound's text against the other's audio, in each direction
STAND_IN = 1.13  # scales the audio of a sound without text to stand in for its text
LIKED, DISLIKED = 1.0, 0.5  # how far the marked sounds move the query
# The usual cosine between a sound and a word that fits it, for tag matches without a vector when
# fewer than MIN_KNOWN of them have one.
TYPICAL_MATCH = 0.35
MIN_KNOWN = 5
# The tag search swaps a word that no tag has for the nearest one, such as "snore" for "store". The
# swap counts only if the model finds the two this close. In a test with 150 made-up typos and 22
# real words, that kept about four in five of the typos' swaps and stopped 13 of the other 22.
SAME_WORD = 0.5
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


def _starts(frames: int, window: int) -> list[int]:
    """Where the windows begin: every 10 s, with the last one moved back to fit the end."""
    if frames <= window:
        return [0]
    count = math.ceil(frames / window)
    if count > MAX_WINDOWS:
        return np.linspace(0, frames - window, MAX_WINDOWS).round().astype(int).tolist()
    return [min(i * window, frames - window) for i in range(count)]


def features(path: Path) -> tuple[list[float], np.ndarray]:
    """The start of each 10 s window in seconds, and the windows as (windows, 1, 1001, 64)."""
    from scipy.signal import resample_poly

    starts, pieces = [], []
    with audio.open_audio(path) as file:
        rate = file.samplerate
        window = WINDOW_SECONDS * rate
        for start in _starts(file.frames, window):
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
            starts.append(round(start / rate, 2))
            pieces.append(log_mel(_fill(mono)))
    if not pieces:
        raise TelescopeError(f"{path} is silent.")
    return starts, np.stack(pieces)[:, None]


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


class Windows(NamedTuple):
    """One sound: where each window starts, in seconds, and its unit vector."""

    starts: tuple[float, ...]
    vectors: np.ndarray  # (windows, 512)


def average(sound: Windows) -> np.ndarray:
    return _unit(sound.vectors.mean(axis=0))


class Match(NamedTuple):
    closeness: float
    listen_from: float | None  # where the best window starts, when there's more than one


def compare(sound: Windows, query: np.ndarray) -> Match:
    """How close a sound is to a query of one or more unit vectors, by the best pair of windows.

    This is the only place that decides how windows are scored. To score by the average window,
    make the closeness _unit(sound.vectors.mean(axis=0)) @ _unit(query.mean(axis=0)).
    """
    table = query @ sound.vectors.T
    best = int(table.max(axis=0).argmax())
    start = sound.starts[best] if len(sound.starts) > 1 else None
    return Match(float(table.max()), start)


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
            "starts BLOB, vectors BLOB, PRIMARY KEY (file_name, size))"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS texts (text TEXT PRIMARY KEY, version INTEGER, vector BLOB)"
        )
        yield db
        db.commit()
    finally:
        db.close()


def stored() -> dict[Key, Windows | None]:
    """Every sound's vectors made so far. None marks a file that couldn't be read or is silent."""
    if not (config.data_dir() / "sound.db").exists():
        return {}
    with _store() as db:
        rows = db.execute(
            "SELECT file_name, size, starts, vectors FROM vectors WHERE version = ?", [VERSION]
        ).fetchall()
    return {
        (name, size): None
        if blob is None
        else Windows(
            tuple(np.frombuffer(starts, dtype=np.float64).tolist()),
            np.frombuffer(blob, dtype=np.float32).reshape(-1, SIZE),
        )
        for name, size, starts, blob in rows
    }


def delete() -> None:
    for name in ("sound.db", "sound.db-wal", "sound.db-shm"):
        (config.data_dir() / name).unlink(missing_ok=True)


def load_vectors() -> tuple[list[int], np.ndarray]:
    """The ids of the indexed sounds that have vectors, and one unit vector for each, (n, 512).

    A sound with several windows gives their average.
    """
    found = _by_id(stored())
    averages = [average(sound) for sound in found.values()]
    return list(found), np.array(averages, dtype=np.float32).reshape(-1, SIZE)


def _by_id(known: dict[Key, Windows | None]) -> dict[int, Windows]:
    if not known:
        return {}
    found = {i: known.get(_key(row)) for i, row in _library_rows().items()}
    return {i: sound for i, sound in found.items() if sound is not None}


def _library_rows() -> dict[int, sqlite3.Row]:
    sql = "SELECT id, file_name, size, title, keywords FROM sounds ORDER BY id"
    with library.connect() as db:
        return {row["id"]: row for row in db.execute(sql)}


# Titles and tags


def text_of(row: Any) -> str:
    """A sound's title and tags as the model reads them, or nothing when they hold no real word."""
    title = re.sub(r"(?i)\.(wav|aiff?|flac|ogg|mp3)$", "", (row["title"] or "").strip())
    tags = ", ".join(filter(None, (tag.strip() for tag in (row["keywords"] or "").split(","))))
    text = f"{title}. {tags}" if title and tags else title or tags
    return text if re.search(r"[^\W\d_]{3}", text) else ""


def texts() -> dict[str, np.ndarray]:
    """Every text vector made so far."""
    if not (config.data_dir() / "sound.db").exists():
        return {}
    with _store() as db:
        rows = db.execute("SELECT text, vector FROM texts WHERE version = ?", [VERSION]).fetchall()
    return {text: np.frombuffer(blob, dtype=np.float32) for text, blob in rows}


def _keep_text(db: sqlite3.Connection, text: str) -> np.ndarray:
    vector = _unit(encode_text([text]))[0].astype(np.float32)
    db.execute("INSERT OR REPLACE INTO texts VALUES (?, ?, ?)", [text, VERSION, vector.tobytes()])
    db.commit()
    return vector


def text_for(row: Any) -> np.ndarray | None:
    """The text vector of one sound, made now if it's missing and the model is ready."""
    text = text_of(row)
    if not text:
        return None
    if (vector := texts().get(text)) is not None or not sound_model.ready():
        return vector
    with _store() as db:
        return _keep_text(db, text)


class Place(NamedTuple):
    """Where a sound sits around the average of the library."""

    audio: np.ndarray
    text: np.ndarray


class Space:
    """A library's audio and text vectors, each with the library's average taken away.

    A sound without text, or whose text hasn't been read yet, uses its audio instead. Leaving it at
    the average would put it behind every sound with fitting text.
    """

    def __init__(self, audio: dict[Any, np.ndarray], text: dict[Any, np.ndarray]) -> None:
        self.audio_mean = np.mean(list(audio.values()), axis=0)
        self.text_mean = np.mean(list(text.values()), axis=0)
        self.places = {key: self.place(vector, text.get(key)) for key, vector in audio.items()}

    def place(self, audio: np.ndarray, text: np.ndarray | None) -> Place:
        centered = audio - self.audio_mean
        return Place(centered, STAND_IN * centered if text is None else text - self.text_mean)

    def alike(self, one: Place, other: Place) -> float:
        """What the texts add to the cosine between two sounds."""
        cross = one.text @ other.audio + other.text @ one.audio
        return float(one.text @ other.text + CROSS * cross)

    def fits(self, key: Any, query: np.ndarray) -> float:
        """How well a sound's text fits the text vector of a query."""
        return float(self.places[key].text @ (query - self.text_mean))


def space(sounds: dict[Any, Windows], rows: dict[Any, Any]) -> Space | None:
    """The space of all measured sounds, or None when there are too few, or too few with text."""
    if len(sounds) < SMALL_LIBRARY:
        return None
    known = texts()
    text = {key: known[t] for key in sounds if (t := text_of(rows[key])) in known}
    if len(text) < SMALL_LIBRARY:
        return None
    return Space({key: average(sound) for key, sound in sounds.items()}, text)


# What the user liked and disliked


def moved(
    query: np.ndarray, more_like: Iterable[Windows], less_like: Iterable[Windows]
) -> np.ndarray:
    """The query vectors, pulled toward the liked sounds and away from the disliked ones."""
    if liked := [average(sound) for sound in more_like]:
        query = query + LIKED * np.mean(liked, axis=0)
    if disliked := [average(sound) for sound in less_like]:
        query = query - DISLIKED * np.mean(disliked, axis=0)
    return _unit(query)


def marks(more_like: list[int] | None, less_like: list[int] | None) -> tuple[list[int], list[int]]:
    """Both lists without repeats, once every id is known to be a sound."""
    more, less = list(dict.fromkeys(more_like or [])), list(dict.fromkeys(less_like or []))
    if both := set(more) & set(less):
        raise TelescopeError(f"Sound {min(both)} is in both more_like and less_like.")
    for sound_id in more + less:
        library.get_sound(sound_id)
    return more, less


def unmeasured(count: int) -> str:
    return (
        f"{count} of the marked sounds haven't been measured by sound, so they're only left out of "
        "the results."
    )


# Indexing


def _make(db: sqlite3.Connection, path: Path, key: Key) -> Windows | None:
    """Make and keep the vectors of one file. A file that can't be used is remembered, so it isn't retried."""
    try:
        starts, windows = features(path)
    except MemoryError:
        raise  # the file may be fine
    except Exception:  # noqa: BLE001 - one damaged file must never stop the rest
        if not path.is_file():
            raise FileNotFoundError(path) from None  # the drive went away, so try again later
        sound = None
    else:
        sound = Windows(tuple(starts), _unit(encode_audio(windows)).astype(np.float32))
        if not np.isfinite(sound.vectors).all():
            sound = None
    blobs = [None, None]
    if sound:
        blobs = [np.array(sound.starts, dtype=np.float64).tobytes(), sound.vectors.tobytes()]
    db.execute("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?, ?)", [*key, VERSION, *blobs])
    db.commit()
    return sound


def vectors_for(path: Path) -> Windows | None:
    """The vectors of one file, made now if they're missing and the model is ready."""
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


def waiting(
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    only: Iterable[str] = (),
) -> list[sqlite3.Row]:
    """The indexed sounds without vectors, in the order to make them."""
    known = _known()
    rows = _rows(library_name, folder, category, only)
    return [row for row in _in_order(rows) if _key(row) not in known]


def _key(row: Any) -> Key:
    return row["file_name"], row["size"]


def _rows(
    library_name: str | None, folder: str | None, category: str | None, only: Iterable[str]
) -> list[sqlite3.Row]:
    """The sounds that pass, where only wants one of its texts in their library or path."""
    clauses, params = library.filter_sql(library_name, folder, category)
    with library.connect() as db:
        rows = db.execute(
            f"SELECT * FROM sounds WHERE {' AND '.join(clauses)} ORDER BY folder, file_name", params
        ).fetchall()
    names = [name.lower() for name in only]
    return [
        row
        for row in rows
        if not names or any(n in f"{row['library']}\n{row['path']}".lower() for n in names)
    ]


def texts_waiting(
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    only: Iterable[str] = (),
) -> list[str]:
    """The titles and tags of measured sounds that are new or were changed since."""
    if not (made := _known(usable=True)):
        return []
    rows = [r for r in _rows(library_name, folder, category, only) if _key(r) in made]
    known = {"", *texts()}
    return [text for text in dict.fromkeys(map(text_of, rows)) if text not in known]


def _known(usable: bool = False) -> set[Key]:
    if not (config.data_dir() / "sound.db").exists():
        return set()
    sql = "SELECT file_name, size FROM vectors WHERE version = ?"
    with _store() as db:
        return set(db.execute(sql + " AND vectors IS NOT NULL" * usable, [VERSION]))


def minutes(rows: list[sqlite3.Row]) -> float:
    """Roughly how long these sounds take."""
    count = sum(min(MAX_WINDOWS, math.ceil((r["duration"] or 0) / WINDOW_SECONDS)) for r in rows)
    return round(count * SECONDS_PER_WINDOW / 60, 1)


def index(
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    only: Iterable[str] = (),
    progress: Callable[[int, list[sqlite3.Row]], None] = lambda *_: None,
    keep_going: Callable[[], bool] = lambda: True,
) -> dict[str, int]:
    """Make the vectors that are missing, and those of sounds and tags added meanwhile.

    Every finished sound is kept. progress gets the number done and the sounds that are left.
    """
    sound_model.require()
    tried: set[Key] = set()
    made = skipped = 0

    def left() -> list[sqlite3.Row]:
        rows = waiting(library_name, folder, category, only)
        return [row for row in rows if _key(row) not in tried]

    with _store() as db:
        read = set(texts())
        while True:
            for text in texts_waiting(library_name, folder, category, only):
                if not keep_going():
                    return {"measured_now": made, "skipped": skipped}
                _keep_text(db, text)
                read.add(text)
            if not (queue := left()):
                return {"measured_now": made, "skipped": skipped}
            for i, row in enumerate(queue):
                key, path = _key(row), Path(row["path"])
                if key in tried:
                    continue  # a copy of one that's done
                if not keep_going():
                    return {"measured_now": made, "skipped": skipped}
                tried.add(key)
                try:
                    if path.stat().st_size != row["size"]:
                        raise FileNotFoundError(path)  # it changed, so it needs a rescan
                    sound = _make(db, path, key)
                except OSError:
                    skipped += 1
                    continue
                if sound and (text := text_of(row)) and text not in read:
                    _keep_text(db, text)
                    read.add(text)
                made += 1
                progress(made, queue[i + 1 :])


# Text search


def strength(match: float) -> str:
    return next(name for least, name in STRENGTHS if match >= least)


def search(
    query: str,
    rows: dict[int, sqlite3.Row],
    tagged: list[int],
    share: dict[int, float],
    more_like: Sequence[int] = (),
    less_like: Sequence[int] = (),
) -> tuple[dict[int, Match | None] | None, list[str]]:
    """The tag matches and the rows that sound like a description, best first, and notes.

    tagged holds the ids of the tag matches, best first, and share how much of the query the tags of
    each sound cover. Each result comes with its match to the query, or None when that's below
    MIN_MATCH or not known yet. Without vectors or the model the first value is None, and the tag
    search stands as it is.
    """
    known = stored()
    sounds = _by_id(known)
    if not sounds:
        if sound_model.ready():
            note = (
                "Search by sound is set up, but no sounds are measured yet. See library_overview."
            )
            return None, [note]
        return None, []
    try:
        sound_model.require()
        text, bare = _unit(encode_text([PROMPT.format(query), query]))[:, None]
        makes_sense = bool(share)
        if not makes_sense:
            windows = np.concatenate([sound.vectors for sound in sounds.values()])
            margin = windows @ (text[0] - _empty_prompts().mean(axis=0))
            makes_sense = float(margin.max()) >= MIN_MARGIN
    except TelescopeError as error:
        return None, [f"Only tags were searched. {error}"]
    notes = []
    if missing := sum(_key(r) not in known for r in rows.values()):
        notes.append(
            f"{missing} sounds that passed the filters haven't been measured by sound, so they can "
            "only match by their tags. library_overview shows the progress."
        )
    matches = {i: compare(sound, text) for i, sound in sounds.items() if i in rows}
    closeness = {i: match.closeness for i, match in matches.items()}
    # Marked sounds change the order. What fits the words at all, and how well, stays as it was.
    pulled = closeness
    if marked := [i for i in (*more_like, *less_like) if i in sounds]:
        aim = moved(
            text,
            [sounds[i] for i in more_like if i in sounds],
            [sounds[i] for i in less_like if i in sounds],
        )
        pulled = {i: compare(sounds[i], aim).closeness for i in matches}
    if len(marked) < (len(more_like) + len(less_like)):
        notes.append(unmeasured((len(more_like) + len(less_like)) - len(marked)))
    around = space(sounds, _library_rows())
    bonus = TAG_BONUS if around else PLAIN_TAG_BONUS
    everything = {
        i: close
        + bonus * share.get(i, 0.0)
        + (TEXT_BONUS * around.fits(i, bare[0]) if around else 0.0)
        for i, close in pulled.items()
    }
    place = {i: k for k, i in enumerate(tagged)}
    both = [i for i in tagged if i in closeness]
    scores = {
        i: score
        for i, score in everything.items()
        if i in place or (makes_sense and closeness[i] >= MIN_MATCH)
    }
    # A tag match without a vector takes the place that its rank among the tag matches would have
    # if they had been sorted by the blended score. With too few to go by, it counts as typical.
    known_places = [place[i] for i in both]
    known_scores = sorted((scores[i] for i in both), reverse=True)
    for i in tagged:
        if i not in closeness:
            if len(both) >= MIN_KNOWN:
                scores[i] = float(np.interp(place[i], known_places, known_scores))
            else:
                scores[i] = TYPICAL_MATCH + bonus * share.get(i, 0.0)
    # Ties go by name, since ids follow the order the system lists files in.
    order = sorted(
        scores,
        key=lambda i: (
            -scores[i], place.get(i, len(place)), rows[i]["folder"], rows[i]["file_name"]
        ),
    )  # fmt: skip
    return {i: matches[i] if closeness.get(i, 0.0) >= MIN_MATCH else None for i in order}, notes


def _empty_prompts() -> np.ndarray:
    with _lock:
        if "empty prompts" not in _loaded:
            _loaded["empty prompts"] = _unit(encode_text(PROMPT.format(t) for t in EMPTY_PROMPTS))
        return _loaded["empty prompts"]


def checked(spelling: dict[str, str]) -> tuple[dict[str, str], set[str]]:
    """The spelling changes to trust, and the words put in by the others.

    Without the model or any vectors, every change is trusted.
    """
    if not sound_model.ready() or not _known(usable=True):
        return spelling, set()
    try:
        old, new = (
            _unit(encode_text(PROMPT.format(word) for word in words))
            for words in (spelling.keys(), spelling.values())
        )
    except TelescopeError:
        return spelling, set()
    trusted = {
        word: better
        for i, (word, better) in enumerate(spelling.items())
        if old[i] @ new[i] >= SAME_WORD
    }
    return trusted, set(spelling.values()) - set(trusted.values())


def corrected(query: str, changes: dict[str, str]) -> str:
    """The query with the spelling that the tag search settled on."""
    for word, better in changes.items():
        query = re.sub(
            rf"(?<![^\W_]){re.escape(word)}(?![^\W_])", better, query, flags=re.IGNORECASE
        )
    return " ".join(query.split())
