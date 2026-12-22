"""The searchable index of the user's sound files."""

from __future__ import annotations

import difflib
import math
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

from . import TelescopeError, config
from .metadata import read_info

SCHEMA_VERSION = 1
MAX_FOLDERS = 250
SCHEMA = """
CREATE TABLE IF NOT EXISTS roots (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS exports (path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS sounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL UNIQUE,
    root TEXT NOT NULL,
    folder TEXT NOT NULL,
    file_name TEXT NOT NULL,
    title TEXT, library TEXT, category TEXT, subcategory TEXT, cat_id TEXT,
    vendor_category TEXT, keywords TEXT, description TEXT, musical_key TEXT, bpm TEXT,
    duration REAL, sample_rate INTEGER, bit_depth INTEGER, channels INTEGER,
    size INTEGER, mtime INTEGER
);
CREATE INDEX IF NOT EXISTS sounds_root ON sounds(root);
CREATE VIRTUAL TABLE IF NOT EXISTS sounds_fts USING fts5(
    title, keywords, description, category, subcategory, vendor_category, library, folder,
    content='sounds', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS sounds_insert AFTER INSERT ON sounds BEGIN
    INSERT INTO sounds_fts(rowid, title, keywords, description, category, subcategory,
        vendor_category, library, folder)
    VALUES (new.id, new.title, new.keywords, new.description, new.category, new.subcategory,
        new.vendor_category, new.library, new.folder);
END;
CREATE TRIGGER IF NOT EXISTS sounds_delete AFTER DELETE ON sounds BEGIN
    INSERT INTO sounds_fts(sounds_fts, rowid, title, keywords, description, category, subcategory,
        vendor_category, library, folder)
    VALUES ('delete', old.id, old.title, old.keywords, old.description, old.category,
        old.subcategory, old.vendor_category, old.library, old.folder);
END;
CREATE TRIGGER IF NOT EXISTS sounds_update AFTER UPDATE ON sounds BEGIN
    INSERT INTO sounds_fts(sounds_fts, rowid, title, keywords, description, category, subcategory,
        vendor_category, library, folder)
    VALUES ('delete', old.id, old.title, old.keywords, old.description, old.category,
        old.subcategory, old.vendor_category, old.library, old.folder);
    INSERT INTO sounds_fts(rowid, title, keywords, description, category, subcategory,
        vendor_category, library, folder)
    VALUES (new.id, new.title, new.keywords, new.description, new.category, new.subcategory,
        new.vendor_category, new.library, new.folder);
END;
"""
# bm25 weights, in the column order of sounds_fts.
WEIGHTS = "10.0, 5.0, 3.0, 4.0, 4.0, 4.0, 2.0, 3.0"
TEXT_COLUMNS = (
    "title", "keywords", "description", "category", "subcategory", "vendor_category", "library",
    "folder",
)  # fmt: skip
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "effect", "effects", "for", "from", "in", "into", "is",
    "it", "like", "of", "on", "or", "sfx", "some", "sound", "sounds", "that", "the", "then",
    "this", "to", "with",
}  # fmt: skip
INFO_COLUMNS = (
    "title", "library", "category", "subcategory", "cat_id", "vendor_category", "keywords",
    "description", "musical_key", "bpm", "duration", "sample_rate", "bit_depth", "channels",
)  # fmt: skip

Match = Literal["words", "contains", "starts_with", "ends_with", "equals"]
Field = Literal[
    "any", "title", "keywords", "description", "category", "subcategory", "cat_id",
    "vendor_category", "library", "folder", "file_name", "heard",
]  # fmt: skip


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    from . import heard  # heard needs this module too

    db = sqlite3.connect(home / "index.db", timeout=30)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        elif version != SCHEMA_VERSION:
            raise TelescopeError(
                f"The index at {home / 'index.db'} was made by a different version of "
                "telescope-mcp. Delete that file and index the library again."
            )
        heard.attach(db, home)
        with db:
            yield db
    finally:
        db.close()


# Indexing


def _walk(root: Path) -> Iterator[os.DirEntry]:
    stack = [str(root)]
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith(".") or entry.name == "__MACOSX":
                continue
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
            elif Path(entry.name).suffix.lower() in config.AUDIO_EXTENSIONS and entry.is_file():
                yield entry


def _scan(db: sqlite3.Connection, root: Path) -> dict[str, Any]:
    known = {
        row["path"]: (row["size"], row["mtime"])
        for row in db.execute("SELECT path, size, mtime FROM sounds WHERE root = ?", [str(root)])
    }
    columns = ("path", "root", "folder", "file_name", *INFO_COLUMNS, "size", "mtime")
    upsert = (
        f"INSERT INTO sounds ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
        "ON CONFLICT(path) DO UPDATE SET "
        + ", ".join(f"{name} = excluded.{name}" for name in columns[1:])
    )
    seen: set[str] = set()
    added = updated = 0
    unreadable: list[str] = []
    for entry in _walk(root):
        path = Path(entry.path)
        stat = entry.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if known.get(entry.path) == stamp:
            seen.add(entry.path)
            continue
        try:
            info = read_info(path)
        except Exception:  # noqa: BLE001 - a damaged file must never stop the rest of the scan
            unreadable.append(entry.path)
            continue
        seen.add(entry.path)
        folder = path.parent.relative_to(root).as_posix()
        values = [getattr(info, name) for name in INFO_COLUMNS]
        db.execute(upsert, [entry.path, str(root), folder, path.name, *values, *stamp])
        if entry.path in known:
            updated += 1
        else:
            added += 1
        if (added + updated) % 500 == 0:
            db.commit()  # keep progress if the client gives up on a very large first scan
    gone = known.keys() - seen
    db.executemany("DELETE FROM sounds WHERE path = ?", [(path,) for path in gone])
    return {
        "folder": str(root),
        "added": added,
        "updated": updated,
        "removed": len(gone),
        "unreadable": unreadable[:20],
        "unreadable_count": len(unreadable),
    }


def index_library(
    add_folder: str | None = None, remove_folder: str | None = None
) -> dict[str, Any]:
    started = time.monotonic()
    with connect() as db:
        if remove_folder:
            target = str(Path(remove_folder).expanduser().resolve())
            if not db.execute("DELETE FROM roots WHERE path = ?", [target]).rowcount:
                raise TelescopeError(f"{target} isn't one of the indexed folders.")
            db.execute("DELETE FROM sounds WHERE root = ?", [target])
        roots = [Path(row["path"]) for row in db.execute("SELECT path FROM roots")]
        if add_folder:
            folder = Path(add_folder).expanduser().resolve()
            if not folder.is_dir():
                raise TelescopeError(f"{folder} isn't a folder on this computer.")
            roots.append(folder)
        elif not roots and not remove_folder:
            roots = config.telescope_folders()
            if not roots:
                raise TelescopeError(
                    "Telescope has no library folders set up yet. Call index_library with "
                    "add_folder set to the folder that holds the user's sounds."
                )
        offline = [root for root in roots if not root.is_dir()]
        online = config.outermost([root for root in roots if root.is_dir()])
        # A new parent folder takes over the sounds of any folder inside it.
        db.execute("DELETE FROM roots")
        db.executemany("INSERT INTO roots VALUES (?)", [(str(r),) for r in [*offline, *online]])
        for old in roots:
            for new in online:
                if old != new and old.is_relative_to(new):
                    db.execute("UPDATE sounds SET root = ? WHERE root = ?", [str(new), str(old)])
        scans = [_scan(db, root) for root in online]
        total = db.execute("SELECT count(*) FROM sounds").fetchone()[0]
    return {
        "total_sounds": total,
        "scanned": scans,
        "offline_folders": [str(root) for root in offline],
        "zip_files_not_extracted": _zips(online),
        "seconds": round(time.monotonic() - started, 1),
    }


def rescan_if_changed() -> bool:
    """Update the index if files were added, changed or removed. Only reads when nothing was."""
    with connect() as db:
        roots = [Path(row["path"]) for row in db.execute("SELECT path FROM roots")]
        known: dict[str, dict[str, tuple]] = {}
        for row in db.execute("SELECT root, path, size, mtime FROM sounds"):
            known.setdefault(row["root"], {})[row["path"]] = (row["size"], row["mtime"])
    changed = False
    for root in filter(Path.is_dir, roots):
        found = {}
        for entry in _walk(root):
            stat = entry.stat()
            found[entry.path] = (stat.st_size, stat.st_mtime_ns)
        if not found and known.get(str(root)):
            return False  # more likely a drive that isn't there than a library that was emptied
        changed = changed or found != known.get(str(root), {})
    if changed:
        index_library()
    return changed


def _zips(roots: list[Path]) -> list[str]:
    """Downloaded libraries that are still zipped, which the scan can't see inside."""
    return sorted(str(path) for root in roots for path in root.glob("*.zip"))


def status() -> dict[str, Any]:
    from . import background

    by_sound = background.status()
    with connect() as db:
        roots = [Path(row["path"]) for row in db.execute("SELECT path FROM roots")]
        libraries = db.execute(
            "SELECT coalesce(nullif(library, ''), 'Unknown') AS library, count(*) AS sounds, "
            "round(sum(duration) / 60, 1) AS minutes FROM sounds GROUP BY 1 ORDER BY 1"
        ).fetchall()
        categories = db.execute(
            "SELECT category, group_concat(DISTINCT vendor_category) AS vendor_categories, "
            "count(*) AS sounds FROM sounds WHERE category != '' GROUP BY 1 ORDER BY 3 DESC"
        ).fetchall()
        folders = db.execute(
            "SELECT folder, count(*) AS sounds FROM sounds GROUP BY 1 ORDER BY 1"
        ).fetchall()
        total = db.execute("SELECT count(*) FROM sounds").fetchone()[0]
        collections = {}
        for name, paths in config.telescope_collections().items():
            ids = [_id_for(db, path) for path in paths]
            collections[name] = [i for i in ids if i is not None]
    return {
        "total_sounds": total,
        "folders": [{"path": str(root), "online": root.is_dir()} for root in roots],
        "libraries": [dict(row) for row in libraries],
        "sound_folders": {row["folder"]: row["sounds"] for row in folders[:MAX_FOLDERS]},
        "sound_folders_not_shown": max(0, len(folders) - MAX_FOLDERS),
        "categories": [dict(row) for row in categories],
        "telescope_collections": collections,
        "folders_telescope_knows": [str(path) for path in config.telescope_folders()],
        "zip_files_not_extracted": _zips([root for root in roots if root.is_dir()]),
        "export_folder": str(config.export_dir()),
        **({"search_by_sound": by_sound} if by_sound else {}),
    }


# Looking up single sounds


def _id_for(db: sqlite3.Connection, path: Path) -> int | None:
    row = db.execute("SELECT id FROM sounds WHERE path = ?", [str(path)]).fetchone()
    return row["id"] if row else None


def get_sound(sound_id: int) -> dict[str, Any]:
    from . import heard

    with connect() as db:
        row = db.execute("SELECT * FROM sounds WHERE id = ?", [sound_id]).fetchone()
        note = heard.notes_by_id(db).get(sound_id)
    if row is None:
        raise TelescopeError(f"There's no sound with id {sound_id}. Search again for current ids.")
    result = {key: value for key, value in dict(row).items() if key not in ("mtime", "root")}
    result["duration"] = round(row["duration"], 3)
    result["file_available"] = os.path.isfile(row["path"])
    if note:
        result["heard"] = note
    return result


def resolve(sound: int | str) -> Path:
    """Turn a sound id, or the path of an indexed or exported file, into a readable file.

    Only files the user put in the index, or that this server made, are reachable.
    """
    if isinstance(sound, str) and sound.strip().isdigit():
        sound = int(sound)
    if isinstance(sound, int):
        path = Path(get_sound(sound)["path"])
    else:
        path = Path(sound)
        with connect() as db:
            known = (
                _id_for(db, path) is not None
                or db.execute("SELECT 1 FROM exports WHERE path = ?", [str(path)]).fetchone()
            )
        if not known:
            raise TelescopeError(
                f"{sound} isn't in the index. Use an id from search_sounds, or the path of a file "
                "that edit_sound or make_variations returned."
            )
    if not path.is_file():
        raise TelescopeError(
            f"{path} is missing. If it's on an external drive, reconnect the drive. "
            "If it was moved, call index_library to rescan."
        )
    return path


def record_export(path: Path) -> None:
    with connect() as db:
        db.execute("INSERT OR IGNORE INTO exports VALUES (?)", [str(path)])


# Search


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def _like(text: str) -> str:
    return re.sub(r"([\\%_])", r"\\\1", text)


def _term(word: str, column: str | None) -> str:
    """An FTS5 term. Words match by prefix, but one or two letters (a key, "UI") match exactly."""
    prefix = "" if column is None else f"{column} : "
    return f'{prefix}"{word}"' + ("*" if len(word) > 2 else "")


def _hits(db: sqlite3.Connection, word: str, column: str | None) -> set[int]:
    """Sounds with a word in their tags, or in what a listening model wrote about them."""
    from . import heard

    found: set[int] = set()
    if column != "heard":
        query = _term(word, column)
        found |= {
            row[0]
            for row in db.execute("SELECT rowid FROM sounds_fts WHERE sounds_fts MATCH ?", [query])
        }
    if column in (None, "heard"):
        found |= heard.matches(db, _term(word, None)).keys()
    return found


def _vocabulary(db: sqlite3.Connection) -> list[str]:
    words: set[str] = set()
    for row in db.execute(f"SELECT {', '.join(TEXT_COLUMNS)} FROM sounds"):
        for value in row:
            words.update(_words(value or ""))
    for row in db.execute("SELECT description, tags FROM heard.notes"):
        words.update(_words(f"{row[0]} {row[1]}"))
    return [word for word in words if len(word) > 2]


def _take_key(row: sqlite3.Row) -> tuple[str, str]:
    """Numbered takes of one sound share a folder and a title apart from the trailing number."""
    return row["folder"], re.sub(r"[\s_-]*\d+$", "", row["title"] or row["file_name"]).lower()


def filter_sql(
    library: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
) -> tuple[list[str], list[Any]]:
    """WHERE clauses over the sounds table for the filters that tools share."""
    clauses, params = ["1=1"], []
    if library:
        clauses.append("library LIKE ? ESCAPE '\\'")
        params.append(f"%{_like(library)}%")
    if folder:
        clauses.append("folder LIKE ? ESCAPE '\\'")
        params.append(f"%{_like(folder.replace(chr(92), '/').strip('/'))}%")
    if category:
        names = ("category", "subcategory", "vendor_category", "cat_id")
        clauses.append("(" + " OR ".join(f"{n} LIKE ? ESCAPE '\\'" for n in names) + ")")
        params += [f"%{_like(category)}%"] * len(names)
    if min_seconds is not None:
        clauses.append("duration >= ?")
        params.append(min_seconds)
    if max_seconds is not None:
        clauses.append("duration <= ?")
        params.append(max_seconds)
    return clauses, params


def search(
    query: str = "",
    *,
    field: Field = "any",
    match: Match = "words",
    exclude: str = "",
    library: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    group_takes: bool = True,
    limit: int = 20,
    offset: int = 0,
    more_like: list[int] | None = None,
    less_like: list[int] | None = None,
) -> dict[str, Any]:
    from . import vectors

    more_like, less_like = vectors.marks(more_like, less_like)
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    clauses, params = filter_sql(library, folder, category, min_seconds, max_seconds)
    from . import heard

    query = query.strip()
    if query and match != "words":
        patterns = {
            "contains": f"%{_like(query)}%",
            "starts_with": f"{_like(query)}%",
            "ends_with": f"%{_like(query)}",
            "equals": _like(query),
        }
        names = (*TEXT_COLUMNS, "file_name") if field == "any" else (field,)
        tests = [f"{n} LIKE ? ESCAPE '\\'" for n in names if n != "heard"]
        if field in ("any", "heard"):
            tests += [
                f"id IN (SELECT s.id FROM {heard.JOIN} WHERE n.{n} LIKE ? ESCAPE '\\')"
                for n in ("description", "tags")
            ]
        clauses.append("(" + " OR ".join(tests) + ")")
        params += [patterns[match]] * len(tests)

    notes: list[str] = []
    spelling: dict[str, str] = {}
    share: dict[int, float] = {}
    with connect() as db:
        total = db.execute("SELECT count(*) FROM sounds").fetchone()[0]
        if not total:
            raise TelescopeError("Nothing is indexed yet. Call index_library first.")
        described = heard.notes_by_id(db)
        rows = {
            row["id"]: row
            for row in db.execute(f"SELECT * FROM sounds WHERE {' AND '.join(clauses)}", params)
        }
        passing = dict(rows)
        scores: dict[int, float] = dict.fromkeys(rows, 0.0)
        if query and match == "words":
            if field not in ("any", "heard", *TEXT_COLUMNS):
                raise TelescopeError(f'Searching {field} needs match set to "contains".')
            column = None if field == "any" else field
            all_words = list(dict.fromkeys(_words(query)))
            words = [word for word in all_words if word not in STOPWORDS] or all_words
            if not words:
                raise TelescopeError("The query has no words to search for.")
            hits: dict[str, set[int]] = {}
            vocabulary: list[str] | None = None
            for word in words:
                found = _hits(db, word, column)
                if not found and len(word) > 3:
                    vocabulary = _vocabulary(db) if vocabulary is None else vocabulary
                    close = difflib.get_close_matches(word, vocabulary, 1, 0.8)
                    if close and (found := _hits(db, close[0], column)):
                        spelling[word] = word = close[0]
                hits[word] = found
            guesses: set[str] = set()
            if spelling and field == "any":
                spelling, guesses = vectors.checked(spelling)
            notes += [
                f'No match for "{old}", so "{new}" was used.' for old, new in spelling.items()
            ]
            if guesses:
                close_words = ", ".join(sorted(guesses))
                notes.append(f"Sounds tagged with a similar word are listed too: {close_words}.")
            everywhere = set.intersection(*hits.values()) & rows.keys()
            if everywhere:
                keep = everywhere
            else:
                keep = set.union(*hits.values()) & rows.keys()
                if keep and len(hits) > 1:
                    notes.append(
                        "No sound matches every word. These match some of them, best first."
                    )
            missing = [word for word, found in hits.items() if not found]
            if missing:
                notes.append("Not found anywhere: " + ", ".join(missing) + ".")
            usable = [word for word, found in hits.items() if found]
            if usable:
                bm25: dict[int, float] = {}
                if column in (None, "heard"):
                    bm25 = heard.matches(db, " OR ".join(_term(word, None) for word in usable))
                if column != "heard":
                    expression = " OR ".join(_term(word, column) for word in usable)
                    for row in db.execute(
                        f"SELECT rowid, bm25(sounds_fts, {WEIGHTS}) FROM sounds_fts "
                        "WHERE sounds_fts MATCH ?",
                        [expression],
                    ):
                        bm25[row[0]] = bm25.get(row[0], 0.0) - row[1]
                # Rare words say more than common ones, so they count for more in partial matches.
                rarity = {word: math.log(1 + total / len(hits[word])) for word in usable}
                for i in keep:
                    matched = sum(rarity[word] for word in usable if i in hits[word])
                    scores[i] = matched * 1000 + bm25.get(i, 0.0)
                # The share of the query that each sound's tags cover, from 0 to 1. Words that no
                # sound has don't count.
                sure = [word for word in usable if word not in guesses]
                whole = sum(rarity[word] for word in sure)
                for word in sure:
                    for i in hits[word]:
                        share[i] = share.get(i, 0.0) + rarity[word] / whole
            rows = {i: rows[i] for i in keep}
        for word in dict.fromkeys(_words(exclude)):
            for i in _hits(db, word, None):
                rows.pop(i, None)
                passing.pop(i, None)
        if judged := {*more_like, *less_like}:
            # With grouped takes, the user marked the sound that all of its takes stand for.
            takes = {_take_key(r) for r in db.execute("SELECT * FROM sounds") if r["id"] in judged}
            for i, row in list(passing.items()):
                if i in judged or (group_takes and _take_key(row) in takes):
                    rows.pop(i, None)
                    del passing[i]

    ordered = sorted(rows.values(), key=lambda r: (-scores[r["id"]], r["folder"], r["file_name"]))
    matching = len(ordered)
    by_sound: dict[int, Any] | None = None
    if query and match == "words" and field == "any":
        by_sound, sound_notes = vectors.search(
            vectors.corrected(query, spelling),
            passing,
            [row["id"] for row in ordered],
            share,
            more_like,
            less_like,
        )
        notes += sound_notes
        if by_sound is not None:
            ordered = [passing[i] for i in by_sound]
    if by_sound is None and (more_like or less_like):
        notes.append(
            "The marked sounds are left out, but they didn't change the order. That needs a words "
            "search of every field and search by sound."
        )
    groups: dict[Any, list[sqlite3.Row]] = {}
    for row in ordered:
        groups.setdefault(_take_key(row) if group_takes else row["id"], []).append(row)
    tagged = sum(1 for takes in groups.values() if any(row["id"] in rows for row in takes))
    page = list(groups.values())[offset : offset + limit]
    results = []
    for takes in page:
        first = takes[0]
        item = {
            "id": first["id"],
            "title": first["title"] or first["file_name"],
            "library": first["library"],
            "folder": first["folder"],
            "category": "-".join(filter(None, [first["category"], first["subcategory"]])),
            "vendor_category": first["vendor_category"],
            "seconds": round(first["duration"], 2),
            "keywords": first["keywords"],
        }
        if first["description"] and first["description"] != first["keywords"]:
            item["description"] = first["description"]
        for key in ("musical_key", "bpm"):
            if first[key]:
                item[key] = first[key]
        if note := next((described[t["id"]] for t in takes if t["id"] in described), None):
            item["heard"] = note
        if by_sound is not None:
            fit = by_sound[first["id"]]
            if fit is None:
                item["matched_by"] = "tags"
            else:
                item["matched_by"] = "both" if first["id"] in rows else "sound"
                item["sound_match"] = round(fit.closeness, 2)
                item["match_strength"] = vectors.strength(fit.closeness)
                if fit.listen_from is not None:
                    item["listen_from"] = fit.listen_from
        if len(takes) > 1:
            item["other_takes"] = [
                {"id": t["id"], "title": t["title"], "seconds": round(t["duration"], 2)}
                for t in takes[1:13]
            ]
            item["take_count"] = len(takes)
        results.append(item)
    counts = {"matching_sounds": matching, "matching_groups": tagged}
    if by_sound is not None:
        counts["matched_by_sound_only"] = len(groups) - tagged
    return {
        **counts,
        "offset": offset,
        "more": offset + limit < len(groups),
        "notes": notes,
        "results": results,
    }
