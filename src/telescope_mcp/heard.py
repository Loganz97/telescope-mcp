"""What a listening model heard: a short description and tags for each sound.

The notes live in their own file, heard.db, because the index can be rebuilt from the sounds and
these can't. A note is keyed by file name and size, so it survives a moved folder or a new index.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, library

SCHEMA = """
CREATE TABLE IF NOT EXISTS heard.notes (
    id INTEGER PRIMARY KEY, file_name TEXT NOT NULL, size INTEGER NOT NULL,
    description TEXT NOT NULL, tags TEXT NOT NULL, saved TEXT DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (file_name, size)
);
CREATE TABLE IF NOT EXISTS heard.listened (
    file_name TEXT NOT NULL, size INTEGER NOT NULL, PRIMARY KEY (file_name, size)
);
CREATE VIRTUAL TABLE IF NOT EXISTS heard.notes_fts USING fts5(
    description, tags, tokenize='porter unicode61'
);
"""
JOIN = "heard.notes n JOIN sounds s ON s.file_name = n.file_name AND s.size = n.size"


class Note(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sound: int | str = Field(description="The id or path you gave listen_to_sound.")
    description: str = Field(
        max_length=400,
        description="One or two plain sentences on what you heard: the source or what it resembles, "
        "how it starts, changes and ends, and its character. Leave empty to delete the note.",
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=20,
        description="5 to 15 search words that fit the sound, such as material, action, mood, "
        "texture, what it resembles and where it could be used. Only what applies, never "
        '"no reverb".',
    )


def attach(db: sqlite3.Connection, home: Path) -> None:
    db.execute("ATTACH DATABASE ? AS heard", [str(home / "heard.db")])
    if not db.execute("SELECT 1 FROM heard.sqlite_master WHERE name = 'notes_fts'").fetchone():
        db.executescript(SCHEMA)


def clean_tags(tags: list[str]) -> list[str]:
    words = (" ".join(tag.replace(",", " ").split()).lower()[:40] for tag in tags)
    return list(dict.fromkeys(word for word in words if word))


def _key(path: Path) -> tuple[str, int]:
    return path.name, os.path.getsize(path)


def mark_listened(path: Path) -> None:
    """Remember that a clip of this sound was sent, so a note about it can be accepted."""
    with library.connect() as db:
        db.execute("INSERT OR IGNORE INTO heard.listened VALUES (?, ?)", _key(path))


def save(notes: list[Note]) -> dict[str, Any]:
    saved, deleted, refused = [], [], []
    for note in notes:
        try:
            path = library.resolve(note.sound)
        except TelescopeError as error:
            refused.append({"sound": note.sound, "reason": str(error)})
            continue
        key = _key(path)
        description, tags = " ".join(note.description.split()), clean_tags(note.tags)
        with library.connect() as db:
            if not db.execute("SELECT 1 FROM sounds WHERE path = ?", [str(path)]).fetchone():
                reason = "Only sounds in the library can have notes."
            elif (
                description
                and not db.execute(
                    "SELECT 1 FROM heard.listened WHERE file_name = ? AND size = ?", key
                ).fetchone()
            ):
                reason = "No clip of this sound has been sent. Call listen_to_sound first."
            else:
                reason = ""
            if reason:
                refused.append({"sound": note.sound, "reason": reason})
                continue
            old = db.execute(
                "SELECT id FROM heard.notes WHERE file_name = ? AND size = ?", key
            ).fetchone()
            if old:
                db.execute("DELETE FROM heard.notes WHERE id = ?", [old["id"]])
                db.execute("DELETE FROM heard.notes_fts WHERE rowid = ?", [old["id"]])
            if not description:
                deleted.append(note.sound)
                continue
            row = db.execute(
                "INSERT INTO heard.notes (file_name, size, description, tags) VALUES (?, ?, ?, ?)",
                [*key, description, ", ".join(tags)],
            ).lastrowid
            db.execute(
                "INSERT INTO heard.notes_fts (rowid, description, tags) VALUES (?, ?, ?)",
                [row, description, ", ".join(tags)],
            )
            saved.append(note.sound)
    return {"saved": len(saved), "deleted": len(deleted), "refused": refused}


def notes_by_id(db: sqlite3.Connection) -> dict[int, dict[str, str]]:
    """Every note whose sound is in the index, by sound id."""
    return {
        row["id"]: {"description": row["description"], "tags": row["tags"]}
        for row in db.execute(f"SELECT s.id, n.description, n.tags FROM {JOIN}")
    }


def matches(db: sqlite3.Connection, expression: str) -> dict[int, float]:
    """Sounds whose notes match an FTS5 expression, with a score that rises with relevance."""
    return {
        row[0]: -row[1]
        for row in db.execute(
            "SELECT s.id, f.score FROM (SELECT rowid, bm25(notes_fts) AS score "
            "FROM heard.notes_fts WHERE notes_fts MATCH ?) f "
            "JOIN heard.notes n ON n.id = f.rowid "
            "JOIN sounds s ON s.file_name = n.file_name AND s.size = n.size",
            [expression],
        )
    }


def undescribed(
    library_name: str | None = None,
    folder: str | None = None,
    category: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """The next sounds without a note. Numbered takes of one sound need only one."""
    clauses, params = library.filter_sql(library_name, folder, category)
    with library.connect() as db:
        rows = db.execute(
            f"SELECT * FROM sounds WHERE {' AND '.join(clauses)} ORDER BY folder, file_name", params
        ).fetchall()
        described = notes_by_id(db)
    groups: dict[Any, list[sqlite3.Row]] = {}
    for row in rows:
        groups.setdefault(library._take_key(row), []).append(row)
    waiting = [
        takes[0] for takes in groups.values() if not any(t["id"] in described for t in takes)
    ]
    return {
        "described": len(groups) - len(waiting),
        "not_described_yet": len(waiting),
        "minutes_to_listen_to": round(sum(min(15, row["duration"]) for row in waiting) / 60, 1),
        "next": [
            {
                "id": row["id"],
                "title": row["title"] or row["file_name"],
                "folder": row["folder"],
                "seconds": round(row["duration"], 2),
            }
            for row in waiting[:limit]
        ],
    }
