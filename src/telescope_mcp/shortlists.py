"""Named lists of picked sounds that last from one chat to the next.

They live in shortlists.db and hold paths, because sound ids change when a file moves. They're
separate from Telescope's own collections, and nothing here ever touches a sound file.
"""

from __future__ import annotations

import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from . import TelescopeError, config, library
from .metadata import read_info

MAX_NAME = 100
MAX_NOTE = 1000


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sound: int | str = Field(description="A sound id, or the path of a file this server made.")
    note: str | None = Field(
        None, max_length=MAX_NOTE, description="Why it was picked, such as 'door slam, scene 4'."
    )


@contextmanager
def _store() -> Iterator[sqlite3.Connection]:
    home = config.data_dir()
    home.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(home / "shortlists.db", timeout=30)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute(
            "CREATE TABLE IF NOT EXISTS projects "
            "(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS picks (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "project INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE, "
            "path TEXT NOT NULL, size INTEGER NOT NULL, note TEXT NOT NULL, added INTEGER, "
            "UNIQUE (project, path))"
        )
        with db:
            yield db
    finally:
        db.close()


def _project(db: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = db.execute("SELECT * FROM projects WHERE name = ?", [name]).fetchone()
    if row is None:
        names = [r["name"] for r in db.execute("SELECT name FROM projects ORDER BY name")]
        known = "The projects are: " + ", ".join(names) + "." if names else "There are none yet."
        raise TelescopeError(f'There\'s no project called "{name}". {known}')
    return row


def change(
    project: str,
    add: list[Pick] | None = None,
    remove: list[int | str] | None = None,
    delete_project: bool = False,
) -> dict[str, Any]:
    name = " ".join(project.split())
    if not name or len(name) > MAX_NAME:
        raise TelescopeError(f"Give a project name of 1 to {MAX_NAME} characters.")
    if delete_project and (add or remove):
        raise TelescopeError("Use delete_project by itself.")
    if not (add or remove or delete_project):
        raise TelescopeError("Say what to change with add, remove or delete_project.")
    # Check every sound before changing anything, so a bad one leaves the list as it was.
    adding = []
    for pick in add or []:
        path = library.resolve(pick.sound)
        adding.append((str(path), path.stat().st_size, pick.note))
    with _store() as db:
        if delete_project:
            row = _project(db, name)
            count = db.execute(
                "SELECT count(*) FROM picks WHERE project = ?", [row["id"]]
            ).fetchone()[0]
            db.execute("DELETE FROM projects WHERE id = ?", [row["id"]])
            return {
                "deleted_project": row["name"],
                "picks_dropped": count,
                "note": "Only the list was deleted. The sound files are untouched.",
            }
        if adding:
            db.execute("INSERT OR IGNORE INTO projects (name) VALUES (?)", [name])
        row = _project(db, name)
        removed, not_found = 0, []
        for item in remove or []:
            if isinstance(item, int) or item.strip().isdigit():
                column, value = "id", int(item)
            else:
                column, value = "path", item
            done = db.execute(
                f"DELETE FROM picks WHERE project = ? AND {column} = ?", [row["id"], value]
            ).rowcount
            removed += done
            if not done:
                not_found.append(item)
        added = updated = 0
        for path, size, note in adding:
            old = db.execute(
                "SELECT id FROM picks WHERE project = ? AND path = ?", [row["id"], path]
            ).fetchone()
            if old is None:
                db.execute(
                    "INSERT INTO picks (project, path, size, note, added) VALUES (?, ?, ?, ?, ?)",
                    [row["id"], path, size, note or "", int(time.time())],
                )
                added += 1
            else:
                if note is not None:
                    db.execute("UPDATE picks SET note = ? WHERE id = ?", [note, old["id"]])
                db.execute("UPDATE picks SET size = ? WHERE id = ?", [size, old["id"]])
                updated += 1
        total = db.execute("SELECT count(*) FROM picks WHERE project = ?", [row["id"]]).fetchone()[
            0
        ]
    result: dict[str, Any] = {"project": row["name"], "picks": total}
    if adding:
        result |= {"added": added, "already_there": updated}
    if remove:
        result["removed"] = removed
    if not_found:
        result["not_found"] = not_found
        result["note"] = (
            "Use the pick numbers that show_shortlist returns. Sound ids don't work here."
        )
    return result


def show(project: str | None = None) -> dict[str, Any]:
    with _store() as db:
        if project is None:
            rows = db.execute(
                "SELECT name, count(picks.id) AS picks FROM projects "
                "LEFT JOIN picks ON picks.project = projects.id GROUP BY projects.id ORDER BY name"
            ).fetchall()
            return {"projects": [dict(row) for row in rows]}
        row = _project(db, " ".join(project.split()))
        picks = db.execute(
            "SELECT * FROM picks WHERE project = ? ORDER BY added, id", [row["id"]]
        ).fetchall()
        with library.connect() as index:
            results = [_describe(db, index, pick) for pick in picks]
    return {"project": row["name"], "picks": [item for item in results if item]}


def _describe(
    db: sqlite3.Connection, index: sqlite3.Connection, pick: sqlite3.Row
) -> dict[str, Any] | None:
    path, notes = pick["path"], []
    if not os.path.isfile(path):
        moved = [
            found["path"]
            for found in index.execute(
                "SELECT path FROM sounds WHERE file_name = ? AND size = ?",
                [Path(path).name, pick["size"]],
            )
            if os.path.isfile(found["path"])
        ]
        if len(moved) == 1:
            taken = db.execute(
                "SELECT 1 FROM picks WHERE project = ? AND path = ?", [pick["project"], moved[0]]
            ).fetchone()
            if taken:  # the moved file was saved again, so the old entry adds nothing
                db.execute("DELETE FROM picks WHERE id = ?", [pick["id"]])
                return None
            db.execute("UPDATE picks SET path = ? WHERE id = ?", [moved[0], pick["id"]])
            notes.append(f"The file moved from {path}. The pick now points to its new place.")
            path = moved[0]
        elif moved:
            notes.append(
                f"The file is gone and {len(moved)} indexed files share its name and size, so it "
                "wasn't relinked."
            )
        else:
            notes.append(
                "The file is missing. Reconnect its drive, or call index_library if it was moved."
            )
    item: dict[str, Any] = {
        "pick": pick["id"],
        "note": pick["note"],
        "file_available": os.path.isfile(path),
        "path": path,
    }
    found = index.execute("SELECT * FROM sounds WHERE path = ?", [path]).fetchone()
    if found:
        item |= {
            "id": found["id"],
            "title": found["title"] or found["file_name"],
            "library": found["library"],
            "vendor_category": found["vendor_category"],
            "seconds": round(found["duration"], 2),
        }
    else:
        item["title"] = Path(path).stem
        if item["file_available"]:
            try:
                item["seconds"] = round(read_info(Path(path)).duration, 2)
            except Exception:  # noqa: BLE001 - a damaged file still belongs on the list
                notes.append("The file can't be read.")
            if not index.execute("SELECT 1 FROM exports WHERE path = ?", [path]).fetchone():
                notes.append("This file is no longer in the index.")
    if notes:
        item["status"] = " ".join(notes)
    return item
