"""Where things live, and what the Telescope app already knows about the user's library.

Everything that belongs to Telescope is opened read-only. The app keeps its own copy of these
files in memory while it runs, so writing to them could lose the user's collections.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

AUDIO_EXTENSIONS = {".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3", ".ogg"}


def data_dir() -> Path:
    return Path(os.environ.get("TELESCOPE_MCP_HOME") or Path.home() / ".telescope-mcp")


def _app_support_dirs() -> list[Path]:
    if override := os.environ.get("TELESCOPE_APP_DATA"):
        return [Path(override)]
    if sys.platform == "win32":
        return [Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")]
    if sys.platform == "darwin":
        library = Path.home() / "Library"
        return [library / "Application Support", library]
    return [Path.home() / ".config"]


def _read_xml(name: str) -> ET.Element | None:
    for base in _app_support_dirs():
        path = base / "AudioFolderManager" / name
        try:
            text = path.read_text(encoding="utf-8-sig")
            if "<!DOCTYPE" in text or "<!ENTITY" in text:
                continue
            return ET.fromstring(text)
        except (OSError, UnicodeDecodeError, ET.ParseError):
            continue
    return None


def _setting(name: str) -> str:
    root = _read_xml("settings.xml")
    if root is not None:
        for value in root.iter("VALUE"):
            if value.get("name") == name:
                return value.get("val") or ""
    return ""


def _paths_in(element: ET.Element) -> list[Path]:
    """Every absolute path mentioned under an element, whichever attribute or text holds it."""
    found: list[Path] = []
    for node in element.iter():
        for value in [*node.attrib.values(), node.text or ""]:
            value = value.strip()
            if value and Path(value).is_absolute():
                found.append(Path(value))
    return found


def telescope_folders() -> list[Path]:
    """Library folders that Telescope has linked, imported or indexed."""
    found: list[Path] = []
    root = _read_xml("folders.xml")
    if root is not None:
        found += _paths_in(root)
    if imported := _setting("importFolderPath"):
        found.append(Path(imported))
    for base in _app_support_dirs():
        database = base / "Telescope" / "metadata_cache.db"
        if not database.is_file():
            continue
        try:
            db = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
            try:
                rows = db.execute("SELECT DISTINCT folder_path FROM audio_files").fetchall()
            finally:
                db.close()
            found += [Path(row[0]) for row in rows if row[0]]
        except sqlite3.Error:
            continue
    return outermost([path for path in found if path.is_dir()])


def telescope_collections() -> dict[str, list[Path]]:
    """Telescope's Favorites and collections, by name."""
    root = _read_xml("collections.xml")
    if root is None:
        return {}
    return {node.get("name") or "Untitled": _paths_in(node) for node in root.iter("Collection")}


def outermost(paths: list[Path]) -> list[Path]:
    """Drop duplicates and any folder that sits inside another one in the list."""
    kept: list[Path] = []
    for path in sorted({p.resolve() for p in paths}, key=lambda p: len(p.parts)):
        if not any(path == parent or path.is_relative_to(parent) for parent in kept):
            kept.append(path)
    return kept


def export_dir() -> Path:
    if override := os.environ.get("TELESCOPE_MCP_EXPORT_DIR"):
        return Path(override).expanduser()
    if chosen := _setting("exportPath"):
        return Path(chosen)
    return Path.home() / "Music" / "Telescope MCP Exports"


def listening() -> bool:
    """Whether the server may send audio to the assistant. It may, unless the user turns it off."""
    return os.environ.get("TELESCOPE_MCP_LISTEN", "").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }
