"""Read the UCS metadata embedded in a sound file without loading its audio.

Ocular Sounds embeds the full UCS record in an iXML chunk. Files from other vendors may carry only
a bext description or a UCS-style file name, so each source fills in what the previous one lacks.
"""

from __future__ import annotations

import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

MAX_METADATA_CHUNK = 4 * 1024 * 1024
# Chunks worth carrying over to an edited copy. ID3 is left out because it holds the cover art.
COPYABLE_CHUNKS = (b"bext", b"iXML", b"LIST", b"_PMX")


@dataclass
class SoundInfo:
    title: str = ""
    library: str = ""
    category: str = ""
    subcategory: str = ""
    cat_id: str = ""
    vendor_category: str = ""
    keywords: str = ""
    description: str = ""
    musical_key: str = ""
    bpm: str = ""
    duration: float = 0.0
    sample_rate: int = 0
    bit_depth: int = 0
    channels: int = 0


def iter_chunks(file: BinaryIO, size: int):
    """Yield (id, offset, length) for each chunk of a RIFF, RF64 or BW64 file."""
    header = file.read(12)
    if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64", b"BW64") or header[8:] != b"WAVE":
        raise ValueError("not a WAV file")
    data64 = None
    position = 12
    while position + 8 <= size:
        file.seek(position)
        head = file.read(8)
        if len(head) < 8:
            return
        name, length = struct.unpack("<4sI", head)
        if name == b"ds64" and length >= 16:
            data64 = struct.unpack("<QQ", file.read(16))[1]
        elif name == b"data" and length == 0xFFFFFFFF and data64 is not None:
            length = data64
        start = position + 8
        yield name, start, min(length, size - start)
        position = start + length + (length & 1)


def read_chunks(path: Path, wanted: tuple[bytes, ...]) -> list[tuple[bytes, bytes]]:
    found = []
    with open(path, "rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        for name, start, length in iter_chunks(file, size):
            if name in wanted and length <= MAX_METADATA_CHUNK:
                file.seek(start)
                found.append((name, file.read(length)))
    return found


def _decode(raw: bytes) -> str:
    raw = raw.split(b"\0", 1)[0]
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace").strip()


def _parse_ixml(raw: bytes) -> dict[str, str]:
    raw = raw.strip(b"\0 \r\n\t")
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        return {}
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return {}
    fields: dict[str, str] = {}
    # USER is Soundminer's block and the most complete. ASWG is the open equivalent.
    for section in ("ASWG", "USER"):
        for block in root.iter(section):
            for node in block:
                text = (node.text or "").strip()
                if text:
                    fields[node.tag.upper()] = text
    return fields


def _from_filename(stem: str) -> dict[str, str]:
    """UCS names look like CatID_VENDOR CATEGORY-Title_Creator_Source."""
    parts = stem.split("_")
    if len(parts) < 2 or not re.fullmatch(r"[A-Z]{2,}[A-Za-z]*", parts[0]):
        return {"title": stem.replace("_", " ").strip()}
    vendor, separator, title = parts[1].partition("-")
    return {
        "cat_id": parts[0],
        "vendor_category": vendor.strip() if separator else "",
        "title": (title if separator else vendor).strip(),
        "library": parts[3].strip() if len(parts) > 3 else "",
    }


def _read_wav(path: Path) -> SoundInfo:
    info = SoundInfo()
    fields: dict[str, str] = {}
    bext_description = ""
    data_bytes = byte_rate = 0
    with open(path, "rb") as file:
        size = file.seek(0, 2)
        file.seek(0)
        for name, start, length in iter_chunks(file, size):
            if name == b"fmt " and length >= 16:
                file.seek(start)
                _, info.channels, info.sample_rate, byte_rate, _, info.bit_depth = struct.unpack(
                    "<HHIIHH", file.read(16)
                )
            elif name == b"data":
                data_bytes = length
            elif name in (b"bext", b"iXML") and length <= MAX_METADATA_CHUNK:
                file.seek(start)
                raw = file.read(length)
                if name == b"bext":
                    bext_description = _decode(raw[:256])
                else:
                    fields = _parse_ixml(raw)
    if not byte_rate:
        raise ValueError("no audio format found")
    info.duration = data_bytes / byte_rate
    info.title = fields.get("TRACKTITLE") or fields.get("SONGTITLE", "")
    info.library = fields.get("LIBRARY", "")
    info.category = fields.get("CATEGORY", "")
    info.subcategory = fields.get("SUBCATEGORY", "")
    info.cat_id = fields.get("CATID", "")
    info.vendor_category = fields.get("VENDORCATEGORY", "")
    info.keywords = fields.get("KEYWORDS") or fields.get("NOTES", "")
    info.description = fields.get("DESCRIPTION") or bext_description
    info.musical_key = fields.get("INKEY", "")
    info.bpm = fields.get("BPM") or fields.get("TEMPO", "")
    return info


def _read_other(path: Path) -> SoundInfo:
    import soundfile

    info = soundfile.info(path)
    return SoundInfo(duration=info.duration, sample_rate=info.samplerate, channels=info.channels)


def read_info(path: Path) -> SoundInfo:
    info = _read_wav(path) if path.suffix.lower() in (".wav", ".wave") else _read_other(path)
    for key, value in _from_filename(path.stem).items():
        if not getattr(info, key):
            setattr(info, key, value)
    return info


_IXML_TIME = re.compile(
    rb"<((?:BWF_TIME_REFERENCE|TIMESTAMP_SAMPLES_SINCE_MIDNIGHT)_(?:HIGH|LOW|HI|LO))>[^<]*</\1>"
)


def _clear_recording_time(name: bytes, raw: bytes) -> bytes:
    """Set the original recording's clock time to zero.

    It counts samples from midnight, so it's wrong for a file that was trimmed or resampled, and
    some editors use it to place a clip on the timeline.
    """
    if name == b"bext" and len(raw) >= 346:
        return raw[:338] + bytes(8) + raw[346:]
    if name == b"iXML":
        return _IXML_TIME.sub(rb"<\1>0</\1>", raw)
    return raw


def copy_metadata(source: Path, target: Path) -> None:
    """Append the source's descriptive chunks to a freshly written WAV, so it stays searchable.

    The recording time is cleared, because the new file is a different piece of audio.
    """
    if source.suffix.lower() not in (".wav", ".wave"):
        return
    try:
        chunks = [
            (name, _clear_recording_time(name, raw))
            for name, raw in read_chunks(source, COPYABLE_CHUNKS)
        ]
    except (OSError, ValueError):
        return
    with open(target, "r+b") as file:
        if file.read(4) != b"RIFF":
            return
        end = file.seek(0, 2)
        if end & 1:
            file.write(b"\0")
        file.writelines(
            struct.pack("<4sI", name, len(raw)) + raw + b"\0" * (len(raw) & 1)
            for name, raw in chunks
        )
        riff_size = file.tell() - 8
        if riff_size > 0xFFFFFFFF:
            file.truncate(end)
            return
        file.seek(4)
        file.write(struct.pack("<I", riff_size))
