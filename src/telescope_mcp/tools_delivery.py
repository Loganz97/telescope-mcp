"""The MCP tool that gets a batch of sounds ready for a project."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from . import audio, export
from .app import CREATE, OutputFolder, tool


@tool(CREATE)
def export_sounds(
    sounds: Annotated[list[export.ExportItem], Field(min_length=1, max_length=500)],
    output_folder: OutputFolder = None,
    subfolder: Annotated[
        str | None,
        Field(description="One folder name inside output_folder, created if it isn't there."),
    ] = None,
    sample_rate: export.SampleRate = "keep",
    bit_depth: Annotated[export.BitDepth, Field(description='"32f" is 32-bit float.')] = "keep",
    channels: Annotated[
        export.Channels,
        Field(description="mono averages the channels. stereo copies a mono sound to both."),
    ] = "keep",
    name_pattern: Annotated[
        str | None,
        Field(
            description="Names files that have no name of their own. Fields: {number} (position "
            "in sounds, zero-padded), {title}, {library}, {category}, {original} (the source "
            'file name). Such as "scene03_{number}_{title}". Without it, original names are kept.'
        ),
    ] = None,
    operations: Annotated[
        list[audio.Operation] | None,
        Field(description="The same edits as edit_sound, applied to every sound."),
    ] = None,
    match_loudness: export.MatchLoudness | None = None,
    write_list: Annotated[
        bool,
        Field(
            description="Also write a CSV of names, sources and rights text for license records."
        ),
    ] = False,
    append_to_list: Annotated[
        str | None, Field(description="Only set by continue_with, to keep one list.")
    ] = None,
) -> dict[str, Any]:
    """Copy, convert, batch edit and loudness match many sounds into a folder.

    The steps run in this order on each sound: operations, channels and sample rate, loudness, bit
    depth. Each is optional. A sound that needs no change is copied byte for byte. Converted files
    are WAV and keep the source's metadata. Originals are never changed and existing files are
    never replaced (a number is added to the name).

    Check results: a bad item reports an error and the others still export. Long batches return
    continue_with. Call export_sounds again with exactly those arguments until it's gone.
    """
    return export.export(
        sounds,
        output_folder,
        subfolder,
        sample_rate,
        bit_depth,
        channels,
        name_pattern,
        operations,
        match_loudness,
        write_list,
        append_to_list,
    )
