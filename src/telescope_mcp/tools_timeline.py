"""The MCP tools that spot sounds to a film's timeline."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from . import cuesheet, spotting
from .app import CREATE, OutputFolder, tool


@tool(CREATE)
def edit_cue_sheet(
    sheet: Annotated[
        str | None, Field(description="The sheet's name. Leave out to list the sheets.")
    ] = None,
    settings: cuesheet.Settings | None = None,
    set_cues: Annotated[
        list[cuesheet.CueChange] | None,
        Field(max_length=cuesheet.MAX_CUES, description="Cues to add or change, by number."),
    ] = None,
    remove_cues: list[str | int] | None = None,
    shift: cuesheet.Shift | None = None,
) -> dict[str, Any]:
    """Keep a cue sheet: the moments of a film or video, and the sound chosen for each.

    Call it with only a sheet name to read the sheet, or with nothing to list the sheets. A new
    sheet needs settings.frame_rate. Timecode labels from an editor and times from a media player
    differ, so set time_format to match where the user's times came from. Check timeline_start
    with the user too. The result lists every cue and what's still missing.
    """
    return cuesheet.edit(sheet, settings, set_cues, remove_cues, shift)


@tool(CREATE)
def export_timeline(
    sheet: str,
    output_folder: OutputFolder = None,
    sample_rate: spotting.SampleRate = 48000,
    bit_depth: Annotated[spotting.BitDepth, Field(description='"32f" is 32-bit float.')] = 24,
    check_only: Annotated[
        bool, Field(description="Return the plan and its problems without writing any files.")
    ] = False,
) -> dict[str, Any]:
    """Turn a cue sheet into files for a video editor, in a new folder such as "Night scene v02".

    The folder gets one full-length stem per track type, all starting at the timeline's first
    frame, one file per cue, any alternates and a CSV cue list. Run check_only first and tell the
    user about problems and warnings. Long exports return continue_with. Call again with exactly
    those arguments until it's gone.
    """
    return spotting.export_timeline(sheet, output_folder, sample_rate, bit_depth, check_only)
