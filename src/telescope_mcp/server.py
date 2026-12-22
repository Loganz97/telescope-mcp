"""The core MCP tools. Each one is a thin wrapper, so the logic can be tested without a client."""

from __future__ import annotations

import subprocess
import sys
from typing import Annotated, Any, Literal

from pydantic import Field

from . import (
    TelescopeError,
    audio,
    background,
    config,
    library,
    tools_compose,
    tools_delivery,
    tools_discovery,
    tools_listen,
    tools_map,
    tools_native,
    tools_timeline,
)
from .app import CREATE, READ, OutputFolder, OutputName, Sound, mcp, tool

# The tools_ modules register their tools when they're imported.
__all__ = [
    "mcp",
    "tools_compose",
    "tools_delivery",
    "tools_discovery",
    "tools_listen",
    "tools_map",
    "tools_native",
    "tools_timeline",
]


@tool(READ)
def library_overview() -> dict[str, Any]:
    """Show what's indexed: libraries, their folders, UCS categories and Telescope collections.

    Also lists downloaded libraries that are still zipped, since those can't be searched. When
    search by sound is set up, search_by_sound shows how many sounds are measured and waiting.
    """
    return library.status()


@tool(CREATE)
def index_library(
    add_folder: Annotated[
        str | None, Field(description="Full path of a folder of sounds to add.")
    ] = None,
    remove_folder: Annotated[
        str | None, Field(description="An indexed folder to forget. Its files stay on disk.")
    ] = None,
) -> dict[str, Any]:
    """Build or refresh the search index.

    With no arguments it rescans every indexed folder. The first time, it picks up the folders set
    in Telescope. Call it after the user adds sounds, unzips a library or reconnects a drive.

    If the result has optional_next_step, offer it to the user once, with the license reminder.
    """
    return background.after_indexing(library.index_library(add_folder, remove_folder))


@tool(READ)
def search_sounds(
    query: Annotated[
        str, Field(description="Words describing the sound. Leave empty to browse by filter.")
    ] = "",
    field: Annotated[library.Field, Field(description="Which metadata to search.")] = "any",
    match: Annotated[
        library.Match,
        Field(
            description="words finds every word in any order and tolerates typos and word endings. "
            "The others compare the query as one exact piece of text."
        ),
    ] = "words",
    exclude: Annotated[str, Field(description="Skip sounds that have any of these words.")] = "",
    library_name: Annotated[str | None, Field(description='Such as "Foundation".')] = None,
    folder: Annotated[
        str | None, Field(description='Part of a folder path, such as "Stride/High Heels".')
    ] = None,
    category: Annotated[
        str | None, Field(description='UCS category, CatID or vendor category, such as "RISER".')
    ] = None,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    group_takes: Annotated[
        bool, Field(description="Show numbered takes of the same sound as one result.")
    ] = True,
    limit: Annotated[int, Field(ge=1, le=100)] = 20,
    offset: Annotated[int, Field(ge=0)] = 0,
    more_like: Annotated[
        list[int] | None,
        Field(description="Ids of results the user liked. Pass every one so far, on each call."),
    ] = None,
    less_like: Annotated[
        list[int] | None,
        Field(description="Ids of results the user didn't like. Pass every one so far too."),
    ] = None,
) -> dict[str, Any]:
    """Find sounds by description, category, folder or length. Best matches come first.

    When search by sound is set up, a words search ranks by how well each one sounds
    like the query, with a bonus for tags. matched_by says whether a result fits by its tags, by its
    sound or both. sound_match and match_strength say how closely it sounds like the query. Treat
    weak matches by sound alone as guesses. For a sound over 10 seconds, listen_from is where in the
    file the best match starts, in seconds. A search of one field, or with another match, reads
    only the text.

    When the user says which results they like or don't, search again with more_like and less_like.
    Those sounds are left out, and with search by sound the rest are ranked closer to the liked ones
    and further from the others. Nothing is remembered between calls, so pass all marks so far.
    """
    return library.search(
        query,
        field=field,
        match=match,
        exclude=exclude,
        library=library_name,
        folder=folder,
        category=category,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        group_takes=group_takes,
        limit=limit,
        offset=offset,
        more_like=more_like,
        less_like=less_like,
    )


@tool(READ)
def get_sound(sound_id: int) -> dict[str, Any]:
    """Get one sound's full metadata, audio format and file path."""
    return library.get_sound(sound_id)


@tool(READ)
def analyze_sound(
    sound: Sound,
    start: Annotated[float, Field(ge=0)] = 0,
    end: Annotated[float | None, Field(ge=0)] = None,
) -> dict[str, Any]:
    """Measure a sound: loudness, brightness, frequency balance, stereo width and level over time.

    loudness_lufs is the integrated loudness (ITU-R BS.1770-4), or null for silence.

    Events lists the separate hits or passages with start and end times in seconds. Use those
    times to trim one hit out of a longer recording.
    """
    return audio.analyze(sound, start, end)


@tool(CREATE)
def edit_sound(
    sound: Sound,
    operations: Annotated[
        list[audio.Operation],
        Field(
            description="Edits to apply in order. Times are in seconds and refer to the sound as "
            "it stands at that step, so after a trim the new start is 0."
        ),
    ],
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Save an edited copy: trim, fade in or out, reverse, normalize, speed or distance.

    The original is never changed. The copy is a 24-bit WAV that keeps the original's metadata.
    Check the result with listen_to_sound if you take audio input.
    """
    return audio.edit(sound, operations, output_name, output_folder)


@tool(CREATE)
def make_variations(
    sound: Sound,
    count: Annotated[int, Field(ge=1, le=20)] = 4,
    strength: Annotated[
        Literal["subtle", "medium", "strong"],
        Field(description="How far the variations may drift. The options below override parts."),
    ] = "subtle",
    pitch_semitones: Annotated[
        float | None, Field(ge=0, le=12, description="Largest pitch change, up or down.")
    ] = None,
    volume_db: Annotated[float | None, Field(ge=0, le=24)] = None,
    pan: Annotated[float | None, Field(ge=0, le=1)] = None,
    eq_db: Annotated[float | None, Field(ge=0, le=12)] = None,
    stretch_percent: Annotated[
        float | None, Field(ge=0, le=50, description="Largest change in length.")
    ] = None,
    link_pitch_and_volume: bool = False,
    preserve_length: bool = False,
    preserve_formants: Annotated[
        bool, Field(description="Keep a voice's character when its pitch changes.")
    ] = False,
    start: Annotated[float, Field(ge=0)] = 0,
    end: Annotated[float | None, Field(ge=0)] = None,
    seed: Annotated[
        int | None, Field(ge=0, description="Repeat a seed to get the same variations again.")
    ] = None,
    output_name: OutputName = None,
    output_folder: OutputFolder = None,
) -> dict[str, Any]:
    """Make several slightly different copies of one sound, up to 60 seconds long.

    Good for footsteps, clicks and impacts that would sound robotic if the same file repeated.
    """
    return audio.make_variations(
        sound,
        count,
        strength,
        pitch_semitones=pitch_semitones,
        volume_db=volume_db,
        pan=pan,
        eq_db=eq_db,
        stretch_percent=stretch_percent,
        link_pitch_and_volume=link_pitch_and_volume,
        preserve_length=preserve_length,
        preserve_formants=preserve_formants,
        start=start,
        end=end,
        seed=seed,
        output_name=output_name,
        output_folder=output_folder,
    )


@tool(CREATE)
def play_sound(
    sound: Sound,
    action: Annotated[
        Literal["play", "show_in_folder"],
        Field(description="Play in the default audio app, or show the file so it can be dragged."),
    ] = "play",
) -> str:
    """Open a sound on the user's computer so they can hear it or drag it into their editor."""
    path = library.resolve(sound)
    if path.suffix.lower() not in config.AUDIO_EXTENSIONS:
        raise TelescopeError("Only audio files can be opened.")
    show = action == "show_in_folder"
    quiet: dict[str, Any] = {
        "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL,
    }  # fmt: skip
    try:
        if sys.platform == "win32":
            if show:
                subprocess.Popen(f'explorer /select,"{path}"', **quiet)
            else:
                import os

                os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", *(["-R"] if show else []), str(path)], **quiet)
        else:
            subprocess.Popen(["xdg-open", str(path.parent if show else path)], **quiet)
    except OSError as error:
        raise TelescopeError(f"Couldn't open {path}: {error.strerror or error}") from error
    return f"{'Showing' if show else 'Playing'} {path}"
