"""Tools for finding sounds like another one and for keeping picks."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.types import ToolAnnotations
from pydantic import Field

from . import shortlists, similar
from .app import READ, Sound, tool

CHANGE_LIST = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)


@tool(READ)
def find_similar_sounds(
    sound: Sound,
    steer: Annotated[
        list[similar.Steer] | None,
        Field(
            description="Ask for a clear difference from the reference: darker or brighter, "
            "shorter or longer, punchier (sharper peaks) or softer."
        ),
    ] = None,
    match_on: Annotated[
        similar.MatchOn,
        Field(
            description="sound_and_tags favors the same category and keywords. sound_only "
            "ignores the library's own tags, which can turn up matches from unrelated categories."
        ),
    ] = "sound_and_tags",
    library_name: Annotated[str | None, Field(description='Such as "Foundation".')] = None,
    folder: Annotated[str | None, Field(description="Part of a folder path.")] = None,
    category: Annotated[
        str | None, Field(description="UCS category, CatID or vendor category.")
    ] = None,
    min_seconds: Annotated[float | None, Field(ge=0)] = None,
    max_seconds: Annotated[float | None, Field(ge=0)] = None,
    include_takes: Annotated[
        bool, Field(description="Also consider the reference's own numbered takes.")
    ] = False,
    limit: Annotated[int, Field(ge=1, le=30)] = 8,
) -> dict[str, Any]:
    """Find sounds like a given one, such as "more like this, but darker".

    Compares measured tone, envelope, length, width and event count, and by default tags. Notes saved
    with save_listening_notes count too, when both sounds have them. It can't hear, so listen to
    the closest few if you take audio, or let the user's ears decide. Each result says why it
    matched.

    The first calls on a library measure the audio for about 30 seconds each. While
    not_measured_yet is above 0, call again with the same options for better matches.
    """
    return similar.find_similar(
        sound,
        steer=steer,
        match_on=match_on,
        library_name=library_name,
        folder=folder,
        category=category,
        min_seconds=min_seconds,
        max_seconds=max_seconds,
        include_takes=include_takes,
        limit=limit,
    )


@tool(READ)
def show_shortlist(
    project: Annotated[
        str | None, Field(description="A project name. Leave out to list every project.")
    ] = None,
) -> dict[str, Any]:
    """Show the picks saved for a project, or list the projects.

    Call this when the user returns to earlier work. These shortlists belong to this server and
    are separate from Telescope's own collections, which library_overview lists. A pick whose file
    moved is relinked when exactly one indexed file has its name and size.
    """
    return shortlists.show(project)


@tool(CHANGE_LIST)
def edit_shortlist(
    project: Annotated[str, Field(description="The project name. Adding creates it.")],
    add: Annotated[
        list[shortlists.Pick] | None,
        Field(description="Sounds to save. Adding one again replaces its note."),
    ] = None,
    remove: Annotated[
        list[int | str] | None,
        Field(description="Pick numbers from show_shortlist, or saved file paths."),
    ] = None,
    delete_project: Annotated[
        bool, Field(description="Delete the whole list. Use only when the user asks.")
    ] = False,
) -> dict[str, Any]:
    """Save sounds the user likes under a project name, or take them off again.

    These shortlists last between chats. They're separate from Telescope's own collections and
    don't show up in Telescope. Removing a pick or project never touches a sound file.
    """
    return shortlists.change(project, add, remove, delete_project)
