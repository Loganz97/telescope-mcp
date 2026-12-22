"""Tools for finding sounds like another one and for keeping picks."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from mcp.types import ToolAnnotations
from pydantic import Field

from . import background, shortlists, similar, sound_model
from .app import READ, Sound, tool

INDEX = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)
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
    more_like: Annotated[
        list[int] | None,
        Field(description="Ids of results the user liked. Pass every one so far, on each call."),
    ] = None,
    less_like: Annotated[
        list[int] | None,
        Field(description="Ids of results the user didn't like. Pass every one so far too."),
    ] = None,
) -> dict[str, Any]:
    """Find sounds like a given one, such as "more like this, but darker".

    Compares measured tone, envelope, length, width and event count, and by default tags. Notes saved
    with save_listening_notes count too, when both sounds have them. It can't hear, so listen to
    the closest few if you take audio, or let the user's ears decide. Each result says why it
    matched.

    The first calls on a library measure the audio for about 30 seconds each. While
    not_measured_yet is above 0, call again with the same options for better matches.

    When search by sound is set up, sounds are compared by how they sound instead, which finds closer
    matches. The measurements still handle steer. For a sound over 10 seconds, listen_from is where
    in the file its closest part starts, in seconds.

    When the user says which results they like or don't, call again with more_like and less_like.
    Those sounds are left out, and with search by sound the rest are ranked closer to the liked ones
    and further from the others. Nothing is remembered between calls, so pass all marks so far.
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
        more_like=more_like,
        less_like=less_like,
    )


@tool(INDEX)
def index_by_sound(
    action: Annotated[
        Literal["start", "pause"],
        Field(description="start also turns automatic measuring back on. pause lasts until then."),
    ],
    only: Annotated[
        list[str] | None,
        Field(
            description="Measure only sounds with one of these in their library name or path. It's "
            "remembered. An empty list means every sound."
        ),
    ] = None,
) -> dict[str, Any]:
    """Start or pause measuring how sounds sound, which search and similarity then use.

    Once the user has set this up, new sounds are measured in the background without asking, so
    this is only for pausing, starting again or choosing which sounds to include. library_overview
    shows the progress. A finished AI model does the work on the user's computer. Nothing is sent
    out or trained. Some sound licenses don't allow using the sounds with AI, so ask the user before
    you include more of them. If the model isn't set up, the error has the command for the user.
    """
    sound_model.require()
    background.change(automatic=action == "start", only=only)
    started = background.start()
    result = background.status() or {}
    if started:
        result["state"] = "measuring in the background"
    return result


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
