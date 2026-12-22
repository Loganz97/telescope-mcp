"""The tool that shows the library as a map."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.types import ToolAnnotations
from pydantic import Field

from . import soundmap
from .app import tool

SHOW = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


@tool(SHOW)
def show_sound_map(
    look: Annotated[
        soundmap.Look,
        Field(
            description="atlas fills the window with named areas, desk puts a list of groups "
            "beside the map, and pads shows every sound as a pad in a block."
        ),
    ] = "atlas",
    open_page: Annotated[
        bool, Field(description="Open the map in the user's default browser.")
    ] = True,
) -> dict[str, Any]:
    """Show the library as a map in the browser, where sounds that sound alike sit together.

    Use it when the user wants to wander, see what the library holds, or pick by ear. They can
    click to hear a sound, search, and copy a list of the ids they picked to paste to you.
    Returns the page's path and its groups. Each group is named after words the library uses, and
    sounds_with_the_word says how many of its sounds have the first one. A group with an empty
    name has no word in common. The page is replaced each time and lists file paths, so it's meant
    for this computer only.
    """
    return soundmap.show(look, open_page)
