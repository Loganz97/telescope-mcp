"""The MCP server object, and what every tool module shares."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import TelescopeError, __version__, config

NO_HEARING = """\
You can't hear audio. Judge a sound by its keywords, folder and length plus the numbers from
analyze_sound, and let the user's ears decide between close candidates."""

HEARING = """\
Judge a sound by its keywords, folder and length plus the numbers from analyze_sound. If you take
audio input, also hear it with listen_to_sound: your last two or three candidates before you
recommend one, and every sound you make before you hand it over. Compare what you hear with what
the user asked for. If something is off, such as a click, a hit that lands late, a buried layer or
a tail that's cut, change the settings and make it again, up to three times. Then tell the user
what you checked and anything that's still not right. After you hear a library sound, save what you
heard with save_listening_notes, which makes later searches better. If you don't take audio input, don't call
listen_to_sound, and say you haven't heard the result."""

INSTRUCTIONS = """\
Finds and edits sounds in the user's Telescope / Ocular Sounds library on this computer.

Usual order: search_sounds, then analyze_sound on the best few, then play_sound so the user can
choose, then edit_sound or make_variations. If nothing is indexed yet, call index_library first.

@HEARING@

Search with the words a sound designer would tag, such as "whoosh fast airy". If a search is thin,
try synonyms or browse with library_overview. Sounds are named and tagged in English.

For "more like this one," use find_similar_sounds. To build something new, use layer_sounds,
build_sequence or fit_to_length. To send many sounds to a project, or convert, edit or level them
together, use export_sounds. Save the user's picks between chats with edit_shortlist.

To place sounds at times in a film or video, use edit_cue_sheet and then export_timeline. Ask for
the frame rate and the timeline's start before you do.

When use_telescope_tools is listed, use it for Distance, Variation, Normalize, Fade In and Fade
Out, since it runs the Telescope app's own versions of them. If it fails, use edit_sound or
make_variations and tell the user the result came from this server's own version of the effect.

Original files are never changed. Every edit is saved as a new WAV file whose path is returned.
"""

mcp = MCPServer(
    "telescope",
    version=__version__,
    instructions=INSTRUCTIONS.replace("@HEARING@", HEARING if config.listening() else NO_HEARING),
)

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
CREATE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False
)
Sound = Annotated[
    int | str,
    Field(description="A sound id from search_sounds, or the path of a file this server made."),
]
OutputName = Annotated[
    str | None, Field(description="File name for the result, without .wav. Optional.")
]
OutputFolder = Annotated[
    str | None,
    Field(description="Full path of an existing folder, such as the user's project folder."),
]


def _reject_unknown_options(name: str) -> None:
    """Make a misspelled option an error. The framework would drop it without a word."""
    registered = mcp._tool_manager.get_tool(name)
    options = registered.fn_metadata.arg_model
    options.model_config["extra"] = "forbid"
    options.model_rebuild(force=True)
    registered.parameters = options.model_json_schema(by_alias=True)


def tool(annotations: ToolAnnotations) -> Callable:
    def register(function: Callable) -> Callable:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return function(*args, **kwargs)
            except TelescopeError as error:
                raise ToolError(str(error)) from error

        mcp.tool(annotations=annotations)(wrapper)
        _reject_unknown_options(function.__name__)
        return function

    return register
