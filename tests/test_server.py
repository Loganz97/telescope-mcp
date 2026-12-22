import json
import sys

import anyio
from mcp import Client

from telescope_mcp.server import mcp


def call(*requests):
    async def go():
        async with Client(mcp) as client:
            tools = (await client.list_tools()).tools
            return tools, [await client.call_tool(name, args) for name, args in requests]

    return anyio.run(go)


def data(result):
    assert not result.is_error, result.content
    return json.loads(result.content[0].text)


def test_find_then_edit_over_mcp(sounds):
    tools, (found, missing) = call(
        ("search_sounds", {"query": "deep boom"}), ("get_sound", {"sound_id": 999})
    )
    assert {tool.name for tool in tools} == {
        "library_overview", "index_library", "search_sounds", "get_sound", "analyze_sound",
        "edit_sound", "make_variations", "play_sound", "export_sounds",
        "find_similar_sounds", "show_shortlist", "edit_shortlist",
        "layer_sounds", "build_sequence", "fit_to_length",
        "edit_cue_sheet", "export_timeline", "listen_to_sound", "save_listening_notes",
        "sounds_without_notes", "index_by_sound", "show_sound_map",
    } | ({"use_telescope_tools"} if sys.platform == "win32" else set())  # fmt: skip
    assert all(tool.description for tool in tools)
    assert missing.is_error and "no sound with id 999" in missing.content[0].text
    sound = data(found)["results"][0]["id"]
    steps = [{"type": "reverse"}, {"type": "fade_in", "seconds": 0.1}]
    _, (edited, bad) = call(
        ("edit_sound", {"sound": sound, "operations": steps}),
        ("edit_sound", {"sound": sound, "operations": [{"type": "explode"}]}),
    )
    assert data(edited)["path"].endswith("_edited.wav")
    assert bad.is_error


def test_misspelled_options_are_refused(sounds):
    tools, (result,) = call(("search_sounds", {"query": "boom", "max_second": 3}))
    assert result.is_error and "max_second" in result.content[0].text
    assert all(tool.input_schema["additionalProperties"] is False for tool in tools)
