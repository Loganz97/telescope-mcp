"""Run the MCP server, or use its tools from a terminal."""

from __future__ import annotations

import argparse
import json
import sys

from . import TelescopeError, __version__


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="telescope-mcp",
        description="Search and edit a Telescope sound library. With no command, runs the server.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("serve", help="run the MCP server over stdio (the default)")
    index = commands.add_parser("index", help="add a folder, or rescan the indexed folders")
    index.add_argument("folder", nargs="?")
    find = commands.add_parser("search", help="search the index")
    find.add_argument("query", nargs="+")
    find.add_argument("--limit", type=int, default=20)
    commands.add_parser("status", help="show what's indexed")
    chart = commands.add_parser("map", help="show the library as a map in the browser")
    chart.add_argument("--look", choices=["atlas", "desk", "pads"], default="atlas")
    chart.add_argument("--no-open", action="store_true", help="only write the page")
    tools = commands.add_parser("tools", help="list every tool, or show one tool's options")
    tools.add_argument("name", nargs="?")
    call = commands.add_parser("call", help="run any tool, with its options as JSON")
    call.add_argument("name")
    call.add_argument("options", nargs="?", default="{}", help="a JSON object, or - for stdin")
    args = parser.parse_args()

    if args.command in (None, "serve"):
        from .server import mcp

        mcp.run()
        return

    if args.command in ("tools", "call"):
        _use_tools(args)
        return

    from . import library

    try:
        if args.command == "index":
            result = library.index_library(args.folder)
        elif args.command == "search":
            result = library.search(" ".join(args.query), limit=args.limit)
        elif args.command == "map":
            from . import soundmap

            result = soundmap.show(args.look, open_page=not args.no_open)
        else:
            result = library.status()
    except TelescopeError as error:
        sys.exit(str(error))
    _show(result)


def _show(result: object) -> None:
    # Escaped output keeps older Windows consoles from failing on accented characters.
    print(json.dumps(result, indent=2, ensure_ascii=not sys.stdout.encoding.startswith("utf")))


def _use_tools(args: argparse.Namespace) -> None:
    """Go through the MCP server itself, so a terminal gets the same checks as an MCP app."""
    import anyio
    from mcp import Client

    from .server import mcp

    options = {}
    if args.command == "call":
        try:
            raw = sys.stdin.read() if args.options == "-" else args.options
            options = json.loads(raw.lstrip("\ufeff"))
        except json.JSONDecodeError as error:
            sys.exit(f"The options aren't valid JSON: {error}")
        if not isinstance(options, dict):
            sys.exit('The options must be a JSON object, such as {"query": "rain"}.')

    async def ask():
        async with Client(mcp) as client:
            if args.command == "call":
                return await client.call_tool(args.name, options)
            return (await client.list_tools()).tools

    answer = anyio.run(ask)
    if args.command == "call":
        text = "\n".join(part.text for part in answer.content if part.type == "text")
        if answer.is_error:
            sys.exit(text)
        try:
            _show(json.loads(text))
        except json.JSONDecodeError:
            print(text)
    elif args.name:
        for tool in answer:
            if tool.name == args.name:
                _show({"description": tool.description, "options": tool.input_schema})
                return
        sys.exit(f"There's no tool named {args.name}.")
    else:
        for tool in answer:
            print(f"{tool.name}: {tool.description.splitlines()[0]}")


if __name__ == "__main__":
    main()
