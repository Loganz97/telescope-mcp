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
    setup = commands.add_parser(
        "setup-sound", help="download the optional model for search by sound (207 MB)"
    )
    setup.add_argument(
        "--remove", action="store_true", help="delete the model and everything indexed with it"
    )
    by_sound = commands.add_parser(
        "index-by-sound", help="index sounds by how they sound. Ctrl+C stops it, and it resumes"
    )
    by_sound.add_argument("--library", help="only libraries with this in their name")
    by_sound.add_argument("--folder", help="only folders with this in their path")
    by_sound.add_argument("--category", help="only this category")
    by_sound.add_argument("--threads", type=int, default=1, help="processor threads (default 1)")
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
        elif args.command == "setup-sound":
            _setup_sound(args.remove)
            return
        elif args.command == "index-by-sound":
            result = _index_by_sound(args)
        else:
            result = library.status()
    except TelescopeError as error:
        sys.exit(str(error))
    _show(result)


def _show(result: object) -> None:
    # Escaped output keeps older Windows consoles from failing on accented characters.
    print(json.dumps(result, indent=2, ensure_ascii=not sys.stdout.encoding.startswith("utf")))


def _progress(text: str) -> None:
    if sys.stderr.isatty():
        print(f"\r{text[:78]:<78}", end="", file=sys.stderr, flush=True)


def _setup_sound(remove: bool) -> None:
    from . import sound_model

    if remove:
        sound_model.remove()
        print("The model and everything indexed by sound were deleted. Your sounds are untouched.")
        return
    print(sound_model.about())
    if not sound_model.packages_installed():
        sys.exit(
            f"Two packages are missing. Run this first, then try again:\n  {sound_model.INSTALL}"
        )
    try:
        fetched = sound_model.download(
            lambda name, have, size: _progress(f"{name}: {have / 1e6:.0f} of {size / 1e6:.0f} MB")
        )
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the command again and it will continue from there.")
    print("\nThe model is ready." if fetched else "The model was already downloaded and is intact.")
    print("Next, index your sounds with: telescope-mcp index-by-sound")


def _index_by_sound(args: argparse.Namespace) -> dict:
    import time

    from . import vectors

    vectors.THREADS = max(1, args.threads)
    started, first = time.monotonic(), None

    def show(done: int, total: int, name: str) -> None:
        nonlocal first
        first = done - 1 if first is None else first
        left = (time.monotonic() - started) / (done - first) * (total - done) / 60
        name = name.encode("ascii", "replace").decode()
        _progress(f"{done} of {total}, about {left:.0f} min left: {name}")

    try:
        result = vectors.index(
            args.library, args.folder, args.category, seconds=None, progress=show
        )
    except KeyboardInterrupt:
        sys.exit("\nStopped. What's done is kept. Run the command again to continue.")
    if sys.stderr.isatty():
        print(file=sys.stderr)
    return result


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
