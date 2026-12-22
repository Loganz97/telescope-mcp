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
    setup.add_argument(
        "--only",
        action="append",
        metavar="NAME",
        help="measure only sounds with this in their library name or path. Repeat it for more",
    )
    by_sound = commands.add_parser(
        "index-by-sound", help="measure how sounds sound now. Ctrl+C stops it, and it resumes"
    )
    switch = by_sound.add_mutually_exclusive_group()
    switch.add_argument("--pause", action="store_true", help="stop the automatic measuring")
    switch.add_argument("--resume", action="store_true", help="turn it on again")
    by_sound.add_argument("--library", help="only libraries with this in their name")
    by_sound.add_argument("--folder", help="only folders with this in their path")
    by_sound.add_argument("--category", help="only this category")
    by_sound.add_argument("--threads", type=int, default=1, help="processor threads (default 1)")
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
        import threading

        from . import background
        from .server import mcp

        threading.Thread(target=background.start_with_server, daemon=True).start()
        mcp.run()
        return

    if args.command in ("tools", "call"):
        _use_tools(args)
        return

    from . import background, library

    try:
        if args.command == "index":
            result = background.after_indexing(library.index_library(args.folder))
        elif args.command == "search":
            result = library.search(" ".join(args.query), limit=args.limit)
        elif args.command == "setup-sound":
            _setup_sound(args.remove, args.only)
            return
        elif args.command == "index-by-sound":
            result = _index_by_sound(args)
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


def _progress(text: str) -> None:
    if sys.stderr.isatty():
        print(f"\r{text[:78]:<78}", end="", file=sys.stderr, flush=True)


def _setup_sound(remove: bool, only: list[str] | None) -> None:
    from . import background, sound_model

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
    chosen = background.change(only=only)
    if chosen.only:
        print("Only sounds with this in their library name or path are measured:", *chosen.only)
    if background.start():
        print(
            "Your sounds are now being measured in the background, slowly enough to keep working."
        )
        print("To see the progress: telescope-mcp status")
        print("To pause it: telescope-mcp index-by-sound --pause")
    elif not chosen.automatic:
        print("Measuring is paused. To start it: telescope-mcp index-by-sound --resume")
    else:
        print("There's nothing to measure yet. New sounds are measured when you index them.")


def _index_by_sound(args: argparse.Namespace) -> dict:
    from . import background, sound_model, vectors

    sound_model.require()
    if args.pause or args.resume:
        background.change(automatic=args.resume)
        started = background.start()
        result = background.status() or {}
        return {**result, "state": "measuring in the background"} if started else result
    vectors.THREADS = max(1, args.threads)

    def show(done: int, left: list) -> None:
        about = vectors.minutes(left) / vectors.THREADS
        _progress(f"{done} done, {len(left)} left, about {about:.0f} min")

    with background.alone() as mine:
        if not mine:
            raise TelescopeError(background.BUSY)
        # Someone who names no library here still leaves out what they left out before.
        named = args.library or args.folder or args.category
        try:
            result = vectors.index(
                args.library,
                args.folder,
                args.category,
                () if named else background.settings().only,
                show,
            )
        except KeyboardInterrupt:
            sys.exit("\nStopped. What's done is kept. Run the command again to continue.")
    if sys.stderr.isatty():
        print(file=sys.stderr)
    return {**result, "search_by_sound": background.status()}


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
