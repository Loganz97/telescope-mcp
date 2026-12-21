"""Run the MCP server, or index and search from a terminal."""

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
    args = parser.parse_args()

    if args.command in (None, "serve"):
        from .server import mcp

        mcp.run()
        return

    from . import library

    try:
        if args.command == "index":
            result = library.index_library(args.folder)
        elif args.command == "search":
            result = library.search(" ".join(args.query), limit=args.limit)
        else:
            result = library.status()
    except TelescopeError as error:
        sys.exit(str(error))
    # Escaped output keeps older Windows consoles from failing on accented characters.
    print(json.dumps(result, indent=2, ensure_ascii=not sys.stdout.encoding.startswith("utf")))


if __name__ == "__main__":
    main()
