# Working on telescope-mcp

For using the tools, read [docs/agent-guide.md](docs/agent-guide.md). This file is about changing
the code.

## Commands

```
uv sync
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Layout

| File | Job |
| --- | --- |
| `src/telescope_mcp/app.py` | The MCP server object, agent instructions and shared tool types |
| `src/telescope_mcp/server.py` | The core MCP tools and their descriptions. Thin wrappers only. |
| `src/telescope_mcp/library.py` | The SQLite index, search, and which files may be opened |
| `src/telescope_mcp/metadata.py` | Reads UCS metadata from WAV headers and copies it to edits |
| `src/telescope_mcp/audio.py` | Edits, variations, analysis and saving |
| `src/telescope_mcp/dsp.py` | Signal processing on NumPy arrays. No file access. |
| `src/telescope_mcp/config.py` | Finds Telescope's own files and the export folder |
| `src/telescope_mcp/cli.py` | Terminal commands |

## Rules

- Never write to an original sound or to any of Telescope's own files.
- Never replace an existing file when saving.
- Tools may open only indexed sounds and files the server made. Keep `library.resolve` as the one
  way in.
- Never commit audio from a sound library. Tests generate their own.
- Keep the project MIT. Don't add a GPL or AGPL dependency, such as pedalboard or Rubber Band.
- Raise `TelescopeError` for anything a user can fix, with a message that says how.
- Nothing may print to standard output while the server runs, because MCP uses it.
- When a tool changes, update `docs/agent-guide.md` and `docs/user-guide.md` too.
