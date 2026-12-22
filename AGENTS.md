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
| `src/telescope_mcp/tools_*.py` | The other MCP tools, by area: discovery, compose, delivery and timeline |
| `src/telescope_mcp/tools_listen.py` | Sends audio to the model. Not registered when `TELESCOPE_MCP_LISTEN` is off. |
| `src/telescope_mcp/similar.py` | Measures sounds and ranks the ones most like a reference |
| `src/telescope_mcp/vectors.py` | Optional search by sound: runs the model and keeps its vectors |
| `src/telescope_mcp/sound_model.py` | Downloads, checks and removes that model |
| `src/telescope_mcp/background.py` | Runs that model on new sounds in a separate, low-priority process |
| `src/telescope_mcp/soundmap.py`, `soundmap.html` | Lays the library out as a map, and the page that shows it |
| `src/telescope_mcp/shortlists.py` | Saved picks by project |
| `src/telescope_mcp/compose.py`, `looping.py` | Layers, sequences, fitting to a length and loop joins |
| `src/telescope_mcp/export.py`, `loudness.py` | Batch export, and BS.1770-4 loudness |
| `src/telescope_mcp/cuesheet.py`, `timecode.py` | Cue sheets, frame rates and timecode labels |
| `src/telescope_mcp/spotting.py` | Writes a cue sheet out as stems, cue files and a CSV list |
| `src/telescope_mcp/config.py` | Finds Telescope's own files and the export folder |
| `src/telescope_mcp/cli.py` | Terminal commands |

## Rules

- Never write to an original sound or to any of Telescope's own files.
- Never replace an existing file when saving.
- Tools may open only indexed sounds and files the server made. Keep `library.resolve` as the one
  way in.
- Never commit audio from a sound library. Tests generate their own.
- Keep the project MIT. Don't add a GPL or AGPL dependency, such as pedalboard or Rubber Band.
- Keep a tool call under about 45 seconds where you can, since some clients stop at 60. Long jobs
  save their progress and say what's left.
- Only the `setup-sound` command may use the network, and only when the user runs it. The server
  works the same without the `sound` extra or the model.
- `index.db` can be deleted and rebuilt, so anything the user would miss goes in its own file.
- Raise `TelescopeError` for anything a user can fix, with a message that says how.
- Nothing may print to standard output while the server runs, because MCP uses it.
- When a tool changes, update `docs/agent-guide.md` and `docs/user-guide.md` too.
