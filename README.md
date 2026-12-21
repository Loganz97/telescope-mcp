# telescope-mcp

An MCP server that lets an AI agent search and edit the sounds you manage with
[Telescope](https://ocularsounds.com/), the sample manager from Ocular Sounds. Ask for "a deep
boom with a long tail" or "eight footsteps in heels that don't sound copied," and the agent finds
the files, plays you the candidates and saves edited copies.

Everything runs on your computer. The server makes no network requests, and your original files
are never changed. Search results and measurements do go to whichever AI app you connect it to.

## Set up

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git.

**Claude Code**

```
claude mcp add telescope --scope user -- uvx --from git+https://github.com/Loganz97/telescope-mcp telescope-mcp
```

**Claude Desktop and other MCP apps**

```json
{
  "mcpServers": {
    "telescope": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/Loganz97/telescope-mcp", "telescope-mcp"]
    }
  }
}
```

Then ask the agent to index your library. It picks up the folders you've set in Telescope. If you
haven't added any there, tell it where your sounds are.

## Tools

| Tool | What it does |
| --- | --- |
| `index_library` | Adds a folder, or rescans for new, changed and missing files |
| `library_overview` | Lists libraries, folders, UCS categories, Telescope collections and libraries still zipped |
| `search_sounds` | Searches titles, keywords, descriptions, categories and folders, with filters for length |
| `get_sound` | Shows one sound's metadata, format and path |
| `analyze_sound` | Measures loudness, brightness, frequency balance and stereo width, and finds separate hits |
| `edit_sound` | Applies trim, fade in, fade out, reverse, normalize, speed and distance, in any order |
| `make_variations` | Makes up to 20 slightly different copies of a sound |
| `play_sound` | Plays a sound, or shows the file so you can drag it into your editor |

Edited sounds are 24-bit WAV files at the original sample rate. They keep the original's UCS
metadata, so they stay searchable. They're saved to the "Save As" folder chosen in Telescope's
settings, or to `Music/Telescope MCP Exports` if there isn't one. The agent can also save straight
to a project folder.

## How it relates to Telescope

Telescope 1.2.0 has no command line or API, so another program can't press its buttons. This
server reads Telescope's folder list and collections, never writes to them, and does its own
searching and editing.

- **Close to Telescope:** Normalize uses the same -0.5 dB target. Trim, fades and reverse do the
  same jobs as in the app.
- **Will sound different:** Distance and Variation follow the same ideas and controls, but the
  processing is our own.
- **Not included:** Variation's Melodic mode and Humanize option, and the metadata editor.

Edits made here don't appear in Telescope by themselves. Add the export folder to Telescope as a
library to see them.

## Terminal commands

```
telescope-mcp index "D:\Sounds"     add a folder
telescope-mcp index                 rescan
telescope-mcp search deep boom      search
telescope-mcp status                show what's indexed
```

## Settings

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `TELESCOPE_MCP_EXPORT_DIR` | Where edited sounds go | See above |
| `TELESCOPE_MCP_HOME` | Where the index is kept | `~/.telescope-mcp` |

## Limits

- Edits handle up to 15 minutes of audio at a time, and variations up to 60 seconds.
- Metadata is read from WAV files. Other formats (AIFF, FLAC, MP3 and OGG) are indexed by file
  name and folder.

## Development

```
uv sync
uv run pytest
uv run ruff check .
```

The tests generate their own audio. Please don't add sounds from a commercial library to this
repository.

## License

[GPL-3.0](LICENSE). The audio processing uses [pedalboard](https://github.com/spotify/pedalboard),
which is GPL-3.0 and builds on JUCE and Rubber Band. This repository contains no Telescope code and
no Ocular Sounds audio. Your sounds remain under the license you bought them with, and Telescope
and Ocular Sounds are names of their owner.
