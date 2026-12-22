# Command line

Every tool also works from a terminal, for scripts and for agents that can run commands but don't
have MCP set up. Install it as shown in the [quick start](../README.md#quick-start), step 2.

## Everyday commands

```
telescope-mcp index "D:\Sounds"     add a folder
telescope-mcp index                 rescan
telescope-mcp search deep boom      search
telescope-mcp status                show what's indexed
```

## Search by sound

Optional. Read [what it does and which licenses allow it](user-guide.md#search-by-sound) first.

```
telescope-mcp setup-sound                       download the model (207 MB) and start measuring
telescope-mcp setup-sound --only NAME           measure only sounds with this in their library or path
telescope-mcp status                            show the progress
telescope-mcp index-by-sound --pause            stop measuring in the background
telescope-mcp index-by-sound --resume           start it again
telescope-mcp index-by-sound                    measure here and now. Ctrl+C stops it, and it resumes
telescope-mcp index-by-sound --library NAME     only some libraries (or --folder, --category)
telescope-mcp index-by-sound --threads 4        use more of the processor
telescope-mcp map                               open a map of your sounds (--look atlas, desk or pads)
telescope-mcp setup-sound --remove              delete the model and everything measured with it
```

## Any tool

```
telescope-mcp tools                 list the tools
telescope-mcp tools edit_sound      show one tool's options
telescope-mcp call TOOL OPTIONS     run a tool, with its options as JSON
```

Results are JSON on standard output. If a tool fails, the message goes to standard error and the
exit code is 1.

**macOS and Linux**

```bash
telescope-mcp call search_sounds '{"query": "camera shutter", "limit": 5}'
```

**Windows PowerShell**

PowerShell can strip the quotes from JSON on its way to a program. Pipe it in and use `-`:

```powershell
'{"query": "camera shutter", "limit": 5}' | telescope-mcp call search_sounds -
```

## Tell an agent about it

Paste this into the instructions file your agent reads (`AGENTS.md`, `CLAUDE.md` or `GEMINI.md`):

```
To find or edit sound effects, use the telescope-mcp command. Run "telescope-mcp tools" for the
list, "telescope-mcp tools NAME" for a tool's options, and pipe JSON options into
"telescope-mcp call NAME -". Original sounds are never changed.
```

## Settings

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `TELESCOPE_MCP_EXPORT_DIR` | Where edited sounds go | Telescope's "Save As" folder, or `Music/Telescope MCP Exports` |
| `TELESCOPE_MCP_LISTEN` | Set to `off` to stop the assistant from [hearing sounds](choosing-a-model.md) | On |
| `TELESCOPE_APP` | Full path of `Telescope.exe`, if the server can't find it (Windows) | Found by itself |
| `TELESCOPE_MCP_HOME` | Where the index is kept | `~/.telescope-mcp` |
