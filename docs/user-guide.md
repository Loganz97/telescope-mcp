# User guide

This guide assumes you've finished the [quick start](../README.md#quick-start).

## Index your sounds

Say: **"Index my Telescope library."**

The assistant picks up the folders you've set in Telescope. If you haven't added any there, name
the folder yourself: "Index the sounds in D:\Sound Libraries." A library of a few thousand sounds
takes about 10 seconds.

Ask for a rescan whenever you add sounds, unzip a library or reconnect a drive. Libraries that are
still zipped can't be searched, and the assistant will tell you if it finds any.

## Find a sound

Describe what you hear in your head, plus anything that matters about length or source:

- "Find a deep cinematic boom with a long tail."
- "I need a riser under six seconds that feels tense."
- "Show me high heels on wood, but no stairs."
- "Which city ambiences have church bells in them?"
- "What's in the Shift library?"

Then ask it to **play** a result, or to **show it in its folder** so you can drag it into your
timeline.

The assistant can't hear. It works from the tags Ocular Sounds embeds in each file, along with
measurements such as loudness and brightness. Your ears make the final call.

## Edit a sound

Ask in plain words, and combine steps in one request:

- "Trim it to the second hit and fade out the last 100 milliseconds."
- "Reverse it, then normalize it."
- "Make it sound like it's across the street, a little to the left."
- "Give me six variations of this footstep so they don't sound copied."

| Edit | What it does |
| --- | --- |
| Trim | Keeps one part of the sound |
| Fade in, fade out | Smooths the start or end |
| Reverse | Plays all or part of it backward |
| Normalize | Raises or lowers the level so the loudest peak sits at -0.5 dB |
| Speed | Makes it faster and higher, or slower and lower |
| Distance | Moves it away or to one side, with or without room reverb |
| Variations | Makes up to 20 copies with small changes in pitch, level, tone, panning and length |

If you like a set of variations, ask for the **seed**. The same seed and settings make the same
set again.

## Where edits go

Your originals are never changed, and an edit never replaces an existing file. Edits are saved as
24-bit WAV files with the original's tags, in the first of these that applies:

1. The folder you name, such as "save it in my project's audio folder." The folder has to exist.
2. The "Save As" folder chosen in Telescope's settings.
3. `Music/Telescope MCP Exports`.

To see edits in Telescope, add that folder there as a library.

## Fix a problem

- **The assistant says it has no Telescope tools.** Start a new chat, then check that the server is
  listed. The page for your assistant shows how.
- **`telescope-mcp` isn't found.** Run `uv tool update-shell`, then open a new terminal. For a
  desktop app, use the full path as described on your assistant's page.
- **A sound is missing.** Its drive may be disconnected, or the file may have moved. Reconnect the
  drive or ask for a rescan.
- **Nothing matches.** Try other words for the same thing. The tags are in English.
- **An edit is refused for length.** Edits take up to 15 minutes of audio and variations up to 60
  seconds. Ask for part of the sound.

## Update or remove

```
uv tool upgrade telescope-mcp
uv tool uninstall telescope-mcp
```

The search index is kept in the `.telescope-mcp` folder in your home folder. You can delete that
folder at any time, and the next indexing makes a new one.
