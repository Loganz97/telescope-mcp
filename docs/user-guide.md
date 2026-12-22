# User guide

This guide assumes you've finished the [quick start](../README.md#quick-start).

## Index your sounds

Say: **"Index my Telescope library."**

The assistant picks up the folders you've set in Telescope. If you haven't added any there, name
the folder yourself: "Index the sounds in D:\Sound Libraries." A library of a few thousand sounds
takes about 10 seconds.

It doesn't matter where Telescope is installed, and the app doesn't have to be open. The assistant
looks only in the folders set in Telescope and the ones you name, including any folders inside them.
It remembers them, so you do this once.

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

Most assistants can't hear. They work from the tags Ocular Sounds embeds in each file, along with
measurements such as loudness and brightness. A few models [can also listen](choosing-a-model.md),
and they check what they make before giving it to you. Either way, your ears make the final call.

## Find more like it, and keep your picks

- "Find more like this one, but darker." You can also ask for brighter, shorter, longer, punchier
  or softer.
- "Save these two for the short film, and note that the first is for the door in scene 4."
- "What did I pick for the short film?"

The first similarity search has to measure your library, which takes a few minutes for a few
thousand sounds. The assistant may need several calls to finish. Later searches take about a
second.

If your model can hear, it can also save notes on what your sounds sound like. Those notes make
searches and similar sounds better: see
[Build up listening notes](choosing-a-model.md#build-up-listening-notes).

Your picks are kept in shortlists that last between chats. They're separate from Telescope's
collections and don't show up in Telescope. Removing a pick never deletes a file.

## Search by sound

This is optional. Without it, search reads tags and similar sounds are found from tags and
measurements. With it, a model on your computer also compares how sounds sound:

- A search ranks sounds by how well they sound like your words, and matching tags move them up. It
  also finds sounds whose tags don't mention what you asked for. Each result says whether it matched
  by its tags, its sound or both.
- "Find more like this one" gives closer matches.
- Tell your assistant which results you like and which you don't. It searches again, closer to the
  ones you like. Nothing is learned or saved from that.

The model is LAION's larger_clap_general. It's already finished: your sounds don't train it, and
nothing leaves your computer.

**Check your license first.** Ocular Sounds' license doesn't allow using its sounds to train, test or
evaluate AI, and other companies have similar rules. If you aren't sure that yours allows this, ask
the company that sold them. You can include only the libraries that do.

1. Install telescope-mcp again with the extra packages, about 80 MB. Close your assistant first.

   ```
   uv tool install "telescope-mcp[sound] @ git+https://github.com/Loganz97/telescope-mcp"
   ```

2. Download the model, 207 MB. If the download stops, run the command again and it continues. To
   include only some of your sounds, name them with `--only`.

   ```
   telescope-mcp setup-sound
   telescope-mcp setup-sound --only "My Recordings"
   ```

Your sounds are then measured in the background, at low priority on one processor thread. That takes
30 to 60 minutes for 2,800 sounds. You can search the whole time, and more sounds are found as it
goes on. Every finished sound is kept, so it continues later if it's interrupted.

After that, it keeps itself up to date. When your assistant starts, it looks for sounds that you
added, changed or removed in your indexed folders and measures the new ones. Moved files don't need
it again. Ask your assistant "how far along is search by sound?" or run `telescope-mcp status` to
see the progress.

To pause it, ask your assistant or run `telescope-mcp index-by-sound --pause`. It stays paused until
you ask to start it again or run `telescope-mcp index-by-sound --resume`. **Pause it before you add a
library whose license doesn't allow this**, or use `--only`.

The model takes up to about 500 MB of memory while it works, and it's let go after five idle
minutes. On a Mac, its packages need Apple silicon and macOS 14 or later.

It isn't always right. It can miss a sound, and it can find a match for words that don't describe
a sound at all. Files over 10 seconds are judged by their best 10-second part, so a short event in a
long recording can be found, and the assistant can tell you where it is. Beyond 4 minutes, only 24
parts spread over the file are checked.

To remove it, close your assistant and run `telescope-mcp setup-sound --remove`. That deletes the
model and everything measured with it. Your sounds aren't touched.

## See your library as a map

Ask "Show me a map of my sounds," or run `telescope-mcp map`. It opens in your browser and needs
[search by sound](#search-by-sound).

- **Hear a sound:** click its dot. Its closest matches are listed and linked on the map.
- **Look around:** scroll to zoom and drag to move. More names appear as you zoom in.
- **Pick several:** choose **Lasso** and draw around them. Then choose **Copy list** and paste the
  list into your chat.
- **Change the look:** ask for the Desk look, with a list of groups beside the map, or the Pads
  look, where every sound is a pad.

An open map doesn't change by itself, so ask again after you add sounds. The areas you know stay
about where they were. A group with no words in common says "No shared words."

WAV, FLAC, OGG and MP3 files play in the map. AIFF files don't, so ask your assistant to play those.
The map has only been tried in Chrome and Edge. Its page lists your file paths, so don't share it.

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
| Normalize | Raises or lowers the level so the loudest peak sits at -0.5 dB, or a level you choose |
| Speed | Makes it faster and higher, or slower and lower |
| Distance | Moves it away or to one side, with or without room reverb |
| Variations | Makes up to 20 copies with small changes in pitch, level, tone, panning and length |

On Windows, the assistant can also use Telescope's own Distance, Variation, Normalize, Fade In
and Fade Out, so you get exactly what the app makes. It runs a copy of Telescope out of
sight, with its own settings, so nothing appears on your screen and your own Telescope, library
and settings stay as they are. You can keep using Telescope meanwhile. If the assistant can't find
Telescope, set `TELESCOPE_APP` to the full path of Telescope.exe in the server's settings.

Telescope's Variation has two modes. **Foley** bends the pitch slightly as the sound plays, which
suits effects. **Melodic** moves the whole sound up or down by whole semitones, which suits notes
and tones. **Humanize** shifts each take by a few milliseconds and up to about 1 dB.

If you like a set of variations, ask for the **seed**. The same seed and settings make the same
set again.

## Build a new sound

- "Put this boom under that impact, with the whoosh ending right on the hit."
- "Give me ten seconds of heels on wood, slowing to a stop."
- "Make this riser exactly 3.5 seconds, and keep the hit at the end."
- "Extend this rain to two minutes so it loops."

Sequences work best with several recorded takes of the same sound. Ask for the **seed** if you
want the same sequence again later. Listen to the joins in a loop before you use it.

## Send sounds to your project

Try: "Export these 12 sounds to D:\Film\Audio at 48 kHz, named by scene, all at the same loudness."
In one request, the assistant can:

- convert to 44.1, 48 or 96 kHz, and to 16-bit, 24-bit or 32-bit float
- name the files one by one or from a pattern
- make the same edits to every sound
- match loudness to a number in LUFS (the standard unit for loudness), to one of your sounds, or to
  the middle of the group
- write a spreadsheet of what was exported, with each file's source and copyright text

A sound that needs no change is copied exactly. Loudness matching only turns the level up or down.
A sharp click may stop short of the target so it doesn't peak above -1 dB, and the result says by
how much.

## Spot sounds to your video's timeline

Give your assistant the moments in your scene and it'll keep a cue sheet, pick a sound for each one
and write files that drop into your video editor at the right times. Ask for things like:

- "Spot these to my timeline: 01:00:12:04 door slams, 01:00:19:00 car pulls away, rain throughout.
  It's 23.976 and starts at 01:00:00:00."
- "Move everything after 01:04:00:00 two seconds later, we added a shot."
- "Swap cue 3 for the second alternate and export again."
- "Check the sheet and tell me what's missing before you export."

Have these ready: the sequence's frame rate, whether it's drop-frame, the timecode where it starts
and where the picture ends. Say whether your times are timecode from your editor or times from a
media player, since the two drift apart at rates such as 23.976.

Each export goes into a new folder, such as "Night scene v02". Nothing is overwritten. It holds:

- `Stems`: one long file for each kind of sound in use (effects, foley, ambience, design, music).
  They're all the same length and all start at the first frame of your timeline.
- `Cues`: one file for each cue, with its volume and fades already applied.
- `Alternates`: the other choices you might want to try, if there are any.
- `cue list.csv`: each cue's time, file, source sound and rights text, and whether it's new, moved
  or replaced since the last export.

**Getting them into your editor.** To hear the whole soundtrack in place, import the stems and put
each on its own audio track, starting at the very first frame of the timeline. To keep sounds
separate so you can slide or swap them, import the files in `Cues` instead and place each one at the
`file_timecode` shown in the cue list. That can differ from the cue's own time when a sound's
loudest moment is what has to land on the cue. Use one method or the other, or mute the stems, so
you don't hear everything twice.

A folder that contains `NOT FINISHED.txt` isn't complete. Ask your assistant to export again.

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
- **An edit is refused for length.** Edits take up to 15 minutes of audio, and variations and
  stretching up to 60 seconds. Ask for part of the sound.

## Update or remove

```
uv tool upgrade telescope-mcp
uv tool uninstall telescope-mcp
```

The search index is kept in the `.telescope-mcp` folder in your home folder. You can delete that
folder at any time, and the next indexing makes a new one.
