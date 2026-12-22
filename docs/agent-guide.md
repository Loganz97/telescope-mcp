# Agent guide

How to use telescope-mcp's tools well. Over MCP, the server sends you a short version of this. From
a shell, use the same tools through the [command line](command-line.md).

## The usual order

1. `library_overview` if you don't know what the user owns. If nothing is indexed, call
   `index_library`. With no arguments, its first run uses the folders set in Telescope.
2. `search_sounds` with a few descriptive words.
3. `analyze_sound` on the best two to five candidates.
4. `play_sound` so the user can choose. This opens an app on their computer, so play one sound at
   a time and only when they'd expect it.
5. `edit_sound`, `make_variations` or one of the building tools below.
6. Tell the user the saved path.

Unless you have `listen_to_sound` and take audio input, you can't hear. Say what the tags and
measurements show, and don't describe how a sound "feels" as if you'd listened to it.

### Checking your work by ear

If you take audio input, use `listen_to_sound` twice in every job: on your last two or three
candidates, and on everything you make before you hand it over.

1. Listen to the result. For a long sound, listen to the parts that matter, such as each hit, each
   join and the end.
2. Compare it with the request. Listen for clicks, a hit that lands early or late, a layer you can't
   hear, a tail that's cut, distortion or an obvious loop.
3. If something is off, change the settings and make it again from the original sounds, up to three
   times.
4. Tell the user what you checked, what you changed and anything that's still not right.

The clip goes to your provider, so work through a folder or library only when the user asks you to.
If no audio reaches
you, try opening `clip_path` with your own file reader. If that fails, use `analyze_sound` and say
you haven't heard the sound. In Codex's code mode, pass the clip on with `audio(result.content[0])`.
The user can [turn listening off](choosing-a-model.md), and then this tool isn't listed.

### Saving what you hear

After you hear a library sound, save it with `save_listening_notes`. Searches read those notes, and
`find_similar_sounds` moves up sounds whose notes share tags.

- Write what you heard. Don't copy the file name or keywords, since search already reads those.
- Say what it resembles as well as what it is, such as "like a large animal breathing out."
- Use plain, common words for tags, so that notes on related sounds match each other.
- Leave out what's missing. A tag such as "no reverb" would match a search for "reverb."
- If no audio reached you, don't save a note.

When the user asks you to describe a folder or library, call `sounds_without_notes`. Tell them how
many sounds and minutes are left and wait for a yes. Then hear and save a few at a time. In search
results, your notes are under `heard`.

## Searching

- Use the words a sound designer would tag: material, action, source, mood. "Whoosh fast airy"
  works better than "something quick flying past."
- `words`, the default for `match`, needs every word to appear, in any order. If no sound has them
  all, you get partial matches and a line in `notes` that says so. Read `notes` before you present
  results as exact.
- Typos and word endings are handled. Synonyms aren't, so try "quick" if "fast" comes up short.
- Numbered takes are grouped. The first is the result and the rest are in `other_takes`, each with
  its own id. Set `group_takes` to false to list them all.
- Use filters for facts and the query for description: `max_seconds`, `category` ("RISER"),
  `library_name` ("Foundation") and `folder`.
- An empty query with a filter lists everything that passes the filter.

With [search by sound](#search-by-sound) set up, a search with the default `field` and `match`
ranks them by how well they sound like the query, and tags that match move them up. Then:

- `matched_by` is `tags`, `sound` or `both`. Every tag match is still listed, but it can come below
  a sound that fits better.
- `match_strength` says how closely a result sounds like the query. In our tests, about three in
  four of the `strong` matches by sound alone were right, about one in three of the `fair` ones and
  one in twenty of the `weak` ones. Tell the user when a pick matched by sound alone, and check it
  first.
- `listen_from` appears for sounds over 10 seconds. It's where the best 10-second part starts, in
  seconds. Pass it to `listen_to_sound` as `start`, or tell the user where to listen.
  `find_similar_sounds` returns it too.
- `matching_sounds` counts tag matches, and `matched_by_sound_only` counts the other results.
- For exact tag searches, set `field`, or set `match` to `contains`. Those read only the text.

Folder names in Ocular Sounds libraries carry information. Examples are `Stride/High Heels` (shoe
type), `Felt/Natural Piano Pings/C` (note), and `Shift/Shift - Designed` next to
`Shift/Shift - Stems/<name>` (a finished sound and its layers).

## Finding sounds like another one

`find_similar_sounds` returns the closest matches to a sound, with a short reason for each. Use
`steer` for darker, brighter, shorter, longer, punchier or softer. Filters work as they do in
search.

- While `not_measured_yet` is above 0, the scan isn't finished. Call again with the same options.
  Each call takes about 30 seconds.
- `match_on: "sound_only"` ignores tags. It can turn up useful sounds from unrelated categories,
  and more misses.
- With search by sound, how sounds sound replaces the measurements in the ranking, and `why` starts
  with a `sound match`. A line in `notes` says when only some of them are measured by sound.
- Treat the results as candidates. They come from the audio, tags and any listening
  notes. Hear the closest few if you can, and let the user listen.

## When the user likes some results

Search again with the same options, and pass the ids the user liked in `more_like` and the ones they
didn't in `less_like`. Both `search_sounds` and `find_similar_sounds` take them. Judged sounds are
left out, and with search by sound the rest are ranked closer to the liked ones. Nothing is
remembered between calls, so pass every mark so far each time.

## Search by sound

This is optional. The user sets it up with a terminal command, which downloads a model.

- When `index_library` returns `optional_next_step`, offer it once, with the command and the license
  reminder. Otherwise, suggest it only when tag searches keep falling short.
- Once it's set up, sounds are measured in the background, including new ones. `library_overview`
  shows how many are measured and waiting and about how long is left. You don't need to wait for it.
- Before the user adds a library, ask whether its license allows using the sounds with AI. Ocular
  Sounds' license doesn't allow training, testing or evaluating AI with its sounds. If a library
  doesn't allow it, call `index_by_sound` with `only` set to the ones that do, or with `action` set
  to `pause`, before you index the new folder.
- `index_by_sound` with `action` set to `start` turns measuring back on.

## Showing the map

`show_sound_map` opens a map of the library in the user's browser, where sounds that sound alike sit
together. Use it when they want to look around or pick by ear. It needs search by sound. They can
copy the sounds they picked and paste the list to you, and it includes the ids. Call it again after
new sounds are measured, since an open map doesn't change. `look` is `atlas`, `desk` or `pads`.

## Keeping picks

`edit_shortlist` saves sounds with notes under a project name. `show_shortlist` lists the projects
or shows one. Check it when the user comes back to earlier work. To remove a pick, use the pick
number that `show_shortlist` returns.

## Reading an analysis

| Field | How to use it |
| --- | --- |
| `loudness_lufs` | How loud it seems overall (ITU-R BS.1770-4). Compare it between sounds. |
| `peak_db`, `average_db` | A large gap means a punchy sound. A small gap means a steady one. |
| `brightness_hz` | Higher is brighter. Compare it between candidates. |
| `band_share_percent` | Where the energy sits. A sub-heavy boom is mostly `low`. |
| `stereo_width` | 0 is mono. |
| `events` | Start and end of each separate hit. Use these times to trim. |
| `level_over_time_db` | The sound's shape, in up to 40 steps from start to end. |

## Editing

`operations` run in order, and each one works on the result of the one before. After a trim, time
0 is the new start.

```json
{
  "sound": 2789,
  "operations": [
    {"type": "trim", "start": 0.93, "end": 1.94},
    {"type": "fade_out", "seconds": 0.1},
    {"type": "distance", "distance": 0.4, "pan": -0.3, "room_size": 0.6},
    {"type": "normalize"}
  ],
  "output_name": "Camera hit across room"
}
```

- Put `normalize` last when the user wants a full-level file. Leave it out after `distance` when
  the drop in level is the point.
- `distance` runs from 0 (right here) to 1 (far away). Start around 0.3 for across a room and 0.7
  for down the street, then let the user adjust.
- `speed` changes pitch and length together.
- Do everything in one call. To build on an earlier edit, pass its returned `path` as `sound`.
- If the user names a project folder, pass it as `output_folder`. It must already exist.

For repeated sounds such as footsteps, use `make_variations`. Start with `subtle`. Use `medium` if
the copies are still recognizable, and `strong` for creatures and effects. Report the `seed` so the
set can be made again. If the library already has several recorded takes, offer those first, since
real takes sound better than processed copies.

### Telescope's own tools (Windows)

On Windows, `use_telescope_tools` runs the Telescope app's own Distance, Variation, Normalize,
Fade In and Fade Out, so the result is exactly what the app makes. Prefer it for those
effects whenever it's listed. It opens a copy of Telescope out of sight, with its own settings, so
the user's Telescope, library and originals stay as they are, and nothing shows on the screen.

```json
{
  "sound": 2789,
  "steps": [
    {"type": "distance", "distance": 55, "pan": -30, "reverb": true, "room_size": 60},
    {"type": "normalize"}
  ],
  "output_name": "Camera hit across room"
}
```

- Settings use the app's own scales: percent from 0 to 100, and pan from -100 (left) to 100
  (right).
- Fades and Normalize work on the whole sound. Telescope's fades are straight lines from start to
  end, and its Normalize sets the peak to 0.0 dB. For a short fade on part of a sound, use
  `edit_sound`.
- Variation takes every control in its panel: `mode` (`foley` or `melodic`), `pitch`, `volume`,
  `control_points`, `link_pitch_and_volume`, `randomize_eq`, `fade_in`, `fade_out`,
  `time_stretch`, `preserve_formants` and `humanize`. Each call makes one new take. Call it again
  for more.
- `foley` mode bends the pitch up and down as the sound plays, by up to about 3 semitones at 100.
  `melodic` mode moves the whole sound by one random number of whole semitones, up or down: about 1
  at 10, 5 at 40 and an octave at 100. It can land on no change at all, so call it again if it does.
  It doesn't follow a musical key.
- `humanize` shifts the sound by a few milliseconds and up to about 1 dB. It doesn't change pitch
  or tone, so it matters most for repeated hits.
- Leave `preserve_formants` off with `melodic` mode or `time_stretch`. The app has it on by default,
  but Telescope 1.2.0 can add a click at the start or end and then turn the rest of the sound far
  down. The result's `level_change_db` shows how much quieter it got, and a note warns you.
- Each Distance or Variation step takes about 7 to 18 s, and a call takes at most 4 steps. The
  first call also waits a few seconds for the app to open.
- The result lists each step with the settings Telescope read back, and `made_by` names the app
  version. Every file is checked before it's returned.
- If it fails, use `edit_sound` or `make_variations` instead, and tell the user the result came
  from this server's own version of the effect, which sounds a little different.

## Building new sounds

**`layer_sounds`** mixes 2 to 12 sounds. Designed sounds rarely peak at their start, so to land two
hits together, give both the same `at` and set `align` to `peak`:

```json
{
  "layers": [
    {"sound": 412, "at": 2.0, "align": "peak"},
    {"sound": 87, "at": 2.0, "align": "peak", "gain_db": -4},
    {"sound": 1530, "at": 2.0, "align": "end", "gain_db": -6}
  ],
  "output_name": "Vault door slam"
}
```

The result lists where each layer starts, peaks and ends. Adjust and run it again.

**`build_sequence`** places single hits over time. Pass several takes of one sound, and give `rate`
with `duration` or `count`. Set a lower `end_rate` to slow down. For footsteps, 100 to 120 per
minute is a walk. Each take should be one hit, so trim hits out of longer recordings first.

**`fit_to_length`** makes a sound exactly as long as you ask. `auto` chooses a method and says why.
For risers, `keep: "end"` saves the hit. For ambiences, `seamless_loop` gives a file that repeats.

## Exporting a batch

`export_sounds` does edits, channels and sample rate, loudness, then bit depth, in that order.

```json
{
  "sounds": [{"sound": 12}, {"sound": 40, "name": "scene02_door"}],
  "output_folder": "D:\\Film\\Audio",
  "sample_rate": 48000,
  "name_pattern": "scene02_{number}_{title}",
  "match_loudness": {"target_lufs": -23},
  "write_list": true
}
```

- Put the whole job in one call. The median loudness and `{number}` depend on the full list.
- If the result has `continue_with`, call again with exactly those arguments until it doesn't.
- Read every entry in `results`. Each has a path or an error, and `short_by_lu` when a sound
  couldn't reach the target.
- `match_loudness` takes `target_lufs`, `like` (another sound), or `{}` for the group's median.

## Spotting to a timeline

`edit_cue_sheet` keeps the sheet. `export_timeline` writes the files.

1. Get the frame rate, drop-frame, timeline start and picture end from the user. Don't guess.
2. Set `time_format` to `timecode` for labels from an editor (the default) or `clock` for times
   from a media player. Clock times count from the start of the picture.
3. Pick a sound for each cue, plus up to three alternates. A cue without a sound is allowed and is
   listed as a problem.
4. Run `export_timeline` with `check_only`, tell the user the problems and warnings, then export.
5. If the result has `continue_with`, call again with exactly those arguments until it doesn't.

```json
{
  "sheet": "Night scene",
  "settings": {
    "frame_rate": "23.976",
    "timeline_start": "01:00:00:00",
    "timeline_end": "01:14:30:00"
  },
  "set_cues": [
    {"cue": "1", "at": "01:12:04:00", "description": "door slams", "sound": 2240,
     "alternates": [2246], "align": "peak", "gain_db": -3},
    {"cue": "2", "at": "01:00:00:00", "description": "rain", "sound": 1867,
     "track": "ambience", "fade_in": 1.0, "fade_out": 2.0}
  ]
}
```

```json
{"sheet": "Night scene", "sample_rate": 48000, "bit_depth": 24, "check_only": true}
```

- Call `edit_cue_sheet` with only `sheet` to read it, or with no arguments to list sheets.
- To change a cue, send its number and only the fields that change. `null` clears a field.
- `remove_cues` takes cue numbers. After a picture change, use
  `"shift": {"from": "01:13:00:00", "frames": -48}`.
- `align: "peak"` puts the loudest 10 ms of the sound on `at`. Use it for impacts. In a
  long, low boom the single highest sample can fall a few hundredths of a second away.
- An ambience runs to `until`, or to `timeline_end`, and is extended with loop joins if needed. It
  fades in and out over 0.5 s unless you say otherwise. Other sounds play once and are cut at
  `until`.
- Each track type gets one stem. If anything would clip, every file is lowered by the same amount,
  reported as `lowered_by_db`.

## What can go wrong

- Errors are written to be acted on. Read the message, fix the input and try once more.
- Ids stay the same across rescans, but a file that was moved gets a new one.
- Only indexed sounds and files this server made can be opened. If the user names another file, ask
  before you index its folder.
- Sounds several minutes long can take over a minute to edit, stretch or export with `operations`.
  If the client gave up waiting, look for the finished file before you try again.
- `use_telescope_tools` can say the app is busy in another chat, or that it couldn't find
  Telescope. In the second case, ask the user where Telescope.exe is and suggest they set
  `TELESCOPE_APP` to that path.
- Variations of a long stereo sound take a few seconds each. Ask for fewer, or a shorter region,
  if the client has a time limit.
