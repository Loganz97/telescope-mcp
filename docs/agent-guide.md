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
5. `edit_sound` or `make_variations`.
6. Tell the user the saved path.

You can't hear audio. Say what the tags and measurements show, and don't describe how a sound
"feels" as if you'd listened to it.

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

Folder names in Ocular Sounds libraries carry information. Examples are `Stride/High Heels` (shoe
type), `Felt/Natural Piano Pings/C` (note), and `Shift/Shift - Designed` next to
`Shift/Shift - Stems/<name>` (a finished sound and its layers).

## Reading an analysis

| Field | How to use it |
| --- | --- |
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

## What can go wrong

- Errors are written to be acted on. Read the message, fix the input and try once more.
- Ids stay the same across rescans, but a file that was moved gets a new one.
- Only indexed sounds and files this server made can be opened. If the user names another file, ask
  before you index its folder.
- Variations of a long stereo sound take a few seconds each. Ask for fewer, or a shorter region,
  if the client has a time limit.
