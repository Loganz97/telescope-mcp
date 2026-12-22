# telescope-mcp

[![Tests](https://github.com/Loganz97/telescope-mcp/actions/workflows/test.yml/badge.svg)](https://github.com/Loganz97/telescope-mcp/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Let ChatGPT, Claude, Gemini or Grok search and edit the sounds you manage with
[Telescope](https://ocularsounds.com/products/telescope), the sample manager from Ocular Sounds. Describe what you
need, and the assistant finds it in your library, edits it and saves a new file.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/timeline-dark.svg">
  <img alt="Waveforms of three tracks on a 40-second timeline: a night ambience throughout, footsteps from 6 seconds, and a layered hit at 22.5 seconds." src="docs/images/timeline-light.svg">
</picture>

*A 40-second scene made with this server: an ambience, footsteps and a hit, each placed at its
timecode.*

- **Runs on your computer.** The server makes no network requests. The one command that does is the
  optional `setup-sound`, which downloads a model. Search results and measurements do go to the
  assistant you connect, and so do short clips when a model listens to a sound.
- **Keeps your originals safe.** Every edit is saved as a new file.
- **Shows your library as a map.** Sounds that sound alike sit together, and a click plays one. This
  part is [optional](#search-by-sound-optional).
- **Finds your folders for you.** It reads the ones you've already added in Telescope.

## Choose your AI model

For the best results, use a model that can hear. It can listen to your sounds before it recommends
one, then check what it makes and fix anything that sounds wrong.

| Model | Hears audio | Watches video | Set it up |
| --- | --- | --- | --- |
| **GPT-6.3 Astra** (recommended) | Yes | Yes | [ChatGPT and Codex](docs/chatgpt.md) |
| **Gemini 4 Neon or Helium** (recommended) | Yes | Yes | [Google Gemini](docs/gemini.md) |
| **Gemini 3.8 Flash** | Yes | Yes | [Google Gemini](docs/gemini.md) |
| **Other GPT models**, such as GPT-6.2 Sol | No | No | [ChatGPT and Codex](docs/chatgpt.md) |
| **Claude**, any model | No | No | [Claude](docs/claude.md) |
| **Grok**, any chat model | No | No | [Grok](docs/grok.md) |

**Of the GPT models in Codex, only GPT-6.3 Astra can hear and watch.** The others take only text and
images, and so do Claude and Grok. They can still find, edit and layer your sounds using tags and
measurements, but they can't check a result by ear.

When a model listens, short clips of your sounds go to the company that runs it. Read
[Letting a model listen](docs/choosing-a-model.md) first. It covers your sounds' license, privacy and
how to turn listening off. Whichever model you use, listen before you commit to a sound.

## Quick start

You need some sounds on your computer, and Windows or macOS.

> [!IMPORTANT]
> **This has only been used with Telescope on Windows.** It should work on a Mac too: the automated
> tests pass on macOS and Linux, but nobody has tried it with Telescope there yet. If it doesn't find
> your folders on a Mac, name one: "Index the sounds in /Users/you/Music/Ocular Sounds." Please
> [report any problems](https://github.com/Loganz97/telescope-mcp/issues).


1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
   [Git](https://git-scm.com/downloads).
2. Install telescope-mcp:

   ```
   uv tool install git+https://github.com/Loganz97/telescope-mcp
   ```

3. Connect your assistant with its command:

   | Assistant | Command |
   | --- | --- |
   | [ChatGPT and Codex](docs/chatgpt.md) | `codex mcp add telescope -- telescope-mcp` |
   | [Claude](docs/claude.md) | `claude mcp add telescope --scope user -- telescope-mcp` |
   | [Google Gemini](docs/gemini.md) | `agy mcp add telescope telescope-mcp` |
   | [Grok](docs/grok.md) | `grok mcp add telescope -- telescope-mcp` |

4. Start a new chat and say: "Index my Telescope library." It takes about 10 seconds for a few
   thousand sounds.

If your terminal says `telescope-mcp` isn't found, run `uv tool update-shell` and open a new
terminal.

## How it finds your sounds

**You don't have to say where Telescope is installed.** The server reads the list of folders you've
added in the app, so in most cases you don't have to point it at anything.

| Your setup | What to do |
| --- | --- |
| Your folders are already in Telescope | Say "Index my Telescope library." |
| Your sounds are somewhere else, or you don't have Telescope | Name the folder: "Index the sounds in D:\Sound Libraries." Folders inside it are included. |
| You added, moved or unzipped sounds | Say "Rescan my library." |
| A library is still a .zip file | Unzip it first, then rescan. |

The server only looks in Telescope's folders and the ones you name. It doesn't search the rest of
your computer. After the first time, it remembers your folders in every new chat.

To use Telescope's own effects on Windows, the server also has to find `Telescope.exe`. It checks
the usual places. If it can't find the app, open Telescope and ask again.

## Search by sound (optional)

Search normally reads the tags in your files. You can also add a model that judges how they
actually sound, so "glass breaking" can find a file that's only named "SFX_0412," and "more like
this" finds closer matches.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/search-by-sound-dark.svg">
  <img alt="Bar chart of how many of the top five results were the right kind of sound. Find similar sounds went from 66% with tags and measurements to 83% with search by sound. Search by words went from 69% to 86%, and from 53% to 82% when half the sounds had no tags." src="docs/images/search-by-sound-light.svg">
</picture>

*Measured on 1,000 labeled, openly licensed clips from
[FSD50K](https://zenodo.org/records/4060432). We also chose the settings with these clips, so
expect somewhat smaller gains on your own sounds.*

It's a finished model, [LAION's larger_clap_general](https://huggingface.co/laion/larger_clap_general).
It runs on your computer, sends nothing out and trains nothing.

> [!IMPORTANT]
> **Check your sounds' license first.** Ocular Sounds' license doesn't allow using its sounds to
> train, test or evaluate AI, and other companies have similar rules. If you aren't sure that yours
> allows this, ask the company that sold them. We tested this feature with openly licensed sounds
> and haven't tried it on Ocular Sounds libraries.

```
uv tool install "telescope-mcp[sound] @ git+https://github.com/Loganz97/telescope-mcp"
telescope-mcp setup-sound
```

The packages take about 80 MB and the model 207 MB. Your sounds are then measured in the background,
which takes 30 to 60 minutes for 2,800 sounds, and new sounds are picked up by themselves. Read
[Search by sound](docs/user-guide.md#search-by-sound) for how to include only some libraries, pause it or remove it.

### See your library as a map

> "Show me a map of my sounds."

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/atlas-dark.png">
  <img alt="A map of 1,000 sounds as dots in named, colored areas such as Water, Bell, Engine and Human voice." src="docs/images/atlas-light.png">
</picture>

Each dot is a sound, and sounds that sound alike sit close together. The areas are named with words
from your own library, and more names appear as you zoom in. The map opens in your browser and needs
search by sound.

| Click a sound to hear it and see its closest matches | Circle several and copy the list for your assistant |
| --- | --- |
| ![A selected shaker, linked to its eight closest sounds.](docs/images/atlas-close.png) | ![Seventeen shakers and tambourines picked on the map and shown in a list.](docs/images/atlas-pick.png) |

This look is called Atlas. You can also ask for **Desk**, which adds a list of groups, or **Pads**,
where every sound is a pad you can play:

| Desk | Pads |
| --- | --- |
| ![A list of sound groups beside a plain map.](docs/images/map-desk.png) | ![Sounds as rows of pads in named, colored groups.](docs/images/map-pads.png) |

When you add sounds, ask for the map again. The areas you know stay about where they were.

*The pictures show openly licensed clips from FSD50K.*

## Examples

These were made with the server's own tools from Ocular Sounds libraries. The pictures are drawn
from the files it saved. The audio isn't included, because the sounds belong to Ocular Sounds.

### Layer a hit

> "Put a deep boom under a metal impact, with a whoosh leading into it."

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/layers-dark.svg">
  <img alt="Waveforms of a whoosh, an impact and a boom, and the single file that combines them. The impact and boom peak together at 3 seconds." src="docs/images/layers-light.svg">
</picture>

The assistant searched for each part, lined up the loudest moments of the impact and the boom, and
turned the mix down by 1.9 dB so it wouldn't clip.

<details>
<summary>What the assistant sent</summary>

Sound ids come from your own index, so yours will be different.

```json
{
  "layers": [
    {"sound": 2056, "at": 2.6, "align": "peak", "gain_db": -4},
    {"sound": 2174, "at": 3.0, "align": "peak"},
    {"sound": 2264, "at": 3.0, "align": "peak", "gain_db": -3}
  ],
  "output_name": "Whoosh impact boom"
}
```

</details>

### Build footsteps

> "Twelve steps in high heels on wood, slowing to a stop."

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/footsteps-dark.svg">
  <img alt="Waveform of twelve footsteps over nine seconds, with the gaps between them growing." src="docs/images/footsteps-light.svg">
</picture>

It used five single-step recordings and never played the same one twice in a row. The steps slow
from 110 to 40 a minute.

<details>
<summary>What the assistant sent</summary>

```json
{
  "sounds": [1198, 1199, 1200, 1201, 1202],
  "count": 12,
  "rate": 110,
  "end_rate": 40,
  "movement": "alternate",
  "output_name": "Heels slow to a stop"
}
```

</details>

### Line sounds up with your video

> "My scene is 40 seconds at 24 fps and starts at 01:00:00:00. Night ambience throughout, the heels
> at 01:00:06:00, and the hit at 01:00:22:12."

That's the picture at the top of this page. You get one long file per track to drop at the start of
your timeline, a separate file for each sound and a spreadsheet of what goes where:

```
Night scene v01/
├── Stems/
│   ├── Ambience.wav
│   ├── Effects.wav
│   └── Foley.wav
├── Cues/
│   ├── 001 01-00-00-00 night field.wav
│   ├── 002 01-00-06-00 heels slow to a stop.wav
│   └── 003 01-00-22-12 the reveal.wav
└── cue list.csv
```

### More to try

- "Find a riser under six seconds that feels tense, and play me the best two."
- "Find more like this one, but darker."
- "I like the second and fourth ones. Find more like those, and less like the first."
- "Make five variations of this door so it doesn't sound copied."
- "Loop this ambience to exactly 90 seconds."
- "Export these 12 sounds to my project at 48 kHz, all at the same loudness."

## What it can do

| Area | Tools |
| --- | --- |
| **Find** | `search_sounds`, `find_similar_sounds`, `show_sound_map`, `get_sound`, `analyze_sound`, `play_sound` |
| **Edit** | `edit_sound` (trim, fades, reverse, normalize, speed, distance), `make_variations` |
| **Edit with Telescope** | `use_telescope_tools` (Distance, Variation, Normalize, Fade In, Fade Out), on Windows |
| **Build** | `layer_sounds`, `build_sequence`, `fit_to_length` |
| **Deliver** | `export_sounds`, `edit_cue_sheet`, `export_timeline` |
| **Listen** | `listen_to_sound`, `save_listening_notes`, `sounds_without_notes`, for models that take audio |
| **Organize** | `index_library`, `index_by_sound`, `library_overview`, `edit_shortlist`, `show_shortlist` |

## Documentation

- **[User guide](docs/user-guide.md):** what to ask for, what each edit does, and fixes for common
  problems.
- **[Letting a model listen](docs/choosing-a-model.md):** what a model hears, and how to turn
  listening off.
- **[Agent guide](docs/agent-guide.md):** how an AI agent should use the tools.
- **[Command line](docs/command-line.md):** every tool from a terminal or a script, without MCP.
- **[AGENTS.md](AGENTS.md):** for people and coding agents changing this project.

## How it relates to Telescope

Telescope 1.2.0 has no command line or API. This server reads Telescope's folder list and
collections, never writes to them, and does its own searching. Edits can run in two ways.

**With Telescope's own tools, on Windows.** `use_telescope_tools` runs the app's Distance, Variation,
Normalize, Fade In and Fade Out, so you get what the app makes. It opens a second copy of Telescope
out of sight, with its own settings, and checks every file before handing it over. You can keep
using your own Telescope while it works. This depends on the app's buttons staying the same, so a
Telescope update could break it. If it fails, the assistant uses the tools below.

**With this server's own tools, on any system.** They work without Telescope:

- **Normalize** sets the loudest peak to -0.5 dB, and you can change that. In our tests, Telescope's
  own Normalize set it to 0 dB.
- **Fades** can be any length. Telescope's run across the whole sound here.
- **Distance** follows Telescope's measured volume and tone closely at every distance we compared.
  Its room reverb is our own and will sound different.
- **Variation** follows the same ideas and controls, but it will sound different. It has no Melodic
  mode or Humanize option.

Telescope's metadata editor isn't included in either.

## License

[MIT](LICENSE). You can use, change and sell this code, including inside closed-source software,
as long as you keep the license notice with it.

The packages it installs have their own licenses, all of which allow commercial use. One to know
about is libsndfile, which soundfile uses to read and write audio files. It's under the LGPL, so
if you ship it with your own app, its license asks you to let people replace that library. The
signal processing in `dsp.py` needs only NumPy and SciPy.

Search by sound is optional and uses [LAION's larger_clap_general
model](https://huggingface.co/laion/larger_clap_general), which is under the Apache-2.0 license. The
`setup-sound` command downloads the ONNX version from
[Xenova/larger_clap_general](https://huggingface.co/Xenova/larger_clap_general), whose page states
no license of its own. The model isn't part of this repository.

This repository contains no Telescope code and no Ocular Sounds audio. Your sounds remain under
the license you bought them with. Telescope and Ocular Sounds are names of their owner.
