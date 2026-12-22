# telescope-mcp

Let ChatGPT, Claude, Gemini or Grok search and edit the sounds you manage with
[Telescope](https://ocularsounds.com/), the sample manager from Ocular Sounds. Ask for "a deep
boom with a long tail" or "eight footsteps in heels that don't sound copied," and the assistant
finds the files, plays you the candidates and saves edited copies. It can also layer sounds, build
footstep sequences, loop ambiences, match loudness, send a whole batch to your project folder and
line sounds up with moments in your video.

Everything runs on your computer. The server makes no network requests, and your original files
are never changed. Search results and measurements do go to whichever assistant you connect.

## Quick start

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

4. Start a new chat and say: "Index my Telescope library."

If your terminal says `telescope-mcp` isn't found, run `uv tool update-shell` and open a new
terminal.

## Documentation

- **[User guide](docs/user-guide.md):** what to ask for, what each edit does, and fixes for common
  problems.
- **[Agent guide](docs/agent-guide.md):** how an AI agent should use the tools.
- **[Command line](docs/command-line.md):** every tool from a terminal or a script, without MCP.
- **[AGENTS.md](AGENTS.md):** for people and coding agents changing this project.

## How it relates to Telescope

Telescope 1.2.0 has no command line or API, so this project does its own processing. This server
reads Telescope's folder list and collections, never writes to them, and does its own
searching and editing.

- **Close to Telescope:** Normalize uses the same -0.5 dB target. Trim, fades and reverse do the
  same jobs as in the app.
- **Will sound different:** Distance and Variation follow the same ideas and controls, but the
  processing is our own.
- **Not included:** Variation's Melodic mode and Humanize option, and the metadata editor.

## License

[MIT](LICENSE). You can use, change and sell this code, including inside closed-source software,
as long as you keep the license notice with it.

The packages it installs have their own licenses, all of which allow commercial use. One to know
about is libsndfile, which soundfile uses to read and write audio files. It's under the LGPL, so
if you ship it with your own app, its license asks you to let people replace that library. The
signal processing in `dsp.py` needs only NumPy and SciPy.

This repository contains no Telescope code and no Ocular Sounds audio. Your sounds remain under
the license you bought them with. Telescope and Ocular Sounds are names of their owner.
