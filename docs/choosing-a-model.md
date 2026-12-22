# Choosing a model

Every assistant can search your sounds by their tags and measurements. For the best results, use one
that can also hear them.

| App | Model | Can it hear your sounds? |
| --- | --- | --- |
| Codex | GPT-6.3 Astra | Yes. OpenAI's other Codex models can't. |
| Gemini CLI | Gemini 3.8 Flash | Yes |
| Antigravity CLI | Any Gemini model | Not directly. The app drops audio sent by tools ([bug report](https://github.com/google-antigravity/antigravity-cli/issues/1320)), but it may be able to open the saved clip. |
| Claude | Any | No. Claude models don't take audio. |
| Grok | Any | No. Its chat models don't take audio. |

The app matters as much as the model, because some apps don't pass audio on.

## Which models take audio and video natively

| Model | Images | Audio | Video |
| --- | --- | --- | --- |
| Gemini 4 Neon and Helium | Yes | Yes | Yes |
| Gemini 3.8 Flash | Yes | Yes | Yes |
| GPT-6.3 Astra | Yes | Yes | No |
| Claude (all current models) | Yes | No | No |
| Grok (current chat models) | Yes | No | No |

**Claude and Grok can't hear or watch anything.** They can still search, edit, layer and export with
every other tool, but they work from tags and measurements and can't check a result by ear. Turn
listening off if you use one of them.

Both tables come from each company's documentation and code in December 2026. We haven't tested
every combination, and models and apps change often.

A model that can hear checks its own work: it listens to what it makes, compares it with what you
asked for and tries again if something's off. Ask for it directly if you like: "Layer these, listen
to the result and fix anything that sounds wrong."

## Before you let a model listen

Listening is on from the start. When a model uses it, short clips of your sounds go to the company
that runs your assistant. Everything else the server sends is text.

- **Check your sounds' license.** [Ocular Sounds' license](https://ocularsounds.com/pages/license-agreements)
  doesn't allow its sounds to be used to train, test or evaluate AI models.
- **Turn off model training** in your assistant's privacy settings. If you can't, turn listening
  off.
- **Turn listening off for models that can't hear.** Audio sent to the wrong model has stopped some
  Codex chats from working ([bug report](https://github.com/openai/codex/issues/62212)).

To turn it off, set `TELESCOPE_MCP_LISTEN` to `off` when you add the server:

```
codex mcp add telescope --env TELESCOPE_MCP_LISTEN=off -- telescope-mcp
gemini mcp add --scope user -e TELESCOPE_MCP_LISTEN=off telescope telescope-mcp
```

If you've already added the server, remove it first with `codex mcp remove telescope` or
`gemini mcp remove --scope user telescope`.

## What a model hears

The server sends up to 30 seconds at a time, as 16-bit audio at 24 kHz. Your files aren't changed.
It keeps a copy of each clip for a day or so in `.telescope-mcp/clips` in your home folder, for apps
that can open a file but can't take audio from a tool.
Google says Gemini reduces audio further and mixes it to mono, so don't rely on it to judge stereo
width or fine high-frequency detail. Models can also mishear sound effects, so listen before you
choose.

## Models that watch video

Gemini models can take video as well as audio. If you're
[lining sounds up with a video](user-guide.md#spot-sounds-to-your-videos-timeline), give Gemini the
video in your chat and ask it to list the moments that need sound. Check the times it gives you
before you export. This server doesn't open or send video.
