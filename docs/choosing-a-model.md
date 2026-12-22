# Choosing a model

Every assistant can search your sounds by their tags and measurements. For the best results, use one
that can also hear them.

| App | Model | Can it hear your sounds? |
| --- | --- | --- |
| Codex | GPT-6.3 Astra | Yes. OpenAI's other Codex models can't. |
| Gemini CLI | Gemini 3.8 Flash | Yes |
| Antigravity CLI | Any Gemini model | Not yet. The app drops audio sent by tools ([bug report](https://github.com/google-antigravity/antigravity-cli/issues/1320)). |
| Claude | Any | No. Claude models don't take audio. |
| Grok | Any | No. Its chat models don't take audio. |

This comes from each company's documentation and code in December 2026. We haven't tested every
combination, and apps change often.

## Turn on listening

Listening is off until you turn it on, because it sends short clips of your sounds to the company
that runs your assistant. Everything else sends only text.

**Codex**

```
codex mcp add telescope --env TELESCOPE_MCP_LISTEN=on -- telescope-mcp
```

**Gemini CLI**

```
gemini mcp add --scope user -e TELESCOPE_MCP_LISTEN=on telescope telescope-mcp
```

If you've already added the server, remove it first with `codex mcp remove telescope` or
`gemini mcp remove --scope user telescope`. Then start a new chat and ask: "Find three deep booms,
listen to them and tell me which has the cleanest tail."

**Before you turn it on:**

- **Check your sounds' license.** [Ocular Sounds' license](https://ocularsounds.com/pages/license-agreements)
  doesn't allow its sounds to be used to train, test or evaluate AI models.
- **Turn off model training** in your assistant's privacy settings. If you can't, leave listening
  off.
- **Pick a model that can hear.** Leave listening off for any other model. In Codex, audio sent to
  the wrong model can stop a chat from working ([bug report](https://github.com/openai/codex/issues/62212)).

## What a model hears

The server sends up to 30 seconds at a time, as 16-bit audio at 24 kHz. Your files aren't changed.
Google says Gemini reduces audio further and mixes it to mono, so don't rely on it to judge stereo
width or fine high-frequency detail. Models can also mishear sound effects, so listen before you
choose.

## Models that watch video

Gemini models can take video as well as audio. If you're
[lining sounds up with a video](user-guide.md#spot-sounds-to-your-videos-timeline), give Gemini the
video in your chat and ask it to list the moments that need sound. Check the times it gives you
before you export. This server doesn't open or send video.
