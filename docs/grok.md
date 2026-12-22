# Grok

Do steps 1 and 2 of the [quick start](../README.md#quick-start) first.

## Grok Build

```
grok mcp add telescope -- telescope-mcp
```

Check that it connects with `grok mcp doctor telescope`, or type `/mcps` inside Grok.

You can also add it by hand to `config.toml` in the `.grok` folder in your home folder:

```toml
[mcp_servers.telescope]
command = "telescope-mcp"
```

Grok also loads servers set up for Claude Code, so if you've already added Telescope there, Grok
may have it. Run `grok inspect` to see.

## What Grok can't do

Grok's chat models take text and images, but no audio or video. Grok can find, edit and layer your sounds using
their tags and measurements, but it can't hear them or check a result by ear, so listen to each one
yourself. For an assistant that can hear, see [Choosing a model](choosing-a-model.md), which also
shows how to turn listening off.

## Grok on the web

Grok's website and phone apps can't start a program on your computer, so they can't use this
server.

[xAI's MCP documentation](https://docs.x.ai/build/features/mcp-servers)
