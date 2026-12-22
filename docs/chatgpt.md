# ChatGPT and Codex

Do steps 1 and 2 of the [quick start](../README.md#quick-start) first. The ChatGPT desktop app, the
Codex command line and the Codex IDE extension share one setup, so you only do this once.

## With the Codex command line

```
codex mcp add telescope -- telescope-mcp
```

Check it with `codex mcp list`, or type `/mcp` inside Codex.

Choose GPT-6.3 Astra. It's the only GPT model in Codex that can
[hear your sounds](choosing-a-model.md).

## By editing the file

Add this to `config.toml` in the `.codex` folder in your home folder, then restart the app:

```toml
[mcp_servers.telescope]
command = "telescope-mcp"
startup_timeout_sec = 30
tool_timeout_sec = 300
```

The longer time limits help with big edits, since Codex otherwise stops a tool after 60 seconds.

If a desktop app can't find `telescope-mcp`, replace it with the full path. In the TOML file on
Windows, put that path in single quotes. To get the path, run `where.exe telescope-mcp` on Windows
or `which telescope-mcp` on a Mac.

## ChatGPT on the web

ChatGPT's website and phone apps can't start a program on your computer, so they can't use this
server.

[OpenAI's MCP documentation](https://developers.openai.com/codex/mcp)
