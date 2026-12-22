# Google Gemini

Do steps 1 and 2 of the [quick start](../README.md#quick-start) first. Google has two command-line
tools, and the one you need depends on your account.

## Antigravity CLI

Use this with a free, Google AI Pro or Google AI Ultra account.

```
agy mcp add telescope telescope-mcp
```

Check it with `agy mcp list`, or type `/mcp` inside Antigravity. The setup is saved in
`mcp_config.json`, in the `.gemini/config` folder in your home folder.

## Gemini CLI

Use this if your organization has Gemini Code Assist Standard or Enterprise. Personal accounts
moved to Antigravity CLI in June 2026.

```
gemini mcp add --scope user telescope telescope-mcp
```

Check it with `gemini mcp list`. Gemini can also hear your sounds here.
[Turn that on](choosing-a-model.md) if you'd like it to.

## The Gemini app and website

They can't start a program on your computer, so they can't use this server.

Google's documentation: [Antigravity MCP](https://antigravity.google/docs/mcp) and
[Gemini CLI MCP](https://geminicli.com/docs/tools/mcp-server/)
