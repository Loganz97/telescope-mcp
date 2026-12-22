# Claude

Do steps 1 and 2 of the [quick start](../README.md#quick-start) first.

## Claude Code

```
claude mcp add telescope --scope user -- telescope-mcp
```

Check it with `claude mcp list`, or type `/mcp` inside Claude Code.

## Claude Desktop

1. Open **Settings**, then **Developer**, and choose **Edit Config**.
2. Add `telescope` to the file:

   ```json
   {
     "mcpServers": {
       "telescope": {
         "command": "telescope-mcp"
       }
     }
   }
   ```

3. Quit Claude Desktop completely and open it again.

If the app can't find `telescope-mcp`, replace it with the full path. To get the path, run
`where.exe telescope-mcp` on Windows or `which telescope-mcp` on a Mac. In this file, write each
backslash in a Windows path twice, as in `C:\\Users\\you\\.local\\bin\\telescope-mcp.exe`.

## What Claude can't do

Claude models take text and images, but no audio or video. Claude can find, edit and layer your sounds using
their tags and measurements, but it can't hear them or check a result by ear, so listen to each one
yourself. For an assistant that can hear, see [Choosing a model](choosing-a-model.md), which also
shows how to turn listening off.

## Claude on the web

Claude's website and phone apps can't start a program on your computer, so they can't use this
server.

[Anthropic's guide to local MCP servers](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop)
