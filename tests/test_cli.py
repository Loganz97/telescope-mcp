import io
import json
import sys

import pytest

from telescope_mcp.cli import main


def run(monkeypatch, capsys, *args, stdin=""):
    monkeypatch.setattr(sys, "argv", ["telescope-mcp", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    main()
    return capsys.readouterr().out


def test_any_tool_can_be_called_from_a_shell(sounds, monkeypatch, capsys):
    assert "edit_sound:" in run(monkeypatch, capsys, "tools")
    assert "operations" in run(monkeypatch, capsys, "tools", "edit_sound")
    found = json.loads(run(monkeypatch, capsys, "call", "search_sounds", '{"query": "boom"}'))
    options = {"sound": found["results"][0]["id"], "operations": [{"type": "reverse"}]}
    edited = run(monkeypatch, capsys, "call", "edit_sound", "-", stdin=json.dumps(options))
    assert json.loads(edited)["seconds"] == 1.0


@pytest.mark.parametrize("args", [("get_sound", '{"sound_id": 999}'), ("nope",), ("x", "{bad")])
def test_failures_exit_with_a_message(sounds, monkeypatch, capsys, args):
    with pytest.raises(SystemExit) as stopped:
        run(monkeypatch, capsys, "call", *args)
    assert isinstance(stopped.value.code, str)
