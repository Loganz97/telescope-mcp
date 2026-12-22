import json
import re
import sys
import types

import numpy as np
import pytest
from conftest import tone, write_wav
from test_cli import run
from test_server import call, data

from telescope_mcp import library, soundmap


def clusters(groups=12, each=25):
    """Unit vectors in tight bunches, with more bunches than two components can separate."""
    rng = np.random.default_rng(3)
    centers = np.repeat(rng.normal(size=(groups, 512)), each, axis=0)
    vectors = centers + rng.normal(scale=1.0, size=centers.shape)
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def measured(monkeypatch):
    """Stand in for vectors.load_vectors, giving every indexed sound a vector."""

    def load_vectors():
        with library.connect() as db:
            ids = [row[0] for row in db.execute("SELECT id FROM sounds ORDER BY id")]
        return ids, clusters(1, len(ids))

    module = types.ModuleType("telescope_mcp.vectors")
    module.load_vectors = load_vectors
    monkeypatch.setitem(sys.modules, "telescope_mcp.vectors", module)
    monkeypatch.setattr("telescope_mcp.vectors", module, raising=False)


def kept_neighbors(vectors, points):
    real, _ = soundmap.nearest(vectors, 10)
    shown, _ = soundmap.nearest(np.asarray(points, dtype=np.float32), 30)
    return np.mean([len({*a} & {*b}) / 10 for a, b in zip(real, shown, strict=True)])


def test_the_same_sounds_always_make_the_same_map_and_keep_their_neighbors():
    vectors = clusters(30, 30)
    points = soundmap.layout(vectors)
    assert np.array_equal(points, soundmap.layout(vectors))
    plain = kept_neighbors(vectors, soundmap.principal_components(vectors, 2))
    assert kept_neighbors(vectors, points) > plain + 0.2


@pytest.mark.parametrize("total", [1, 2, 3, 5, 40])
def test_tiny_and_identical_sets_still_get_a_map(total):
    for vectors in (clusters(1, total), np.full((total, 512), 512**-0.5, dtype=np.float32)):
        assert np.isfinite(soundmap.layout(vectors)).all()
        broad, fine = soundmap.group(vectors)
        assert len(broad) == len(fine) == total


def test_groups_are_named_only_with_words_most_of_the_library_lacks():
    sounds = [{"keywords": f"Stock, Rain, take {i}"} for i in range(6)]
    sounds += [{"keywords": f"Stock, only {i}"} for i in range(6)]
    first, second = soundmap.name_groups(sounds, np.repeat([0, 1], 6))
    assert first == {"name": "Rain", "sounds": 6, "sounds_with_the_word": 6}
    assert second["name"] == ""


def test_untrusted_names_stay_inside_the_data(tmp_path, measured):
    folder = (tmp_path / "Odd #1 100% & co").resolve()
    nasty = "</script><script>alert(1)</script><!-- \u2028"
    escaped = nasty.replace("<", "&lt;")
    write_wav(folder / "it's #7.wav", tone(0.1), tracktitle=escaped, keywords=escaped)
    write_wav(folder / "plain.wav", tone(0.1))
    library.index_library(str(folder))
    result = soundmap.show(open_page=False)
    with open(result["path"], encoding="utf-8") as file:
        page = file.read()
    assert page.count("</script>") == 2 and "alert(1)" in page and "<!--" not in page
    held = json.loads(re.search(r'type="application/json">(.*?)</script>', page, re.DOTALL)[1])
    assert any("</script>" in title for title in held["title"])
    assert held["home"]["names"][0].endswith("Odd%20%231%20100%25%20%26%20co/")


def test_the_tool_and_command_return_the_page_and_its_groups(sounds, measured, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(soundmap, "_open", opened.append)
    _, (result,) = call(("show_sound_map", {"look": "desk"}))
    shown = data(result)
    assert shown["sounds_on_map"] == 5 == sum(group["sounds"] for group in shown["groups"])
    assert [str(path) for path in opened] == [shown["path"]]
    printed = json.loads(run(monkeypatch, capsys, "map", "--look", "pads", "--no-open"))
    assert printed["path"] == shown["path"] and len(opened) == 1


def test_without_vectors_it_says_how_to_get_a_map(sounds, monkeypatch):
    monkeypatch.setattr(soundmap, "_measured", lambda: ([], np.zeros((0, 512), np.float32)))
    monkeypatch.setattr(soundmap, "_open", lambda path: pytest.fail("nothing to open"))
    result = soundmap.show()
    assert result["sounds_on_map"] == 0 and "search by sound" in result["message"]
