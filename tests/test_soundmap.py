import json
import re
from pathlib import Path

import numpy as np
import pytest
from conftest import tone, write_wav
from test_cli import run
from test_server import call, data

from telescope_mcp import TelescopeError, library, sound_model, soundmap
from telescope_mcp import vectors as vectors_store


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

    monkeypatch.setattr(vectors_store, "load_vectors", load_vectors)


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


def test_new_sounds_leave_the_rest_of_the_map_where_it_was(tmp_path):
    vectors = clusters(12, 30)
    is_new = np.arange(len(vectors)) % 9 == 0
    before = np.full((len(vectors), 2), np.nan)
    before[~is_new] = soundmap.layout(vectors[~is_new])
    after = soundmap.layout(vectors, before)
    moved = np.linalg.norm(after - before, axis=1)[~is_new]
    assert np.quantile(moved, 0.9) < 0.05 * np.ptp(before[~is_new], axis=0).max()
    assert kept_neighbors(vectors, after) > kept_neighbors(vectors, soundmap.layout(vectors)) - 0.05
    assert np.array_equal(
        soundmap.layout(vectors[~is_new], before[~is_new]), before[~is_new].astype(np.float32)
    )


def test_places_survive_a_new_index_and_a_moved_folder(tmp_path, measured):
    folder = tmp_path / "Sounds"
    for number in range(12):
        write_wav(folder / f"{number}.wav", tone(0.1 + number / 100))
    library.index_library(str(folder))
    soundmap.show(open_page=False)
    first = soundmap.load_places()
    folder.rename(tmp_path / "Moved")
    library.index_library(remove_folder=str(folder))
    library.index_library(str(tmp_path / "Moved"))
    soundmap.show(open_page=False)
    assert len(first) == 12 and soundmap.load_places() == first


@pytest.mark.parametrize(
    "damage",
    [
        "", "[]", '{"places": 3}', '{"places": [["a.wav", 1]]}', '{"places": [[[], 1, "m", 0, 1, 1, 1]]}',
        '{"places": [["a.wav", 1, "m", 0, NaN, 1, 1]]}', '{"places": [["a.wav", 1, "m", 0, 1, 1, 99]]}',
        '{"places": [["a.wav", 1, "m", 0, "x", 1, 1]]}',
    ],
)  # fmt: skip
def test_a_damaged_places_file_means_a_fresh_map(sounds, measured, damage):
    soundmap.show(open_page=False)
    fresh = soundmap.load_places()
    soundmap._places_file().write_text(damage, encoding="utf-8")
    assert soundmap.load_places() == {}
    soundmap.show(open_page=False)
    assert soundmap.load_places() == fresh


def test_groups_keep_their_color_unless_a_neighbor_has_it():
    points = np.repeat(np.arange(4.0), 30)[:, None] * [100, 0] + clusters(1, 120)[:, :2]
    member = np.repeat(np.arange(4), 30)
    assert soundmap.color_groups(points, member, [5] * 30 + [2] * 90) == [5, 2, 2, 2]
    together = soundmap.color_groups(clusters(1, 120)[:, :2], member, [5] * 120)
    assert together[0] == 5 and len(set(together)) == 4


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
    monkeypatch.setattr(soundmap, "_open", lambda path: pytest.fail("nothing to open"))
    with pytest.raises(TelescopeError, match="setup-sound"):
        soundmap.show()
    monkeypatch.setattr(sound_model, "require", lambda: None)
    result = soundmap.show()
    assert result["sounds_on_map"] == 0 and "library_overview" in result["message"]


def test_removing_search_by_sound_removes_the_map(sounds, measured):
    made = Path(soundmap.show(open_page=False)["path"])
    places = made.with_name("sound-map-places.json")
    assert made.is_file() and places.is_file()
    sound_model.remove()
    assert not made.exists() and not places.exists()
