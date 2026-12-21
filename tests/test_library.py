import sqlite3

import pytest
from conftest import write_wav

from telescope_mcp import TelescopeError, config, library


def titles(**kwargs):
    return [item["title"] for item in library.search(**kwargs)["results"]]


def test_metadata_comes_from_ixml_and_falls_back_to_the_file_name(sounds):
    found = library.search("abyss")["results"][0]
    assert (found["category"], found["library"]) == ("DESIGNED-BOOM", "Base")
    assert found["folder"] == "Base/Booms"
    assert found["seconds"] == 1.0
    forest = library.search("deep woods", max_seconds=5)["results"][0]
    assert (forest["title"], forest["vendor_category"]) == ("Deep Woods", "FOREST")


def test_words_match_in_any_order_with_endings_and_typos(sounds):
    assert titles(query="a boom that is deep") == ["Abyss"]
    assert titles(query="footsteps walks") == ["Walk Wood 01"]
    fixed = library.search("impcat")
    assert fixed["results"][0]["title"] == "Abyss"
    assert "impact" in fixed["notes"][0]


def test_partial_matches_are_labeled(sounds):
    result = library.search("boom zebra")
    assert result["results"][0]["title"] == "Abyss"
    assert any("zebra" in note for note in result["notes"])
    assert library.search("zebra")["results"] == []


def test_short_words_match_exactly(sounds):
    for key in "CD":
        write_wav(sounds / "Piano" / key / f"MUSC_PING-Piano {key} Cinematic_Maker_Felt.wav")
    library.index_library()
    assert titles(query="piano C") == ["Piano C Cinematic"]


def test_takes_are_grouped(sounds):
    item = library.search("walk")["results"][0]
    assert item["take_count"] == 3
    assert len(library.search("walk", group_takes=False)["results"]) == 3


def test_filters(sounds):
    assert titles(folder="Steps/High Heels") == ["Walk Wood 01"]
    assert titles(folder="steps\\high heels") == ["Walk Wood 01"]
    assert titles(category="boom") == ["Abyss"]
    assert titles(min_seconds=2) == ["Deep Woods"]
    assert titles(query="deep", exclude="boom") == ["Deep Woods"]
    assert titles(query="Walk", match="starts_with", field="title") == ["Walk Wood 01"]
    assert titles(query="100%", match="contains") == []


@pytest.mark.parametrize("query", ['"', "boom AND", "title:x", "NEAR(", "*", "a'b", "-boom"])
def test_odd_queries_never_break_the_search(sounds, query):
    try:
        library.search(query)
    except TelescopeError:
        pass


def test_rescan_tracks_changes_and_keeps_ids(sounds):
    before = library.search("abyss")["results"][0]["id"]
    (sounds / "Steps" / "AMBForst_FOREST-Deep Woods_Maker_Steps.wav").unlink()
    write_wav(sounds / "New" / "WHSH_WHOOSH-Fast_Maker_New.wav")
    (sounds / "New" / "broken.wav").write_bytes(b"RIFF nonsense")
    scan = library.index_library()["scanned"][0]
    assert (scan["added"], scan["removed"], scan["unreadable_count"]) == (1, 1, 1)
    assert library.search("abyss")["results"][0]["id"] == before
    assert titles(query="forest") == []


def test_offline_drive_keeps_its_sounds(sounds):
    sounds.rename(sounds.with_name("Unplugged"))
    assert library.index_library()["offline_folders"] == [str(sounds)]
    found = library.search("abyss")["results"][0]
    with pytest.raises(TelescopeError, match="missing"):
        library.resolve(found["id"])


def test_adding_a_parent_folder_does_not_duplicate(sounds):
    before = library.status()["total_sounds"]
    result = library.index_library(str(sounds.parent))
    assert result["total_sounds"] == before
    assert len(library.status()["folders"]) == 1


def test_remove_folder(sounds):
    library.index_library(remove_folder=str(sounds))
    assert library.status()["total_sounds"] == 0
    assert any(sounds.rglob("*.wav"))


def test_only_known_files_can_be_opened(sounds, tmp_path):
    outside = write_wav(tmp_path / "private.wav")
    with pytest.raises(TelescopeError, match="isn't in the index"):
        library.resolve(str(outside))


def test_reads_telescope_settings_without_writing(sounds, tmp_path):
    app = tmp_path / "appdata"
    (app / "AudioFolderManager").mkdir(parents=True)
    (app / "Telescope").mkdir()
    boom = next(sounds.rglob("*Abyss*"))
    (app / "AudioFolderManager" / "folders.xml").write_text(
        f'<Folders><Folder path="{sounds}"/></Folders>', encoding="utf-8"
    )
    (app / "AudioFolderManager" / "collections.xml").write_text(
        f'<Collections><Collection name="Favorites"><File path="{boom}"/></Collection>'
        "</Collections>",
        encoding="utf-8",
    )
    database = app / "Telescope" / "metadata_cache.db"
    db = sqlite3.connect(database)
    db.execute("CREATE TABLE audio_files (folder_path TEXT)")
    db.execute("INSERT INTO audio_files VALUES (?)", [str(sounds / "Steps")])
    db.commit()
    db.close()
    before = database.read_bytes()
    assert config.telescope_folders() == [sounds]
    assert len(library.status()["telescope_collections"]["Favorites"]) == 1
    assert database.read_bytes() == before
