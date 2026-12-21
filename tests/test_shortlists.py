import shutil

import pytest

from telescope_mcp import TelescopeError, audio, library, shortlists


def boom(root):
    return next(root.glob("Base/Booms/*.wav"))


def test_save_show_and_remove_keeps_the_files(sounds):
    pick = shortlists.Pick(sound=str(boom(sounds)), note="door slam")
    made = audio.edit(str(boom(sounds)), [audio.Reverse(type="reverse")])["path"]
    saved = shortlists.change("Short film", add=[pick, shortlists.Pick(sound=made)])
    assert saved["added"] == 2
    again = shortlists.change("short film", add=[shortlists.Pick(sound=str(boom(sounds)))])
    assert again["already_there"] == 1 and again["picks"] == 2

    assert shortlists.show() == {"projects": [{"name": "Short film", "picks": 2}]}
    first, second = shortlists.show("SHORT FILM")["picks"]
    assert first["title"] == "Abyss" and first["note"] == "door slam"
    assert second["path"] == made and second["file_available"] and "status" not in second

    result = shortlists.change("Short film", remove=[first["pick"], 999])
    assert result["removed"] == 1 and result["not_found"] == [999]
    assert shortlists.change("Short film", delete_project=True)["picks_dropped"] == 1
    assert boom(sounds).is_file()
    with pytest.raises(TelescopeError, match="no project"):
        shortlists.show("Short film")


def test_moved_file_is_relinked_and_missing_one_reported(sounds):
    old = boom(sounds)
    shortlists.change("p", add=[shortlists.Pick(sound=str(old))])
    new = sounds / "Elsewhere" / old.name
    new.parent.mkdir()
    shutil.move(old, new)
    assert not shortlists.show("p")["picks"][0]["file_available"]
    library.index_library()
    item = shortlists.show("p")["picks"][0]
    assert item["path"] == str(new) and item["file_available"] and "moved" in item["status"]
    assert "status" not in shortlists.show("p")["picks"][0]


def test_a_bad_sound_changes_nothing(sounds):
    with pytest.raises(TelescopeError):
        shortlists.change(
            "p", add=[shortlists.Pick(sound=str(boom(sounds))), shortlists.Pick(sound=999)]
        )
    assert shortlists.show() == {"projects": []}
