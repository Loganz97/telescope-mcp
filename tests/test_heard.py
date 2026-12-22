import shutil

import numpy as np
from conftest import RATE, tone, write_wav

from telescope_mcp import heard, library, similar, tools_listen
from telescope_mcp.heard import Note


def ids(result):
    return [item["id"] for item in result["results"]]


def hear(sound, description, *tags):
    tools_listen.listen_to_sound(sound)
    return heard.save([Note(sound=sound, description=description, tags=list(tags))])


def test_a_note_makes_a_sound_findable(sounds):
    boom = library.search("abyss")["results"][0]["id"]
    assert not library.search("dragon")["results"]
    refused = heard.save([Note(sound=boom, description="A dragon", tags=["dragon"])])
    assert refused["saved"] == 0 and "listen_to_sound" in refused["refused"][0]["reason"]

    assert hear(boom, "A dragon breathing out slowly.", "Creature", "creature", "hot, airy")[
        "saved"
    ]
    found = library.search("dragons breath")
    assert ids(found) == [boom]
    assert found["results"][0]["heard"]["tags"] == "creature, hot airy"
    assert ids(library.search("creature", field="heard")) == [boom]
    assert ids(library.search("dragon breathing", match="contains")) == [boom]
    assert not library.search("dragon", field="keywords")["results"]
    assert "creature" in library.search("creatur", field="heard")["results"][0]["heard"]["tags"]
    assert ids(library.search("deep boom")) == [boom]
    assert boom not in ids(library.search("", exclude="dragon"))
    assert library.get_sound(boom)["heard"]["description"].startswith("A dragon")

    heard.save([Note(sound=boom, description="A slow engine.", tags=["engine"])])
    assert not library.search("dragon")["results"] and ids(library.search("engine")) == [boom]
    assert heard.save([Note(sound=boom, description="")])["deleted"] == 1
    assert not library.search("engine")["results"]


def test_notes_survive_a_move_and_a_new_index(sounds, tmp_path):
    boom = library.search("abyss")["results"][0]["id"]
    hear(boom, "A dragon breathing out.", "dragon")
    moved = tmp_path / "Moved"
    shutil.move(sounds, moved)
    for file in (tmp_path / "home").glob("index.db*"):
        file.unlink()
    library.index_library(str(moved))
    assert library.search("dragon")["results"][0]["title"] == "Abyss"


def test_one_note_covers_numbered_takes(sounds):
    before = heard.undescribed()
    assert before["not_described_yet"] == 3 and before["described"] == 0
    step = library.search("walk wood")["results"][0]
    hear(step["other_takes"][0]["id"], "A hollow knock.", "hollow")
    after = heard.undescribed()
    assert after["not_described_yet"] == 2 and after["described"] == 1
    assert "Walk Wood 01" not in [item["title"] for item in after["next"]]
    assert library.search("walk wood")["results"][0]["heard"]["tags"] == "hollow"


def test_shared_notes_bring_similar_sounds_closer(tmp_path):
    root = tmp_path / "Tones"
    noise = np.random.default_rng(1).normal(0, 0.1, (2, RATE)).astype(np.float32)
    write_wav(root / "ref.wav", tone(1, 400))
    write_wav(root / "near.wav", tone(1, 420))
    write_wav(root / "alike.wav", tone(1, 480))
    write_wav(root / "noise.wav", noise)
    library.index_library(str(root))
    sound = {item["title"]: item["id"] for item in library.search("")["results"]}
    order = [item["title"] for item in similar.find_similar(sound["ref"])["results"]]
    assert order[0] == "near"
    hear(sound["ref"], "A horn.", "ship horn", "lonely")
    hear(sound["alike"], "A horn.", "horn", "lonely")
    first = similar.find_similar(sound["ref"])["results"][0]
    assert first["title"] == "alike" and "heard in both: horn, lonely" in first["why"]
