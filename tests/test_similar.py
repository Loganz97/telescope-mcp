import numpy as np
import pytest
from conftest import RATE, tone, write_wav

from telescope_mcp import TelescopeError, library, similar


def burst(frequency, seconds=0.5):
    """A hit that dies away."""
    audio = tone(seconds, frequency, 0.5)
    return audio * np.exp(-np.arange(audio.shape[1]) / (RATE * seconds / 5)).astype(np.float32)


@pytest.fixture
def hits(tmp_path):
    root = (tmp_path / "Hits").resolve()
    for name, audio in (
        ("Ref 01", burst(2000)),
        ("Ref 02", burst(2000)),
        ("Twin", burst(2100)),
        ("Low", burst(300)),
        ("Drone", tone(4, 2000)),
    ):
        write_wav(
            root / f"{name}.wav", audio, tracktitle=name, category="OBJECTS", keywords="Hit, Metal"
        )
    library.index_library(str(root))
    return root


def titles(result):
    return [item["title"] for item in result["results"]]


def test_closest_first_without_own_takes(hits):
    result = similar.find_similar(str(hits / "Ref 01.wav"), match_on="sound_only")
    assert titles(result)[0] == "Twin"
    assert "Ref 02" not in titles(result)
    assert result["not_measured_yet"] == 0
    assert any("similar" in reason for reason in result["results"][0]["why"])
    with_takes = similar.find_similar(str(hits / "Ref 01.wav"), include_takes=True)
    assert titles(with_takes)[0] == "Ref 02"


def test_steering_is_relative_to_the_reference(hits):
    reference = str(hits / "Ref 01.wav")
    darker = similar.find_similar(reference, steer=["darker"])
    assert titles(darker) == ["Low"]
    assert darker["results"][0]["why"][0].startswith("darker: 300 Hz against 2,000 Hz")
    assert titles(similar.find_similar(reference, steer=["longer"])) == ["Drone"]
    nothing = similar.find_similar(reference, steer=["brighter"])
    assert not nothing["results"] and "brighter" in nothing["notes"][0]
    with pytest.raises(TelescopeError, match="darker or brighter"):
        similar.find_similar(reference, steer=["darker", "brighter"])


def test_partial_scan_says_so_and_continues(hits, monkeypatch):
    monkeypatch.setattr(similar, "SCAN_SECONDS", 0)
    partial = similar.find_similar(str(hits / "Ref 01.wav"))
    assert partial["not_measured_yet"] == 3
    assert partial["notes"][0].startswith("Partial scan")
    monkeypatch.setattr(similar, "SCAN_SECONDS", 30)
    assert similar.find_similar(str(hits / "Ref 01.wav"))["not_measured_yet"] == 0


def test_changed_and_deleted_files_do_not_linger(hits):
    reference = str(hits / "Ref 01.wav")
    similar.find_similar(reference)
    write_wav(hits / "Low.wav", burst(2000), tracktitle="Low", category="OBJECTS")
    (hits / "Twin.wav").unlink()
    result = similar.find_similar(reference, match_on="sound_only")
    assert titles(result)[0] == "Low" and "Twin" not in titles(result)
    library.index_library()
    similar.find_similar(reference)
    with similar._store() as db:
        stored = [row[0] for row in db.execute("SELECT path FROM features")]
    assert str(hits / "Twin.wav") not in stored


def test_silent_reference_is_an_error(tmp_path):
    root = (tmp_path / "Quiet").resolve()
    write_wav(root / "Nothing.wav", np.zeros((1, RATE), np.float32))
    library.index_library(str(root))
    with pytest.raises(TelescopeError, match="silent"):
        similar.find_similar(str(root / "Nothing.wav"))
