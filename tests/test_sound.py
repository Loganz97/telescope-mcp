"""Search by sound, with a fake model that hears only which mel bands are loud."""

import functools
import hashlib
import http.server
import shutil
import threading
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import soundfile
from conftest import tone, write_wav

from telescope_mcp import TelescopeError, library, similar, sound_model, vectors

LOW, HIGH = 120, 6000


def bands(levels):
    out = np.full((len(levels), vectors.SIZE), 0.0, np.float32)
    out[:, : vectors.MELS] = levels
    return out


def fake_audio(windows):
    return bands(np.maximum(0, windows[:, 0].max(axis=1) + 20) + 1e-3)


def fake_text(texts):
    """Knows two words. Anything else points away from every sound."""
    rows = []
    for text in texts:
        found = [hz for word, hz in (("growl", LOW), ("whistle", HIGH)) if word in text]
        row = np.zeros(vectors.SIZE, np.float32)
        row[-1] = 0 if found else 1
        for hz in found:
            wave = tone(10, hz, channels=1)[0]
            row += _unit(fake_audio(vectors.log_mel(wave)[None, None]))[0]
        rows.append(row)
    return np.stack(rows)


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(sound_model, "packages_installed", lambda: True)
    monkeypatch.setattr(sound_model, "downloaded", lambda: True)
    monkeypatch.setattr(vectors, "encode_audio", fake_audio)
    monkeypatch.setattr(vectors, "encode_text", fake_text)
    yield
    vectors.release()


@pytest.fixture
def tones(tmp_path):
    root = (tmp_path / "Tones").resolve()
    for folder, name, hz, keywords in (
        ("Low", "Engine", LOW, "Growl, Motor"),
        ("Low", "Beast 01", LOW, "Creature"),
        ("Low", "Beast 02", LOW, "Creature"),
        ("High", "Kettle", HIGH, "Steam"),
        ("High", "Bird", HIGH, "Animal"),
    ):
        write_wav(root / folder / f"{name}.wav", tone(1, hz), tracktitle=name, keywords=keywords)
    library.index_library(str(root))
    return root


def titles(result):
    return [item["title"] for item in result["results"]]


@pytest.mark.parametrize(
    ("rate", "seconds", "expected"),
    [
        (48000, 0.7, [[[9.72, -8.32, -37.72], [-78.04, -53.08, -100]]]),
        (
            44100,
            26,
            [
                [[9.67, -8.31, -37.73], [-80.74, -55.61, -78.74]],
                [[-22.86, -7.51, -33.98], [-78.70, -55.73, -79.67]],
                [[-21.68, -12.44, -19.51], [-81.65, -57.56, -13.26]],
            ],
        ),
    ],
)
def test_front_end_matches_the_reference(tmp_path, rate, seconds, expected):
    """The expected levels come from a port that was checked against the model's own front end."""
    t = np.arange(round(seconds * rate)) / rate
    sweep = 0.4 * np.sin(2 * np.pi * (200 * t + 3000 / seconds * t * t))
    wave = np.stack([sweep, 0.2 * np.sin(2 * np.pi * 900 * t)]) * np.exp(-t / seconds)
    path = tmp_path / "sweep.wav"
    soundfile.write(path, wave.T, rate, subtype="PCM_24")
    levels = vectors.features(path)
    assert levels.shape == (len(expected), 1, 1001, 64)
    picked = levels[:, 0][:, [0, 300]][:, :, [2, 20, 45]]
    assert np.allclose(picked, expected, atol=0.2)


def test_nothing_changes_without_the_model(tones):
    result = library.search("growl")
    assert titles(result) == ["Engine"] and not result["notes"] and not result["more"]
    assert "matched_by_sound_only" not in result and "search_by_sound" not in library.status()
    assert not any("sound match" in why for why in similar.find_similar(1)["results"][0]["why"])
    ids, matrix = vectors.load_vectors()
    assert ids == [] and matrix.shape == (0, 512)
    with pytest.raises(TelescopeError, match="setup-sound"):
        vectors.index()


def test_indexing_stops_resumes_and_survives_bad_files(tones, model, monkeypatch):
    write_wav(tones / "Bad" / "Silent.wav", tone(1, level=0))
    broken = write_wav(tones / "Bad" / "Broken.wav")
    library.index_library()
    broken.write_bytes(b"x" * broken.stat().st_size)
    first = vectors.index(seconds=0)
    assert first["indexed_by_sound"] + first["unreadable_or_silent"] == 1
    assert first["not_indexed_yet"] == 6 and "Call again" in first["notes"][0]
    for _ in range(4):  # one take of each sound comes before any second take
        vectors.index(seconds=0)
    assert ("Beast 02.wav", (tones / "Low" / "Beast 02.wav").stat().st_size) not in vectors.stored()
    last = vectors.index(seconds=None)
    assert last == {
        "indexed_by_sound": 5, "not_indexed_yet": 0, "unreadable_or_silent": 2, "notes": [],
    }  # fmt: skip
    monkeypatch.setattr(vectors, "encode_audio", None)  # nothing is made twice
    assert vectors.index() == last


def test_vectors_survive_a_move_and_a_new_index(tones, model, tmp_path):
    vectors.index()
    shutil.move(tones, tmp_path / "Moved")
    for file in (tmp_path / "home").glob("index.db*"):
        file.unlink()
    library.index_library(str(tmp_path / "Moved"))
    ids, matrix = vectors.load_vectors()
    assert len(ids) == 5 and matrix.shape == (5, 512) and matrix.dtype == np.float32
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1)


def test_words_are_ranked_by_sound_and_tags_together(tones, model):
    write_wav(tones / "High" / "Wrong.wav", tone(1, HIGH), tracktitle="Wrong", keywords="Growl")
    library.index_library()
    vectors.index()
    result = library.search("growl")
    # The wrongly tagged one stays in the results, below what sounds right.
    assert titles(result) == ["Engine", "Beast 01", "Wrong"]
    assert [item["matched_by"] for item in result["results"]] == ["both", "sound", "tags"]
    assert (result["matching_sounds"], result["matched_by_sound_only"]) == (2, 1)
    beast, wrong = result["results"][1:]
    assert beast["match_strength"] == "strong" and beast["take_count"] == 2
    assert "sound_match" not in wrong
    # A typo that the tag search corrects is corrected here too.
    assert titles(library.search("growll")) == ["Engine", "Beast 01", "Wrong"]


def test_partial_tag_matches_get_part_of_the_bonus(tones, model):
    write_wav(tones / "Low" / "Dog.wav", tone(1, LOW), tracktitle="Dog", keywords="Growl, Angry")
    library.index_library()
    vectors.index()
    assert titles(library.search("angry growl")) == ["Dog", "Engine", "Beast 01"]


def test_tag_matches_without_a_vector_keep_their_place(tones, model):
    vectors.index()
    with vectors._store() as db:
        db.execute("DELETE FROM vectors WHERE file_name = 'Engine.wav'")
    result = library.search("growl whistle")
    assert "Engine" in titles(result)
    assert any("1 sounds" in note for note in result["notes"])
    rows = {i: {"file_name": str(i), "size": i} for i in range(8)}
    with vectors._store() as db:
        db.execute("DELETE FROM vectors")
        for i, level in enumerate((0.9, 0.8, None, 0.6, 0.5, 0.4, None, 0.3)):
            if level is not None:
                vector = np.zeros(vectors.SIZE, np.float32)
                vector[-1], vector[0] = level, np.sqrt(1 - level**2)
                values = [str(i), i, vectors.VERSION, vector.tobytes()]
                db.execute("INSERT INTO vectors VALUES (?, ?, ?, ?)", values)
    with library.connect() as db:
        db.execute("DELETE FROM sounds")
        for i in rows:
            db.execute(
                "INSERT INTO sounds (id, path, root, folder, file_name, size) "
                "VALUES (?, ?, '', '', ?, ?)",
                [i, str(i), str(i), i],
            )
    found, _ = vectors.search("anything", rows, list(rows), dict.fromkeys(rows, 1.0))
    assert list(found) == list(rows) and found[2] is None and found[0] == pytest.approx(0.9)


def test_paging_filters_and_literal_searches(tones, model):
    vectors.index()
    pages = [library.search("growl", limit=1, offset=i, group_takes=False) for i in range(4)]
    assert [titles(page) for page in pages] == [["Engine"], ["Beast 01"], ["Beast 02"], []]
    assert [page["more"] for page in pages] == [True, True, False, False]
    assert titles(library.search("growl", exclude="creature")) == ["Engine"]
    assert titles(library.search("growl", folder="High")) == []
    for options in ({"field": "keywords"}, {"match": "contains"}, {"match": "starts_with"}):
        literal = library.search("growl", **options)
        assert titles(literal) == ["Engine"]
        assert "matched_by" not in literal["results"][0] and not literal["notes"]


def test_nonsense_finds_nothing_and_a_broken_model_leaves_the_tags(tones, model, monkeypatch):
    vectors.index()
    assert titles(library.search("qwrtzx")) == []

    def fail(texts):
        raise TelescopeError("It broke.")

    monkeypatch.setattr(vectors, "encode_text", fail)
    result = library.search("growl")
    assert titles(result) == ["Engine"] and "It broke." in result["notes"][0]


def test_similar_sounds_use_vectors_and_mix_with_the_rest(tones, model, monkeypatch):
    engine = str(tones / "Low" / "Engine.wav")
    vectors.index()
    full = similar.find_similar(engine)
    assert titles(full)[0] == "Beast 01"
    assert full["results"][0]["why"][0].startswith("sound match 1.00")
    assert not full["notes"]
    brighter = similar.find_similar(engine, steer=["brighter"])
    assert set(titles(brighter)) == {"Kettle", "Bird"}
    assert brighter["results"][0]["why"][0].startswith("brighter")
    with vectors._store() as db:
        db.execute("DELETE FROM vectors WHERE file_name LIKE 'Beast%' OR file_name = 'Bird.wav'")
    mixed = similar.find_similar(engine)
    assert titles(mixed)[0] == "Beast 01"
    assert any("placed by measurements" in why for why in mixed["results"][0]["why"])
    assert any("1 of 4 sounds" in note for note in mixed["notes"])


def test_blending_keeps_each_kind_in_its_place():
    by_measure = np.array([1.0, 2.0, 3.0, 0.5, 2.5, 4.0])
    by_sound = np.array([0.1, 0.2, 0.3, np.nan, np.nan, np.nan])
    blended = similar._blend(by_measure, by_sound)
    assert np.argsort(blended).tolist() == [3, 0, 1, 4, 2, 5]
    assert blended[4] == pytest.approx(0.25)
    assert similar._blend(by_measure, np.full(6, np.nan)) is by_measure


class Files(http.server.SimpleHTTPRequestHandler):
    """Serves files, and the rest of one when asked to resume."""

    asked: ClassVar[list] = []

    def do_GET(self):
        body = Path(self.translate_path(self.path)).read_bytes()
        start = int(self.headers.get("Range", "bytes=0-")[6:-1])
        self.asked.append((self.path, start))
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, *args):
        pass


def test_setup_resumes_checks_and_removes(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    good = {name: name.encode() * 1000 for name in ("a.onnx", "b.json")}
    for name, body in good.items():
        (source / name).write_bytes(body)
    files = {name: (len(b), hashlib.sha256(b).hexdigest()) for name, b in good.items()}
    monkeypatch.setattr(sound_model, "FILES", files)
    monkeypatch.setattr(sound_model, "packages_installed", lambda: True)
    monkeypatch.setattr(Files, "asked", [])
    handler = functools.partial(Files, directory=str(source))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(sound_model, "SOURCE", f"http://127.0.0.1:{server.server_port}/")
        sound_model.folder().mkdir(parents=True)
        (sound_model.folder() / "a.onnx.part").write_bytes(good["a.onnx"][:1500])
        (source / "b.json").write_bytes(b"x" * len(good["b.json"]))
        with pytest.raises(TelescopeError, match="checksum"):
            sound_model.download()
        assert not sound_model.ready() and not list(sound_model.folder().glob("*.part"))
        (source / "b.json").write_bytes(good["b.json"])
        assert sound_model.download() == ["b.json"]
        assert sound_model.ready() and sound_model.download() == []
        server.shutdown()
    assert Files.asked == [("/a.onnx", 1500), ("/b.json", 0), ("/b.json", 0)]
    assert sound_model.path("a.onnx").read_bytes() == good["a.onnx"]
    with vectors._store():
        pass
    sound_model.remove()
    assert not sound_model.folder().exists() and not vectors.stored()


def test_the_model_is_let_go_when_idle(monkeypatch):
    monkeypatch.setattr(vectors, "_load", lambda name: object())
    monkeypatch.setattr(vectors, "IDLE_SECONDS", 0.05)
    with vectors._model("a"):
        assert vectors._loaded
    vectors._timer.join(5)
    assert not vectors._loaded
